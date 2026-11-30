// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-domain generational minor bump arena and Cheney promotion collector.
//!
//! Includes the `caml_modify` remembered set, `@olang_frametable_*` stack-root walker,
//! and `CAMLparam`/`CAMLlocal` C FFI shadow-stack root scanner.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

use crate::domain::{CamlDomainState, CamlRootsBlock, STW_INTERRUPT_LIMIT};
use crate::gc_major::{MajorGcPhase, MajorHeap};
use crate::ports::OsMemoryPort;
use crate::value::{DecodedHeader, RuntimeValue};

/// Maximum payload word count (`wosize`) eligible for minor-heap bump allocation (`256` words).
pub const MAX_YOUNG_WOSIZE: u64 = 256;

/// C-ABI frametable descriptor entry emitted per safepoint call site in `@olang_frametable_<unit>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawFrametableEntry {
    /// Return program-counter address immediately following the safepoint call instruction.
    pub return_pc: u64,
    /// Total stack frame size in bytes (`0` for leaf/terminal sentinel frames).
    pub frame_size_bytes: u32,
    /// Number of signed 32-bit byte offsets in `live_offsets_ptr`.
    pub num_live_roots: u32,
    /// Pointer to `num_live_roots` signed byte offsets relative to the frame base pointer.
    pub live_offsets_ptr: *const i32,
}

/// C-ABI per-compilation-unit frametable header registered via `@olang_rt_register_frametable`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RawFrametable {
    /// Number of [`RawFrametableEntry`] records in `entries_ptr`.
    pub num_entries: usize,
    /// Pointer to contiguous [`RawFrametableEntry`] array.
    pub entries_ptr: *const RawFrametableEntry,
}

/// Validated safe Rust representation of a single safepoint's stack frame layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrametableDescriptor {
    /// Return address key (`PC`).
    pub return_pc: u64,
    /// Stack frame size in bytes.
    pub frame_size_bytes: u32,
    /// Signed byte offsets from the frame base address holding live `RuntimeValue` words.
    pub live_root_byte_offsets: Vec<i32>,
}

/// Registry indexing all `@olang_frametable_*` descriptors by `return_pc`.
#[derive(Debug, Default)]
pub struct FrametableRegistry {
    /// Map from `return_pc` to [`FrametableDescriptor`].
    by_pc: BTreeMap<u64, FrametableDescriptor>,
}

impl FrametableRegistry {
    /// Creates an empty [`FrametableRegistry`].
    ///
    /// # Returns
    /// Fresh [`FrametableRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates a validated [`FrametableDescriptor`].
    ///
    /// # Arguments
    /// * `desc` - Safepoint descriptor to register.
    pub fn register_descriptor(&mut self, desc: FrametableDescriptor) {
        self.by_pc.insert(desc.return_pc, desc);
    }

    /// Parses and registers all entries from a C-ABI [`RawFrametable`] (`@olang_frametable_<unit>`).
    ///
    /// # Arguments
    /// * `table_ptr` - Non-null pointer to a [`RawFrametable`].
    ///
    /// # Returns
    /// Number of safepoint entries registered from `table_ptr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `table_ptr` is null or an entry with `num_live_roots > 0` has a null `live_offsets_ptr`.
    ///
    /// # Safety
    /// Caller must ensure `table_ptr`, `entries_ptr`, and each entry's `live_offsets_ptr` point to valid initialized static memory.
    pub unsafe fn register_raw_frametable(
        &mut self,
        table_ptr: *const RawFrametable,
    ) -> OlangResult<usize> {
        if table_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "frametable",
                reason: String::from("cannot register null RawFrametable pointer"),
            });
        }
        // SAFETY: Caller guarantees `table_ptr` is dereferenceable.
        let raw_tbl = unsafe { table_ptr.read() };
        if raw_tbl.num_entries > 0 && raw_tbl.entries_ptr.is_null() {
            return Err(OlangError::RuntimeFault {
                subsystem: "frametable",
                reason: String::from(
                    "RawFrametable has non-zero num_entries with null entries_ptr",
                ),
            });
        }
        let mut idx = 0_usize;
        while idx < raw_tbl.num_entries {
            // SAFETY: `idx < raw_tbl.num_entries` on valid `entries_ptr`.
            let entry = unsafe { raw_tbl.entries_ptr.add(idx).read() };
            let root_count = usize::try_from(entry.num_live_roots).unwrap_or(0);
            if root_count > 0 && entry.live_offsets_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "frametable",
                    reason: format!(
                        "frametable PC 0x{:016x} has {} roots with null live_offsets_ptr",
                        entry.return_pc, root_count
                    ),
                });
            }
            let mut offsets = Vec::with_capacity(root_count);
            let mut k = 0_usize;
            while k < root_count {
                // SAFETY: `k < root_count` on non-null `live_offsets_ptr`.
                let ofs = unsafe { entry.live_offsets_ptr.add(k).read() };
                offsets.push(ofs);
                k = k.saturating_add(1);
            }
            self.register_descriptor(FrametableDescriptor {
                return_pc: entry.return_pc,
                frame_size_bytes: entry.frame_size_bytes,
                live_root_byte_offsets: offsets,
            });
            idx = idx.saturating_add(1);
        }
        Ok(raw_tbl.num_entries)
    }

    /// Looks up the [`FrametableDescriptor`] for `return_pc`.
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(&FrametableDescriptor)` if registered.
    #[must_use]
    pub fn lookup(&self, return_pc: u64) -> Option<&FrametableDescriptor> {
        self.by_pc.get(&return_pc)
    }

    /// Returns the total number of registered safepoint PCs.
    ///
    /// # Returns
    /// Descriptor count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_pc.len()
    }

    /// Returns `true` if no descriptors have been registered.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_pc.is_empty()
    }
}

/// Single stack frame activation record walked on an active, parent, or suspended continuation fiber.
#[derive(Clone, Copy, Debug)]
pub struct StackFrameActivation {
    /// Return PC identifying the [`FrametableDescriptor`] for this frame.
    pub return_pc: u64,
    /// Word-aligned base pointer (`FP`/`SP`) from which `live_root_byte_offsets` are resolved.
    pub frame_base: *mut u8,
}

/// Classification of a scanned fiber stack (`Active`, `ParentHandler`, or `SuspendedContinuation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiberRootRole {
    /// Currently executing fiber on the domain (`current_stack`).
    Active,
    /// Enclosing parent effect-handler fiber chained above the active fiber.
    ParentHandler,
    /// Reachable unconsumed suspended continuation fiber (`Cont_tag = 245`).
    SuspendedContinuation,
}

/// View of a fiber stack's activations and handler closure roots scanned during minor/major GC.
#[derive(Clone, Debug)]
pub struct FiberStackRoots {
    /// Role of this fiber stack (`Active`, `ParentHandler`, or `SuspendedContinuation`).
    pub role: FiberRootRole,
    /// Walked call-frame activations on this fiber stack.
    pub frames: Vec<StackFrameActivation>,
    /// Mutable pointers to handler closure slots (`retc`, `exnc`, `effc`) stored on the fiber header.
    pub handler_closure_slots: Vec<*mut u64>,
}

impl FiberStackRoots {
    /// Resolves all `*mut u64` live GC root slots across `self.frames` (via `registry`) and `handler_closure_slots`.
    ///
    /// # Arguments
    /// * `registry` - [`FrametableRegistry`] resolving `return_pc` -> live stack slot offsets.
    /// * `out_slots` - Output vector receiving validated 8-byte-aligned `*mut u64` root pointers.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if a frame has a null `frame_base`, unknown `return_pc`,
    /// or misaligned root slot offset.
    ///
    /// # Safety
    /// Caller must ensure every `frame_base` and `handler_closure_slots` pointer belongs to a live pinned fiber stack.
    pub unsafe fn collect_root_slots(
        &self,
        registry: &FrametableRegistry,
        out_slots: &mut Vec<*mut u64>,
    ) -> OlangResult<()> {
        for &slot in &self.handler_closure_slots {
            if slot.is_null() || (slot.addr() & 7) != 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: String::from("fiber handler closure root slot is null or misaligned"),
                });
            }
            out_slots.push(slot);
        }
        for frame in &self.frames {
            if frame.frame_base.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: format!(
                        "null frame_base for return_pc 0x{:016x} on {:?} fiber",
                        frame.return_pc, self.role
                    ),
                });
            }
            let desc =
                registry
                    .lookup(frame.return_pc)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "gc-roots",
                        reason: format!(
                            "unregistered frametable return_pc 0x{:016x} on {:?} fiber",
                            frame.return_pc, self.role
                        ),
                    })?;
            for &byte_ofs in &desc.live_root_byte_offsets {
                let ofs_isize = isize::try_from(byte_ofs).unwrap_or(0);
                // SAFETY: Caller guarantees `frame_base + ofs_isize` points to a stack slot inside the fiber stack.
                let byte_ptr = unsafe { frame.frame_base.offset(ofs_isize) };
                let addr = byte_ptr.expose_provenance();
                if (addr & 7) != 0 {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "gc-roots",
                        reason: format!(
                            "misaligned frametable slot offset {byte_ofs} at 0x{addr:016x}"
                        ),
                    });
                }
                out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
            }
        }
        Ok(())
    }
}

/// Walks the `CAMLparam*` / `CAMLlocal*` (`CamlRootsBlock`) C FFI shadow stack on `domain_state`.
///
/// # Arguments
/// * `head` - Head pointer `domain_state.local_roots`.
/// * `out_slots` - Destination vector receiving every registered `*mut u64` C local root slot.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ntables` exceeds `5`, `nitems < 0`, or an active table pointer is null.
///
/// # Safety
/// Caller must ensure the `CamlRootsBlock` linked list starting at `head` consists of valid live C stack frames.
pub unsafe fn collect_c_local_roots(
    head: *mut CamlRootsBlock,
    out_slots: &mut Vec<*mut u64>,
) -> OlangResult<()> {
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: Caller guarantees `cur` points to a valid `CamlRootsBlock` frame on the C stack.
        let frame = unsafe { cur.read() };
        if !(0..=5).contains(&frame.ntables) || frame.nitems < 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!(
                    "corrupted caml__roots_block: ntables={} nitems={}",
                    frame.ntables, frame.nitems
                ),
            });
        }
        let ntables = usize::try_from(frame.ntables).unwrap_or(0);
        let nitems = usize::try_from(frame.nitems).unwrap_or(0);
        let mut t_idx = 0_usize;
        while t_idx < ntables {
            let tbl_ptr = frame
                .tables
                .get(t_idx)
                .copied()
                .unwrap_or(core::ptr::null_mut());
            if nitems > 0 && tbl_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "gc-roots",
                    reason: format!("null table pointer at index {t_idx} in caml__roots_block"),
                });
            }
            let mut item_idx = 0_usize;
            while item_idx < nitems {
                // SAFETY: `item_idx < nitems` on validated `tbl_ptr`.
                let slot_ptr = unsafe { tbl_ptr.add(item_idx) };
                out_slots.push(slot_ptr);
                item_idx = item_idx.saturating_add(1);
            }
            t_idx = t_idx.saturating_add(1);
        }
        cur = frame.next;
    }
    Ok(())
}

/// Global C FFI root set (`caml_register_global_root` & `caml_register_generational_global_root`).
#[derive(Debug, Default)]
pub struct GlobalRootSet {
    /// Registered `*mut u64` global root addresses scanned on every minor & major GC.
    roots: BTreeSet<usize>,
    /// Registered generational global root addresses scanned on major GC (and minor GC when young).
    generational_roots: BTreeSet<usize>,
}

impl GlobalRootSet {
    /// Creates an empty [`GlobalRootSet`].
    ///
    /// # Returns
    /// Fresh [`GlobalRootSet`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a non-null 8-byte-aligned global root `slot_ptr` (`caml_register_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a C global or heap `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_global(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        let addr = slot_ptr.expose_provenance();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!("invalid global root address 0x{addr:016x}"),
            });
        }
        self.roots.insert(addr);
        Ok(())
    }

    /// Removes `slot_ptr` from the global root set (`caml_remove_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Previously registered address.
    pub fn remove_global(&mut self, slot_ptr: *mut u64) {
        self.roots.remove(&slot_ptr.expose_provenance());
    }

    /// Registers a generational global root `slot_ptr` (`caml_register_generational_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a generational C global `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_generational(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        let addr = slot_ptr.expose_provenance();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "gc-roots",
                reason: format!("invalid generational global root address 0x{addr:016x}"),
            });
        }
        self.generational_roots.insert(addr);
        Ok(())
    }

    /// Removes `slot_ptr` from the generational global root set.
    ///
    /// # Arguments
    /// * `slot_ptr` - Previously registered address.
    pub fn remove_generational(&mut self, slot_ptr: *mut u64) {
        self.generational_roots
            .remove(&slot_ptr.expose_provenance());
    }

    /// Appends all registered global and generational root `*mut u64` pointers into `out_slots`.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_slots(&self, out_slots: &mut Vec<*mut u64>) {
        for &addr in &self.roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
        for &addr in &self.generational_roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
    }
}

/// Per-domain major-to-minor generational `caml_modify` remembered set.
#[derive(Debug, Default)]
pub struct RememberedSet {
    /// Deduplicated set of major-heap field addresses (`*mut u64`) pointing into the minor arena.
    major_field_addrs: BTreeSet<usize>,
}

impl RememberedSet {
    /// Creates an empty [`RememberedSet`].
    ///
    /// # Returns
    /// Fresh [`RememberedSet`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `field_ptr` into the remembered set.
    ///
    /// # Arguments
    /// * `field_ptr` - Address of a mutated major-heap field holding a minor-heap pointer.
    pub fn insert(&mut self, field_ptr: *mut u64) {
        self.major_field_addrs.insert(field_ptr.expose_provenance());
    }

    /// Returns the number of tracked major-to-minor field slots.
    ///
    /// # Returns
    /// Tracked slot count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.major_field_addrs.len()
    }

    /// Returns `true` if no major-to-minor pointers are currently recorded.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.major_field_addrs.is_empty()
    }

    /// Clears all entries after minor GC promotion completes.
    pub fn clear(&mut self) {
        self.major_field_addrs.clear();
    }

    /// Appends all tracked `*mut u64` major field slots into `out_slots`.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_slots(&self, out_slots: &mut Vec<*mut u64>) {
        for &addr in &self.major_field_addrs {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
    }
}

/// Tests whether `val` points into `domain_state`'s minor bump arena `[young_start, young_end)`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a block pointer strictly inside `[young_start, young_end)`.
#[must_use]
pub fn is_young_block(domain_state: &CamlDomainState, val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    let start = domain_state.young_start.addr();
    let end = domain_state.young_end.addr();
    (start..end).contains(&addr)
}

/// Executes the generational + incremental major GC write barrier (`caml_modify`) storing `new_val` into `*field_ptr`.
///
/// 1. If `major_heap.phase() == MajorGcPhase::Marking`, shades both the overwritten `*field_ptr`
///    value (Yuasa deletion barrier) and `new_val` (Dijkstra insertion barrier).
/// 2. Writes `new_val` into `*field_ptr`.
/// 3. If `field_ptr` lies outside the minor arena and `new_val` is a young block inside
///    `[young_start, young_end)`, records `field_ptr` in `remset`!
///
/// # Arguments
/// * `domain_state` - Executing [`CamlDomainState`].
/// * `remset` - Domain's [`RememberedSet`].
/// * `major_heap` - Shared [`MajorHeap`].
/// * `field_ptr` - Non-null 8-byte-aligned address of the mutated heap block field.
/// * `new_val` - Replacement [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `field_ptr` is null/misaligned or shading encounters a corrupted header.
///
/// # Safety
/// Caller must ensure `field_ptr` is a valid writable heap field holding an initialized [`RuntimeValue`].
pub unsafe fn caml_modify_barrier<M: OsMemoryPort>(
    domain_state: &CamlDomainState,
    remset: &mut RememberedSet,
    major_heap: &mut MajorHeap<M>,
    field_ptr: *mut u64,
    new_val: RuntimeValue,
) -> OlangResult<()> {
    let f_addr = field_ptr.addr();
    if f_addr == 0 || (f_addr & 7) != 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "write-barrier",
            reason: format!("caml_modify called on invalid field pointer 0x{f_addr:016x}"),
        });
    }
    if major_heap.phase() == MajorGcPhase::Marking {
        // SAFETY: Caller guarantees `field_ptr` holds a valid `RuntimeValue`.
        let old_val = RuntimeValue::from_raw(unsafe { field_ptr.read() });
        // SAFETY: Both `old_val` and `new_val` are valid runtime values.
        unsafe {
            major_heap.shade_value(old_val)?;
            major_heap.shade_value(new_val)?;
        }
    }
    // SAFETY: Caller guarantees `field_ptr` is writable.
    unsafe { field_ptr.write(new_val.raw()) };

    let start = domain_state.young_start.addr();
    let end = domain_state.young_end.addr();
    let field_in_young = (start..end).contains(&f_addr);
    if !field_in_young && is_young_block(domain_state, new_val) {
        remset.insert(field_ptr);
    }
    Ok(())
}

/// Cumulative minor GC allocation and promotion counters for a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MinorGcStats {
    /// Cumulative payload + header words bump-allocated in the minor arena.
    pub minor_allocated_words: u64,
    /// Cumulative payload words promoted from minor to major heap.
    pub promoted_words: u64,
    /// Number of completed minor GC collections on this domain.
    pub minor_collections: u64,
}

/// Fast-path per-domain minor bump allocator (`oml.alloc_small` / `caml_alloc_small`).
///
/// Returns `Ok(None)` when `wosize > MAX_YOUNG_WOSIZE`, when an STW interrupt is pending
/// (`young_limit == u64::MAX`), or when insufficient room remains in `[young_start, young_ptr)`,
/// signaling the caller to invoke the slow-path GC / `alloc_shr` fallback.
///
/// # Arguments
/// * `domain_state` - Mutable [`CamlDomainState`] of the allocating mutator.
/// * `wosize` - Requested payload word size.
/// * `tag` - Block [`BlockTag`].
/// * `fill_word` - Initial 64-bit word written to payload fields.
/// * `stats` - Per-domain [`MinorGcStats`] counters.
///
/// # Returns
/// `Ok(Some(RuntimeValue))` on fast-path minor bump success, or `Ok(None)` when slow-path GC/major allocation is needed.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] only if `domain_state` pointers are misaligned.
///
/// # Safety
/// Caller must ensure `domain_state`'s `[young_start, young_end)` arena is mapped and exclusively owned by this domain.
pub unsafe fn try_alloc_young(
    domain_state: &mut CamlDomainState,
    wosize: Wosize,
    tag: BlockTag,
    fill_word: u64,
    stats: &mut MinorGcStats,
) -> OlangResult<Option<RuntimeValue>> {
    if wosize.words() == 0 {
        return Ok(Some(RuntimeValue::atom(tag)));
    }
    if wosize.words() > MAX_YOUNG_WOSIZE {
        return Ok(None);
    }
    let limit = domain_state
        .young_limit
        .load(std::sync::atomic::Ordering::Acquire);
    if limit == STW_INTERRUPT_LIMIT {
        return Ok(None);
    }
    let total_words = usize::try_from(wosize.words().saturating_add(1)).unwrap_or(usize::MAX);
    let total_bytes = total_words.saturating_mul(8);
    let cur_addr = domain_state.young_ptr.addr();
    let Some(new_addr) = cur_addr.checked_sub(total_bytes) else {
        return Ok(None);
    };
    if u64::try_from(new_addr).unwrap_or(0) < limit {
        return Ok(None);
    }

    // SAFETY: `new_addr >= young_limit >= young_start` and `cur_addr <= young_end`, so `young_ptr.sub(total_words)`
    // lies strictly within the domain's mapped minor arena.
    let hdr_ptr = unsafe { domain_state.young_ptr.sub(total_words) };
    domain_state.young_ptr = hdr_ptr;
    let hdr = GcHeaderWord::encode(wosize, GcColor::Zero, tag);
    // SAFETY: `hdr_ptr` has `total_words` writable words inside the minor arena.
    let val = unsafe { RuntimeValue::init_block_at(hdr_ptr, hdr, fill_word)? };
    stats.minor_allocated_words = stats.minor_allocated_words.saturating_add(wosize.words());
    Ok(Some(val))
}

/// Promotes a single young block (resolving `Infix_tag` interior pointers and `Forward_tag` chains)
/// into `major_heap`, installing a forwarding header (`GcColor::Three`) in the minor copy and pushing
/// newly allocated scannable major blocks onto `promotion_queue`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `major_heap` - Destination [`MajorHeap`].
/// * `promotion_queue` - Cheney-style worklist of newly promoted scannable major blocks.
/// * `stats` - Updated [`MinorGcStats`].
/// * `candidate` - Candidate [`RuntimeValue`] read from a root or promoted block field.
///
/// # Returns
/// Updated [`RuntimeValue`] (promoted major address, shortcut target, or unchanged major/immediate value).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure `candidate` is a valid live [`RuntimeValue`].
unsafe fn evacuate_value<M: OsMemoryPort>(
    domain_state: &CamlDomainState,
    major_heap: &mut MajorHeap<M>,
    promotion_queue: &mut Vec<RuntimeValue>,
    stats: &mut MinorGcStats,
    candidate: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    if candidate.is_immediate() {
        return Ok(candidate);
    }
    if !is_young_block(domain_state, candidate) && !major_heap.has_block_raw(candidate.raw()) {
        return Ok(candidate);
    }
    // Shortcut `Forward_tag (250)` chains before copying so wrapper blocks are not needlessly promoted!
    // SAFETY: Caller guarantees `candidate` is a live block.
    let resolved = unsafe { candidate.shortcut_forward()? };
    if !is_young_block(domain_state, resolved) {
        return Ok(resolved);
    }

    // SAFETY: `resolved` lies inside `[young_start, young_end)`.
    let hdr = unsafe { resolved.read_header()? };

    // Handle `Infix_tag (249)` interior closure pointers by evacuating the enclosing `Closure_tag (247)` first!
    if hdr.tag == BlockTag::Infix {
        let offset_words = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: Valid `Infix_tag` points inside its enclosing `Closure_tag` block in the minor heap.
        let parent_young = unsafe { resolved.resolve_enclosing_closure()? };
        // SAFETY: `parent_young` is a live `Closure_tag` block in the minor heap.
        let parent_major = unsafe {
            evacuate_value(
                domain_state,
                major_heap,
                promotion_queue,
                stats,
                parent_young,
            )?
        };
        let parent_major_ptr = parent_major.as_block_ptr()?;
        // SAFETY: Promoted `Closure_tag` has identical `wosize`, so `parent_major_ptr.add(offset_words)`
        // points to the exact corresponding `Infix_tag` interior closure inside `parent_major`.
        let infix_major_ptr = unsafe { parent_major_ptr.add(offset_words) };
        return RuntimeValue::from_block_ptr(infix_major_ptr);
    }

    // Check if `resolved` was already evacuated (`GcColor::Three` marks a forwarding pointer in `field 0`).
    if hdr.color == GcColor::Three {
        let ptr = resolved.as_block_ptr()?;
        // SAFETY: Forwarding pointer was stored at `ptr[0]` when `resolved` was first evacuated.
        let forwarded_addr = unsafe { ptr.read() };
        return Ok(RuntimeValue::from_raw(forwarded_addr));
    }

    let wosize = Wosize::new(hdr.wosize_words)?;
    let major_copy = major_heap.alloc_shr(wosize, hdr.tag, 0, None)?;
    let src_ptr = resolved.as_block_ptr()?;
    let dst_ptr = major_copy.as_block_ptr()?;
    let words_usize = usize::try_from(hdr.wosize_words).unwrap_or(0);
    // SAFETY: Both `src_ptr` (young) and `dst_ptr` (major) have `words_usize` valid `u64` payload words.
    unsafe {
        core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, words_usize);
        // Mark the young header with `GcColor::Three` and store `major_copy` in `src_ptr[0]`.
        resolved.write_raw_header(hdr.with_color_raw(GcColor::Three))?;
        src_ptr.write(major_copy.raw());
    }

    stats.promoted_words = stats.promoted_words.saturating_add(hdr.wosize_words);
    if hdr.is_scannable() {
        promotion_queue.push(major_copy);
    }
    Ok(major_copy)
}

/// Bundled root sources passed to [`collect_minor`] for a domain's minor GC cycle.
pub struct MinorRootBundle<'a> {
    /// `@olang_frametable_*` PC lookup registry.
    pub frametables: &'a FrametableRegistry,
    /// Active fiber, parent handler fibers, and reachable suspended continuation fibers.
    pub fiber_stacks: &'a [FiberStackRoots],
    /// Global C FFI root registry.
    pub globals: &'a GlobalRootSet,
    /// Domain's `caml_modify` major-to-minor [`RememberedSet`].
    pub remembered_set: &'a mut RememberedSet,
    /// Additional explicit `*mut u64` root slots (e.g. `Domain.DLS` slots or VM registers).
    pub extra_root_slots: &'a [*mut u64],
}

/// Runs a complete generational minor GC on `domain_state`, promoting live young blocks into `major_heap`.
///
/// Scans `@olang_frametable_*` stack roots across active fibers, parent handler fibers, reachable
/// suspended continuation fibers, `CAMLparam`/`CAMLlocal` (`domain_state.local_roots`) C FFI frames,
/// registered globals, extra/DLS roots, and `caml_modify` remembered-set slots, then resets the
/// minor bump arena (`young_ptr = young_end`).
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating all root sources.
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted frametables, FFI root blocks, or major OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all root pointers in `roots` and
/// `domain_state.local_roots` reference valid live [`RuntimeValue`] slots.
pub unsafe fn collect_minor<M: OsMemoryPort>(
    domain_state: &mut CamlDomainState,
    major_heap: &mut MajorHeap<M>,
    roots: &mut MinorRootBundle<'_>,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut slot_ptrs: Vec<*mut u64> = Vec::new();

    for fiber in roots.fiber_stacks {
        // SAFETY: Caller guarantees fiber stack frames are pinned and valid.
        unsafe { fiber.collect_root_slots(roots.frametables, &mut slot_ptrs)? };
    }
    // SAFETY: Caller guarantees `domain_state.local_roots` forms a valid `CamlRootsBlock` chain.
    unsafe { collect_c_local_roots(domain_state.local_roots, &mut slot_ptrs)? };
    roots.globals.collect_slots(&mut slot_ptrs);
    roots.remembered_set.collect_slots(&mut slot_ptrs);
    slot_ptrs.extend_from_slice(roots.extra_root_slots);
    // Include `domain_state.dls_root` directly as a root slot!
    slot_ptrs.push(core::ptr::from_mut::<u64>(&mut domain_state.dls_root));

    let mut promotion_queue: Vec<RuntimeValue> = Vec::new();
    let mut visited_slots: BTreeSet<usize> = BTreeSet::new();

    for slot_ptr in slot_ptrs {
        let addr = slot_ptr.expose_provenance();
        if !visited_slots.insert(addr) {
            continue;
        }
        // SAFETY: Every collected root slot is dereferenceable and holds a valid `RuntimeValue`.
        let cur = RuntimeValue::from_raw(unsafe { slot_ptr.read() });
        // SAFETY: `cur` is a live runtime value.
        let updated =
            unsafe { evacuate_value(domain_state, major_heap, &mut promotion_queue, stats, cur)? };
        if updated != cur {
            // SAFETY: Updating root slot in place with promoted major block address.
            unsafe { slot_ptr.write(updated.raw()) };
        }
    }

    // Cheney-style transitive evacuation of fields inside newly promoted scannable major blocks!
    while let Some(promoted_blk) = promotion_queue.pop() {
        // SAFETY: `promoted_blk` was just allocated in `major_heap` with `hdr.is_scannable() == true`.
        let hdr = unsafe { promoted_blk.read_header()? };
        let ptr = promoted_blk.as_block_ptr()?;
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `promoted_blk`.
            let field_ptr = unsafe { ptr.add(idx) };
            // SAFETY: `field_ptr` is valid.
            let raw_word = unsafe { field_ptr.read() };
            let maybe_infix = DecodedHeader::from_raw(raw_word);
            if hdr.tag == BlockTag::Closure && maybe_infix.tag == BlockTag::Infix {
                idx = idx.saturating_add(2);
                continue;
            }
            let child = RuntimeValue::from_raw(raw_word);
            // SAFETY: `child` is a valid runtime value copied from the young block.
            let promoted_child = unsafe {
                evacuate_value(domain_state, major_heap, &mut promotion_queue, stats, child)?
            };
            if promoted_child != child {
                // SAFETY: `field_ptr` belongs to `promoted_blk` in `major_heap`.
                unsafe { field_ptr.write(promoted_child.raw()) };
            }
            if major_heap.phase() == MajorGcPhase::Marking {
                // Maintain incremental major GC invariant on newly promoted children!
                // SAFETY: `promoted_child` is now in the major heap or immediate.
                unsafe { major_heap.shade_value(promoted_child)? };
            }
            idx = idx.saturating_add(1);
        }
    }

    roots.remembered_set.clear();
    domain_state.young_ptr = domain_state.young_end;
    stats.minor_collections = stats.minor_collections.saturating_add(1);
    Ok(())
}
