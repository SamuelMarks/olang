// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `caml_modify` write barrier, lock-free forwarding CAS, and parallel Cheney minor evacuation.

use super::{
    FrametableRegistry, MinorGcStats, YoungNurseryBounds, collect_c_local_roots, is_young_block,
    is_young_in_nurseries,
};
use crate::domain::CamlDomainState;
use crate::frametable::{StackMapArch, StackSlotBase, apply_post_promotion_fixups};
use crate::gc_major::{MajorGcPhase, MajorHeap};
use crate::ports::OsMemoryPort;
use crate::value::{DecodedHeader, RuntimeValue};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, Wosize};
use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Single stack frame activation record walked on an active, parent, or suspended continuation fiber.
#[derive(Clone, Copy, Debug)]
pub struct StackFrameActivation {
    /// Return PC identifying the [`FrametableDescriptor`](super::FrametableDescriptor) for this frame.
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
            let entry =
                registry
                    .lookup_entry(frame.return_pc)
                    .ok_or_else(|| OlangError::RuntimeFault {
                        subsystem: "gc-roots",
                        reason: format!(
                            "unregistered frametable return_pc 0x{:016x} on {:?} fiber",
                            frame.return_pc, self.role
                        ),
                    })?;
            for loc in registry.site_locations(entry) {
                if loc.base == StackSlotBase::StackPointer {
                    let byte_ofs = loc.byte_offset;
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
        }
        Ok(())
    }
}

/// Global C FFI root set (`caml_register_global_root` & `caml_register_generational_global_root`).
#[derive(Debug, Default)]
pub struct GlobalRootSet {
    /// Registered `*mut u64` global root addresses scanned on every minor & major GC.
    roots: BTreeSet<usize>,
    /// All registered generational global root addresses scanned on major GC and compaction.
    generational_roots: BTreeSet<usize>,
    /// Subset of `generational_roots` dirtied with potentially young values since the last minor GC.
    dirty_generational_roots: Mutex<BTreeSet<usize>>,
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

    /// Registers a generational global root `slot_ptr` and marks it initially dirty for the next minor GC.
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a generational C global `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_generational(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
        self.register_generational_clean(slot_ptr)?;
        self.mark_generational_dirty(slot_ptr);
        Ok(())
    }

    /// Registers a generational global root `slot_ptr` whose current value is already known to be
    /// an immediate or major-heap block (so minor GC skips it until dirtied via `caml_modify_generational_global_root`).
    ///
    /// # Arguments
    /// * `slot_ptr` - Address of a generational C global `value` variable.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `slot_ptr` is null or misaligned.
    pub fn register_generational_clean(&mut self, slot_ptr: *mut u64) -> OlangResult<()> {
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

    /// Marks a registered generational global root `slot_ptr` dirty so the next minor GC scans and promotes it.
    ///
    /// # Arguments
    /// * `slot_ptr` - Registered generational global root address updated with a potentially young block.
    pub fn mark_generational_dirty(&self, slot_ptr: *mut u64) {
        let addr = slot_ptr.expose_provenance();
        if self.generational_roots.contains(&addr) {
            self.dirty_generational_roots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(addr);
        }
    }

    /// Returns the number of generational global roots currently marked dirty for minor GC scanning.
    ///
    /// # Returns
    /// Count of dirty generational global root slots.
    #[must_use]
    pub fn dirty_generational_count(&self) -> usize {
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Clears the dirty generational global root set after a minor GC promotes all young values.
    pub fn clear_dirty_generational(&self) {
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Removes `slot_ptr` from the generational global root set (and dirty set, if present).
    ///
    /// # Arguments
    /// * `slot_ptr` - Previously registered address.
    pub fn remove_generational(&mut self, slot_ptr: *mut u64) {
        let addr = slot_ptr.expose_provenance();
        self.generational_roots.remove(&addr);
        self.dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&addr);
    }

    /// Appends all non-generational global roots plus **only dirtied** generational global roots into `out_slots`
    /// for $O(|\text{roots}| + |\text{dirty}|)$ minor GC root scanning.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_minor_slots(&self, out_slots: &mut Vec<*mut u64>) {
        for &addr in &self.roots {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
        let dirty = self
            .dirty_generational_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &addr in dirty.iter() {
            out_slots.push(std::ptr::with_exposed_provenance_mut::<u64>(addr));
        }
    }

    /// Appends all registered global and generational root `*mut u64` pointers into `out_slots`
    /// (used by Major GC and evacuating `Gc.compact`).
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

/// Default preallocated slot capacity for a domain's [`DomainRefTable`] (`1,024` `*mut u64` entries).
pub const DEFAULT_REF_TABLE_CAPACITY: usize = 1024;

/// Cache-friendly, flat preallocated per-domain reference table recording major-to-young and
/// atomic-to-young `*mut u64` field addresses in $O(1)$ time with zero per-insert heap allocations.
#[derive(Debug)]
pub struct DomainRefTable {
    /// Contiguous preallocated buffer of mutated major/atomic `*mut u64` field slots.
    slots: Vec<*mut u64>,
}

// SAFETY: `DomainRefTable` slot pointers are mutated exclusively by the owning domain or drained during STW minor GC.
unsafe impl Send for DomainRefTable {}
// SAFETY: Shared references to `DomainRefTable` do not mutate underlying slot pointers.
unsafe impl Sync for DomainRefTable {}

impl Default for DomainRefTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainRefTable {
    /// Creates an empty [`DomainRefTable`] preallocated with [`DEFAULT_REF_TABLE_CAPACITY`] slots.
    ///
    /// # Returns
    /// Preallocated [`DomainRefTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_REF_TABLE_CAPACITY)
    }

    /// Creates an empty [`DomainRefTable`] preallocated with `capacity` `*mut u64` slots.
    ///
    /// # Arguments
    /// * `capacity` - Initial contiguous slot capacity.
    ///
    /// # Returns
    /// Preallocated [`DomainRefTable`].
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
    }

    /// Appends `field_ptr` to the domain's reference table in $O(1)$ amortized time.
    ///
    /// # Arguments
    /// * `field_ptr` - Address of a mutated major-heap or atomic field holding a minor-heap pointer.
    #[inline]
    pub fn insert(&mut self, field_ptr: *mut u64) {
        self.slots.push(field_ptr);
    }

    /// Returns the number of recorded major-to-young / atomic-to-young field slots.
    ///
    /// # Returns
    /// Recorded slot count.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns the currently allocated contiguous slot capacity of this [`DomainRefTable`].
    ///
    /// # Returns
    /// Preallocated capacity in `*mut u64` slots.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.slots.capacity()
    }

    /// Returns `true` if no major-to-young or atomic-to-young pointers are currently recorded.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Clears all recorded entries after minor GC promotion while retaining preallocated buffer capacity.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Appends all recorded `*mut u64` major/atomic field slots into `out_slots`.
    ///
    /// # Arguments
    /// * `out_slots` - Destination root pointer vector.
    pub fn collect_slots(&self, out_slots: &mut Vec<*mut u64>) {
        out_slots.extend_from_slice(&self.slots);
    }
}

/// Backward-compatible alias mapping [`RememberedSet`] to the flat preallocated [`DomainRefTable`].
pub type RememberedSet = DomainRefTable;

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

/// Hexagonal destination sink receiving promoted blocks during generational minor GC Cheney evacuation.
///
/// Implemented directly by [`MajorHeap`] for single-domain / simulated tests and by a lock-free
/// per-domain [`crate::gc_slab::DomainMajorSlabCache`] adapter in `olang_rt::ffi` so multi-domain
/// Cheney promotions allocate slot memory with **zero global mutex contention** (`08_multicore_domains_atomics`).
pub trait MinorPromotionSink {
    /// Allocates an uninitialized promoted major-heap block with `wosize` payload words and `tag`.
    ///
    /// # Arguments
    /// * `cache` - Promoting domain's thread-local [`crate::gc_slab::DomainMajorSlabCache`].
    /// * `wosize` - Non-zero payload word count.
    /// * `tag` - OCaml [`BlockTag`].
    ///
    /// # Returns
    /// Newly allocated major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on major-heap OOM.
    fn alloc_promoted_block(
        &mut self,
        cache: &mut crate::gc_slab::DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue>;

    /// Shades a newly promoted child value when incremental major `Marking` is active.
    ///
    /// # Arguments
    /// * `child` - Promoted or major-heap [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on corrupted block metadata.
    ///
    /// # Safety
    /// Caller must ensure `child` is a valid live [`RuntimeValue`].
    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()>;
}

impl<M: OsMemoryPort> MinorPromotionSink for MajorHeap<M> {
    fn alloc_promoted_block(
        &mut self,
        cache: &mut crate::gc_slab::DomainMajorSlabCache,
        wosize: Wosize,
        tag: BlockTag,
    ) -> OlangResult<RuntimeValue> {
        self.alloc_shr_with_domain_cache(cache, wosize, tag, 0)
    }

    unsafe fn shade_if_marking(&mut self, child: RuntimeValue) -> OlangResult<()> {
        if self.phase() == MajorGcPhase::Marking {
            // SAFETY: Caller guarantees `child` is a valid live `RuntimeValue`.
            unsafe { self.shade_value(child)? };
        }
        Ok(())
    }
}

/// Atomically claims and evacuates a non-zero non-`Infix` young block `resolved` (`GcColor::Zero -> One -> Three`)
/// so parallel STW minor-GC workers racing on a shared young block promote it at most once.
///
/// # Arguments
/// * `cache` - Promoting worker's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Destination [`MinorPromotionSink`].
/// * `promotion_queue` - Worker-local Cheney worklist of newly promoted scannable major blocks.
/// * `stats` - Worker-local [`MinorGcStats`] updated on winning promotion.
/// * `resolved` - Young non-`Infix`, non-`Forward` block with `wosize >= 1`.
///
/// # Returns
/// Promoted major-heap [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on malformed block headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure `resolved` points to a valid live young block inside a paused mutator nursery.
unsafe fn atomic_claim_or_follow_young_block<S: MinorPromotionSink>(
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    promotion_queue: &mut Vec<RuntimeValue>,
    stats: &mut MinorGcStats,
    resolved: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    let src_ptr = resolved.as_block_ptr()?;
    // SAFETY: `resolved` is a live young block with header at `src_ptr.sub(1)` and `wosize >= 1` at `src_ptr`.
    let hdr_atomic = unsafe { AtomicU64::from_ptr(src_ptr.sub(1)) };
    // SAFETY: `src_ptr` is 8-byte-aligned field 0 of `resolved`.
    let field0_atomic = unsafe { AtomicU64::from_ptr(src_ptr) };

    loop {
        let raw_hdr = hdr_atomic.load(Ordering::Acquire);
        let hdr = DecodedHeader::from_raw(raw_hdr);
        match hdr.color {
            GcColor::Three => {
                return Ok(RuntimeValue::from_raw(
                    field0_atomic.load(Ordering::Acquire),
                ));
            }
            GcColor::One => {
                #[cfg(target_family = "wasm")]
                {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "gc_minor",
                        reason: String::from(
                            "unexpected transient claiming header color during single-worker WebAssembly minor evacuation",
                        ),
                    });
                }
                #[cfg(not(target_family = "wasm"))]
                core::hint::spin_loop();
            }
            GcColor::Zero | GcColor::Two => {
                let claiming_hdr = hdr.with_color_raw(GcColor::One);
                if hdr_atomic
                    .compare_exchange(raw_hdr, claiming_hdr, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                let wosize = Wosize::new(hdr.wosize_words)?;
                let major_copy = match sink.alloc_promoted_block(cache, wosize, hdr.tag) {
                    Ok(blk) => blk,
                    Err(err) => {
                        hdr_atomic.store(raw_hdr, Ordering::Release);
                        return Err(err);
                    }
                };
                let dst_ptr = major_copy.as_block_ptr()?;
                let words_usize = usize::try_from(hdr.wosize_words).unwrap_or(0);
                // SAFETY: Winning worker holds exclusive `GcColor::One` claim over `src_ptr[0..words_usize]`.
                unsafe {
                    match words_usize {
                        1 => dst_ptr.write(src_ptr.read()),
                        2 => {
                            dst_ptr.write(src_ptr.read());
                            dst_ptr.add(1).write(src_ptr.add(1).read());
                        }
                        3 => {
                            dst_ptr.write(src_ptr.read());
                            dst_ptr.add(1).write(src_ptr.add(1).read());
                            dst_ptr.add(2).write(src_ptr.add(2).read());
                        }
                        _ => core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, words_usize),
                    }
                }
                field0_atomic.store(major_copy.raw(), Ordering::Release);
                hdr_atomic.store(hdr.with_color_raw(GcColor::Three), Ordering::Release);
                stats.promoted_words = stats.promoted_words.saturating_add(hdr.wosize_words);
                if hdr.is_scannable() {
                    promotion_queue.push(major_copy);
                }
                return Ok(major_copy);
            }
        }
    }
}

/// Promotes a single young block residing in any nursery of `nurseries` (resolving `Infix_tag`
/// interior pointers and `Forward_tag` chains) into `sink` using lock-free atomic header CAS.
///
/// # Arguments
/// * `nurseries` - Active domain [`YoungNurseryBounds`] intervals participating in this minor GC.
/// * `cache` - Promoting worker's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Destination [`MinorPromotionSink`].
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
/// Caller must ensure `candidate` is a valid live [`RuntimeValue`] while all nurseries are paused at STW.
pub unsafe fn evacuate_value_in_nurseries<S: MinorPromotionSink>(
    nurseries: &[YoungNurseryBounds],
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    promotion_queue: &mut Vec<RuntimeValue>,
    stats: &mut MinorGcStats,
    candidate: RuntimeValue,
) -> OlangResult<RuntimeValue> {
    if !is_young_in_nurseries(nurseries, candidate) {
        return Ok(candidate);
    }
    // Shortcut `Forward_tag (250)` chains before copying so wrapper blocks are not needlessly promoted!
    // SAFETY: `candidate` lies inside a paused young nursery.
    let resolved = unsafe { candidate.shortcut_forward()? };
    if !is_young_in_nurseries(nurseries, resolved) {
        return Ok(resolved);
    }

    // SAFETY: `resolved` lies inside a paused young nursery; `wosize` and `tag` bits are immutable during minor GC.
    let hdr = unsafe { resolved.read_header()? };
    if hdr.wosize_words == 0 {
        return Ok(RuntimeValue::atom(hdr.tag));
    }

    // Handle `Infix_tag (249)` interior closure pointers by evacuating the enclosing `Closure_tag (247)` first!
    if hdr.tag == BlockTag::Infix {
        let offset_words = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: Valid `Infix_tag` points inside its enclosing `Closure_tag` block in the minor heap.
        let parent_young = unsafe { resolved.resolve_enclosing_closure()? };
        // SAFETY: `parent_young` is a live `Closure_tag` block in the minor heap.
        let parent_major = unsafe {
            evacuate_value_in_nurseries(
                nurseries,
                cache,
                sink,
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

    // SAFETY: `resolved` is a live young non-`Infix` block with `wosize >= 1`.
    unsafe { atomic_claim_or_follow_young_block(cache, sink, promotion_queue, stats, resolved) }
}

/// Evacuates a domain worker's deduplicated `slot_ptrs` and drains its transitive Cheney `promotion_queue`
/// into `sink` (safe for parallel execution across active domains during coordinated STW minor GC).
///
/// # Arguments
/// * `nurseries` - Slice of all active domain [`YoungNurseryBounds`] intervals.
/// * `cache` - Worker domain's [`crate::gc_slab::DomainMajorSlabCache`].
/// * `sink` - Worker's [`MinorPromotionSink`].
/// * `slot_ptrs` - Deduplicated mutable `*mut u64` root and `DomainRefTable` slot pointers owned by this worker.
/// * `stats` - Worker domain's [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted block headers or major-heap OOM.
///
/// # Safety
/// Caller must ensure all mutators are paused at STW, `slot_ptrs` are disjoint across workers (or updated
/// atomically), and every slot in `slot_ptrs` holds a valid [`RuntimeValue`].
pub unsafe fn evacuate_minor_roots_parallel_worker<S: MinorPromotionSink>(
    nurseries: &[YoungNurseryBounds],
    cache: &mut crate::gc_slab::DomainMajorSlabCache,
    sink: &mut S,
    slot_ptrs: &[*mut u64],
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut promotion_queue: Vec<RuntimeValue> = Vec::new();

    for &slot_ptr in slot_ptrs {
        // SAFETY: Every collected root / `DomainRefTable` slot is 8-byte-aligned and dereferenceable at STW.
        let slot_atomic = unsafe { AtomicU64::from_ptr(slot_ptr) };
        let cur = RuntimeValue::from_raw(slot_atomic.load(Ordering::Acquire));
        // SAFETY: `cur` is a live runtime value.
        let updated = unsafe {
            evacuate_value_in_nurseries(nurseries, cache, sink, &mut promotion_queue, stats, cur)?
        };
        if updated != cur {
            slot_atomic.store(updated.raw(), Ordering::Release);
        }
    }

    // Cheney-style transitive evacuation of fields inside newly promoted scannable major blocks
    // exclusively claimed and allocated by THIS worker!
    while let Some(promoted_blk) = promotion_queue.pop() {
        // SAFETY: `promoted_blk` was just allocated by this worker in `sink` with `hdr.is_scannable() == true`.
        let hdr = unsafe { promoted_blk.read_header()? };
        let ptr = promoted_blk.as_block_ptr()?;
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        // SAFETY: `ptr` points to `len` copied payload words of `promoted_blk`.
        let infix_limit = unsafe { hdr.closure_infix_scan_limit(ptr) };
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `promoted_blk`.
            let field_ptr = unsafe { ptr.add(idx) };
            // SAFETY: `field_ptr` is exclusively owned by this worker until STW ends.
            let raw_word = unsafe { field_ptr.read() };
            if DecodedHeader::is_embedded_infix_header_at(raw_word, idx, len, infix_limit) {
                idx = idx.saturating_add(2);
                continue;
            }
            let child = RuntimeValue::from_raw(raw_word);
            // SAFETY: `child` is a valid runtime value copied from the young block.
            let promoted_child = unsafe {
                evacuate_value_in_nurseries(
                    nurseries,
                    cache,
                    sink,
                    &mut promotion_queue,
                    stats,
                    child,
                )?
            };
            if promoted_child != child {
                // SAFETY: `field_ptr` belongs to `promoted_blk` exclusively scanned by this worker.
                unsafe { field_ptr.write(promoted_child.raw()) };
            }
            // SAFETY: `promoted_child` is now in the major heap or immediate.
            unsafe { sink.shade_if_marking(promoted_child)? };
            idx = idx.saturating_add(1);
        }
    }
    Ok(())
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

/// Runs a complete generational minor GC on `domain_state`, promoting live young blocks into `sink`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `sink` - [`MinorPromotionSink`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating all root sources.
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted frametables, FFI root blocks, or major OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all root pointers in `roots` and
/// `domain_state.local_roots` reference valid live [`RuntimeValue`] slots.
pub unsafe fn collect_minor_with_sink<S: MinorPromotionSink>(
    domain_state: &mut CamlDomainState,
    sink: &mut S,
    roots: &mut MinorRootBundle<'_>,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut slot_ptrs: Vec<*mut u64> = Vec::new();

    for fiber in roots.fiber_stacks {
        // SAFETY: Caller guarantees fiber stack frames are pinned and valid.
        unsafe { fiber.collect_root_slots(roots.frametables, &mut slot_ptrs)? };
    }
    // SAFETY: Caller guarantees `domain_state.local_roots` forms a valid `CamlRootsBlock` chain.
    unsafe { collect_c_local_roots(domain_state.local_roots.as_mut_ptr(), &mut slot_ptrs)? };
    roots.globals.collect_minor_slots(&mut slot_ptrs);
    roots.remembered_set.collect_slots(&mut slot_ptrs);
    slot_ptrs.extend_from_slice(roots.extra_root_slots);
    // Include `domain_state.dls_root` directly as a root slot!
    slot_ptrs.push(core::ptr::from_mut::<u64>(&mut domain_state.dls_root));

    // Deduplicate root slot addresses in-place without allocating a heap `BTreeSet`.
    slot_ptrs.sort_unstable();
    slot_ptrs.dedup();

    let single_nursery = [YoungNurseryBounds::from_domain_state(domain_state)];
    // SAFETY: `domain_state` is at a safepoint and `slot_ptrs` are deduplicated valid root slots.
    unsafe {
        evacuate_minor_roots_parallel_worker(
            &single_nursery,
            &mut domain_state.major_slab_cache,
            sink,
            &slot_ptrs,
            stats,
        )?;
    }

    roots.globals.clear_dirty_generational();
    roots.remembered_set.clear();
    stats.minor_allocated_words = stats.effective_minor_words(domain_state);
    stats.accounted_arena_words = 0;
    domain_state.young_ptr = domain_state.young_end;
    stats.minor_collections = stats.minor_collections.saturating_add(1);
    Ok(())
}

/// Runs a complete generational minor GC on `domain_state`, promoting live young blocks into `major_heap`.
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
    // SAFETY: Caller upholds all `collect_minor_with_sink` invariants.
    unsafe { collect_minor_with_sink(domain_state, major_heap, roots, stats) }
}

/// Runs generational minor GC while walking `native_stack_ranges` via [`FrametableRegistry`]
/// (`gc.statepoint` `StackMaps`), evacuating into `sink`, and updating derived interior pointer slots.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `sink` - [`MinorPromotionSink`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating frametables, globals, remembered set, and extra roots.
/// * `native_stack_ranges` - `(low_sp, stack_top)` native/fiber stack ranges walked via `roots.frametables`.
/// * `arch` - Target [`StackMapArch`].
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted root metadata or major-heap OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all stack ranges and root slots are valid.
pub unsafe fn collect_minor_with_stackmaps_and_sink<S: MinorPromotionSink>(
    domain_state: &mut CamlDomainState,
    sink: &mut S,
    roots: &mut MinorRootBundle<'_>,
    native_stack_ranges: &[(usize, usize)],
    arch: StackMapArch,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    let mut stackmap_slots = Vec::new();
    let mut derived_fixups = Vec::new();
    // SAFETY: Caller guarantees `native_stack_ranges` belong to pinned mutator/fiber stacks.
    unsafe {
        roots.frametables.walk_native_stack_ranges(
            native_stack_ranges,
            arch,
            &mut stackmap_slots,
            &mut derived_fixups,
        );
    }
    let mut combined_extra = Vec::with_capacity(
        stackmap_slots
            .len()
            .saturating_add(roots.extra_root_slots.len()),
    );
    combined_extra.extend(stackmap_slots);
    for &slot in roots.extra_root_slots {
        let addr = slot.expose_provenance();
        if !derived_fixups
            .iter()
            .any(|f| f.derived_slot.expose_provenance() == addr)
        {
            combined_extra.push(slot);
        }
    }
    let mut inner_bundle = MinorRootBundle {
        frametables: roots.frametables,
        fiber_stacks: roots.fiber_stacks,
        globals: roots.globals,
        remembered_set: roots.remembered_set,
        extra_root_slots: &combined_extra,
    };
    // SAFETY: Delegating to `collect_minor_with_sink` with validated base-pointer root slots.
    unsafe { collect_minor_with_sink(domain_state, sink, &mut inner_bundle, stats)? };
    // SAFETY: Applying post-promotion deltas to derived interior pointer stack slots.
    unsafe { apply_post_promotion_fixups(&derived_fixups) };
    Ok(())
}

/// Runs generational minor GC while walking `native_stack_ranges` via [`FrametableRegistry`]
/// (`gc.statepoint` `StackMaps`) and updating derived interior pointer slots after Cheney promotion.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `major_heap` - Shared [`MajorHeap`] receiving promoted objects.
/// * `roots` - [`MinorRootBundle`] aggregating frametables, globals, remembered set, and extra roots.
/// * `native_stack_ranges` - `(low_sp, stack_top)` native/fiber stack ranges walked via `roots.frametables`.
/// * `arch` - Target [`StackMapArch`].
/// * `stats` - Updated [`MinorGcStats`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on corrupted root metadata or major-heap OOM.
///
/// # Safety
/// Caller must ensure `domain_state` is at a safepoint and all stack ranges and root slots are valid.
pub unsafe fn collect_minor_with_stackmaps<M: OsMemoryPort>(
    domain_state: &mut CamlDomainState,
    major_heap: &mut MajorHeap<M>,
    roots: &mut MinorRootBundle<'_>,
    native_stack_ranges: &[(usize, usize)],
    arch: StackMapArch,
    stats: &mut MinorGcStats,
) -> OlangResult<()> {
    // SAFETY: Caller upholds all `collect_minor_with_stackmaps_and_sink` invariants.
    unsafe {
        collect_minor_with_stackmaps_and_sink(
            domain_state,
            major_heap,
            roots,
            native_stack_ranges,
            arch,
            stats,
        )
    }
}
