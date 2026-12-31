// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Per-domain generational minor bump arena and Cheney promotion collector.
//!
//! Includes the `caml_modify` remembered set, `@olang_frametable_*` stack-root walker,
//! and `CAMLparam`/`CAMLlocal` C FFI shadow-stack root scanner.

use crate::domain::{AbiPtr64, CamlDomainState, STW_INTERRUPT_LIMIT};
use crate::frametable::{
    CallSiteRecord, CompactCallSiteEntry, CompactLocKind, CompactStackMapLoc,
    DerivedSlotRelocation, GcRelocationPair, IndexSortState, SavedCsrSlot, ShadowStackRootMode,
    StackMapArch, StackMapLocation, StackMapSectionParser, StackSlotBase,
};
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::collections::BTreeSet;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// ELF `.eh_frame`, Mach-O `__unwind_info`, native stack-range walking, and `CAMLparam` C local roots.
mod elf_macho_stackwalk;
/// `caml_modify` write barrier, lock-free forwarding CAS, and parallel minor Cheney evacuation.
mod evacuate;
/// Windows `x86_64` and `ARM64` `.pdata` / `.xdata` virtual unwinders and FP-chain bridging.
mod win64_pe_unwind;
pub use elf_macho_stackwalk::{
    collect_c_local_roots, elf_eh_frame_module_from_raw_phdrs, macho_unwind_module_from_raw_header,
    read_aligned_stack_u64, unwind_host_stack_pcs,
};
pub use evacuate::{
    DEFAULT_REF_TABLE_CAPACITY, DomainRefTable, FiberRootRole, FiberStackRoots, GlobalRootSet,
    MinorPromotionSink, MinorRootBundle, RememberedSet, StackFrameActivation, caml_modify_barrier,
    collect_minor, collect_minor_with_sink, collect_minor_with_stackmaps,
    collect_minor_with_stackmaps_and_sink, evacuate_minor_roots_parallel_worker,
    evacuate_value_in_nurseries,
};
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) use win64_pe_unwind::unwind_host_win64_blocking_caller;
pub use win64_pe_unwind::{
    PeRuntimeFunctionArm64, PeRuntimeFunctionX64, Win32UnwindSeedKind,
    Win64NonvolatileContextPointers, Win64UnwindBackend, Win64UnwindContext,
    Win64VirtualUnwindCursor, WinArm64NonvolatileContextPointers, WinArm64UnwindBackend,
    WinArm64UnwindContext, WinArm64VirtualUnwindCursor, unwind_win64_blocking_caller_with_backend,
    win32_range_allows_host_unwind,
};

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

/// Extended LLVM `StackMap` v3 metadata associated with a [`FrametableDescriptor`] `return_pc`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StackMapSiteExtras {
    /// Signed byte offsets relative to the frame pointer (`FP` / `x29` / `%rbp`).
    pub fp_root_byte_offsets: Vec<i32>,
    /// Derived interior pointer relocation pairs (`derived != base`).
    pub derived_relocations: Vec<DerivedSlotRelocation>,
    /// Callee-saved DWARF register numbers live across the statepoint.
    pub callee_saved_regs: Vec<u16>,
}

/// Interior flat call-site vector and [`IndexSortState`] guarded by a lightweight `RwLock`.
#[derive(Debug)]
struct CompactSiteIndex {
    /// Flat contiguous `24`-byte call-site descriptors.
    sites: Vec<CompactCallSiteEntry>,
    /// Lazy sort and deduplication state of `sites`.
    sort_state: IndexSortState,
    /// Target [`StackMapArch`] used to encode/decode 16-bit CSR bitmasks.
    arch: StackMapArch,
}

/// Per-frame coordinates passed into [`FrametableRegistry::collect_entry_slots_for_frame`].
struct FrameSlotContext<'a> {
    /// Active call-site stack pointer (`SP` / `RSP`).
    call_sp: usize,
    /// Active call-site frame pointer (`x29` / `RBP`).
    base_fp: usize,
    /// Enclosing `(low_sp, stack_top)` stack segment bounds.
    stack_bounds: (usize, usize),
    /// Spilled callee-saved register slots recovered from inner frames.
    saved_csrs: &'a [SavedCsrSlot],
}

/// Compact flat registry indexing all `@olang_frametable_*` and `.llvm_stackmaps` descriptors by `return_pc`.
#[derive(Debug)]
pub struct FrametableRegistry {
    /// Flat contiguous `24`-byte call-site descriptors lazily sorted before binary search.
    entries: RwLock<CompactSiteIndex>,
    /// Flat contiguous `8`-byte stack-root location descriptors shared across all call sites.
    locs: Vec<CompactStackMapLoc>,
    /// Flat contiguous derived interior pointer relocation descriptors.
    derived_pairs: Vec<DerivedSlotRelocation>,
    /// Deduplicated in-memory section addresses registered via `@olang_rt_register_llvm_stackmaps`.
    registered_stackmap_sections: BTreeSet<usize>,
    /// Lock-free indicator active when all mutator roots are registered via exact `CamlRootsBlock` frames.
    exact_shadow_stack_active: AtomicBool,
}

impl Default for FrametableRegistry {
    fn default() -> Self {
        Self::with_arch(StackMapArch::current_host())
    }
}

impl FrametableRegistry {
    /// Creates an empty [`FrametableRegistry`].
    ///
    /// # Returns
    /// Fresh [`FrametableRegistry`] in [`IndexSortState::Sorted`] state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`FrametableRegistry`] configured for `arch` callee-saved register bitmasks.
    ///
    /// # Arguments
    /// * `arch` - Target [`StackMapArch`] used when encoding [`CallSiteRecord::callee_saved_live_outs`].
    ///
    /// # Returns
    /// Fresh [`FrametableRegistry`] in [`IndexSortState::Sorted`] state for `arch`.
    #[must_use]
    pub const fn with_arch(arch: StackMapArch) -> Self {
        Self {
            entries: RwLock::new(CompactSiteIndex {
                sites: Vec::new(),
                sort_state: IndexSortState::Sorted,
                arch,
            }),
            locs: Vec::new(),
            derived_pairs: Vec::new(),
            registered_stackmap_sections: BTreeSet::new(),
            exact_shadow_stack_active: AtomicBool::new(
                ShadowStackRootMode::target_default().is_exact(),
            ),
        }
    }

    /// Returns `true` when [`ShadowStackRootMode::ExactShadowStackActive`] is enabled on this registry.
    ///
    /// # Returns
    /// `true` when minor/major GC may skip conservative native stack and nursery word scans.
    #[must_use]
    pub fn is_exact_shadow_stack_mode(&self) -> bool {
        self.exact_shadow_stack_active.load(Ordering::Acquire)
    }

    /// Returns the active [`ShadowStackRootMode`] configured on this registry.
    ///
    /// # Returns
    /// [`ShadowStackRootMode::ExactShadowStackActive`] or [`ShadowStackRootMode::ConservativeFallback`].
    #[must_use]
    pub fn shadow_stack_root_mode(&self) -> ShadowStackRootMode {
        if self.is_exact_shadow_stack_mode() {
            ShadowStackRootMode::ExactShadowStackActive
        } else {
            ShadowStackRootMode::ConservativeFallback
        }
    }

    /// Updates the [`ShadowStackRootMode`] of this registry atomically (`Release` store).
    ///
    /// # Arguments
    /// * `mode` - Desired [`ShadowStackRootMode`].
    pub fn set_shadow_stack_root_mode(&self, mode: ShadowStackRootMode) {
        self.exact_shadow_stack_active
            .store(mode.is_exact(), Ordering::Release);
    }

    /// Enables [`ShadowStackRootMode::ExactShadowStackActive`] on this registry (`@olang_rt_enable_exact_shadow_stack_gc`).
    pub fn enable_exact_shadow_stack_mode(&self) {
        self.set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
    }

    /// Returns the current [`IndexSortState`] without triggering lazy sorting.
    ///
    /// # Returns
    /// [`IndexSortState::Sorted`] or [`IndexSortState::Unsorted`].
    #[must_use]
    pub fn sort_state(&self) -> IndexSortState {
        self.entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sort_state
    }

    /// Returns the contiguous [`CompactStackMapLoc`] slice belonging to `entry`.
    ///
    /// # Arguments
    /// * `entry` - [`CompactCallSiteEntry`] retrieved from this registry.
    ///
    /// # Returns
    /// Borrowed slice of [`CompactStackMapLoc`] records.
    #[must_use]
    pub fn site_locations(&self, entry: CompactCallSiteEntry) -> &[CompactStackMapLoc] {
        let start = usize::try_from(entry.loc_start).unwrap_or(0);
        let end = start.saturating_add(usize::from(entry.loc_count));
        self.locs.get(start..end).unwrap_or(&[])
    }

    /// Returns the contiguous [`DerivedSlotRelocation`] slice belonging to `entry`.
    ///
    /// # Arguments
    /// * `entry` - [`CompactCallSiteEntry`] retrieved from this registry.
    ///
    /// # Returns
    /// Borrowed slice of [`DerivedSlotRelocation`] records.
    #[must_use]
    pub fn site_derived_pairs(&self, entry: CompactCallSiteEntry) -> &[DerivedSlotRelocation] {
        let start = usize::from(entry.derived_pairs_start);
        let end = start.saturating_add(usize::from(entry.derived_pairs_count));
        self.derived_pairs.get(start..end).unwrap_or(&[])
    }

    /// Ensures the flat call-site index is sorted and deduplicated by `return_pc`.
    fn ensure_sites_sorted(&self) {
        let already_sorted = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sort_state
            == IndexSortState::Sorted;
        if !already_sorted {
            let mut wguard = self
                .entries
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Reverse before stable sort + dedup so the most recently appended entry wins on duplicate `return_pc`.
            wguard.sites.reverse();
            wguard.sites.sort_by_key(|e| e.return_pc);
            wguard.sites.dedup_by_key(|e| e.return_pc);
            wguard.sort_state = IndexSortState::Sorted;
        }
    }

    /// Executes `f` against the sorted, deduplicated [`CompactCallSiteEntry`] slice, sorting once lazily if [`IndexSortState::Unsorted`].
    ///
    /// # Arguments
    /// * `f` - Closure inspecting `(&[CompactCallSiteEntry], StackMapArch)`.
    ///
    /// # Returns
    /// Result of `f`.
    fn with_sorted_sites<R, F: FnOnce(&[CompactCallSiteEntry], StackMapArch) -> R>(
        &self,
        f: F,
    ) -> R {
        self.ensure_sites_sorted();
        let rguard = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&rguard.sites, rguard.arch)
    }

    /// Binary-searches `sites` for `return_pc` in $O(\log N)$ time.
    ///
    /// # Arguments
    /// * `sites` - Sorted, deduplicated [`CompactCallSiteEntry`] slice.
    /// * `return_pc` - Candidate return address.
    ///
    /// # Returns
    /// `Some(CompactCallSiteEntry)` on hit, or `None`.
    #[inline]
    fn find_site_in_sorted(
        sites: &[CompactCallSiteEntry],
        return_pc: u64,
    ) -> Option<CompactCallSiteEntry> {
        sites
            .binary_search_by_key(&return_pc, |e| e.return_pc)
            .ok()
            .and_then(|idx| sites.get(idx).copied())
    }

    /// Appends a [`FrametableDescriptor`] after applying signed ASLR `vm_slide` to `desc.return_pc`.
    ///
    /// # Arguments
    /// * `desc` - Safepoint descriptor to register.
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    pub fn register_frametable_with_slide(
        &mut self,
        mut desc: FrametableDescriptor,
        vm_slide: i64,
    ) {
        desc.return_pc =
            crate::frametable::apply_vm_slide(desc.return_pc, vm_slide).unwrap_or(desc.return_pc);
        self.register_descriptor(desc);
    }

    /// Appends a [`FrametableDescriptor`] in $O(1)$ amortized time, marking [`IndexSortState::Unsorted`].
    ///
    /// # Arguments
    /// * `desc` - Safepoint descriptor to register.
    pub fn register_descriptor(&mut self, desc: FrametableDescriptor) {
        let idx = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sp_reg = idx.arch.sp_dwarf_reg();
        let loc_start = u32::try_from(self.locs.len()).unwrap_or(u32::MAX);
        for byte_ofs in desc.live_root_byte_offsets {
            self.locs.push(CompactStackMapLoc {
                kind: CompactLocKind::SpIndirect,
                base: StackSlotBase::StackPointer,
                dwarf_reg: sp_reg,
                byte_offset: byte_ofs,
            });
        }
        let added = self
            .locs
            .len()
            .saturating_sub(usize::try_from(loc_start).unwrap_or(0));
        let loc_count = u16::try_from(added).unwrap_or(u16::MAX);
        let derived_start = u16::try_from(self.derived_pairs.len()).unwrap_or(u16::MAX);
        idx.sites.push(CompactCallSiteEntry {
            return_pc: desc.return_pc,
            frame_size_bytes: desc.frame_size_bytes,
            loc_start,
            loc_count,
            csr_mask: 0,
            derived_pairs_start: derived_start,
            derived_pairs_count: 0,
        });
        idx.sort_state = IndexSortState::Unsorted;
    }

    /// Returns `true` if at least one LLVM `StackMap` v3 section has been registered.
    ///
    /// # Returns
    /// `true` when `.llvm_stackmaps` / `__llvm_stackmaps` descriptors are active.
    #[must_use]
    pub const fn has_llvm_stackmaps(&self) -> bool {
        !self.registered_stackmap_sections.is_empty()
    }

    /// Looks up the compact 24-byte [`CompactCallSiteEntry`] for `return_pc` (sorting lazily if needed).
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(CompactCallSiteEntry)` if registered.
    #[must_use]
    pub fn lookup_entry(&self, return_pc: u64) -> Option<CompactCallSiteEntry> {
        self.with_sorted_sites(|sites, _| Self::find_site_in_sorted(sites, return_pc))
    }

    /// Reconstructs optional [`StackMapSiteExtras`] for `return_pc` from the flat buffers.
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(StackMapSiteExtras)` if `return_pc` is registered.
    #[must_use]
    pub fn lookup_extras(&self, return_pc: u64) -> Option<StackMapSiteExtras> {
        let (entry, arch) = self.with_sorted_sites(|sites, arch| {
            Self::find_site_in_sorted(sites, return_pc).map(|e| (e, arch))
        })?;
        let fp_root_byte_offsets: Vec<i32> = self
            .site_locations(entry)
            .iter()
            .filter(|loc| loc.base == StackSlotBase::FramePointer)
            .map(|loc| loc.byte_offset)
            .collect();
        let derived_relocations = self.site_derived_pairs(entry).to_vec();
        let callee_saved_regs = arch.decode_csr_mask(entry.csr_mask);
        Some(StackMapSiteExtras {
            fp_root_byte_offsets,
            derived_relocations,
            callee_saved_regs,
        })
    }

    /// Appends one call site's flat locations, derived pairs, and [`CompactCallSiteEntry`] in $O(1)$ amortized time.
    ///
    /// # Arguments
    /// * `return_pc` - Exact return PC (`function_addr + instruction_offset`).
    /// * `frame_size_bytes` - Enclosing function stack frame size in bytes.
    /// * `relocations` - `(base, derived)` GC relocation pairs for this call site.
    /// * `csr_live_outs` - Callee-saved DWARF register numbers live across this statepoint.
    /// * `arch` - Target [`StackMapArch`].
    fn append_compact_call_site(
        &mut self,
        return_pc: u64,
        frame_size_bytes: u64,
        relocations: &[GcRelocationPair],
        csr_live_outs: &[u16],
        arch: StackMapArch,
    ) {
        let loc_start_usize = self.locs.len();
        let derived_start_usize = self.derived_pairs.len();

        for pair in relocations {
            if let StackMapLocation::Indirect {
                base: b_reg,
                byte_offset: b_ofs,
                byte_size,
            } = pair.base
            {
                let lane_count = (usize::from(byte_size) / 8).max(1);
                for lane in 0..lane_count {
                    let lane_ofs =
                        b_ofs.saturating_add(i32::try_from(lane.saturating_mul(8)).unwrap_or(0));
                    let already_present = self
                        .locs
                        .get(loc_start_usize..)
                        .unwrap_or(&[])
                        .iter()
                        .any(|loc| loc.base == b_reg && loc.byte_offset == lane_ofs);
                    if !already_present {
                        self.locs.push(CompactStackMapLoc {
                            kind: CompactLocKind::from_base(b_reg),
                            base: b_reg,
                            dwarf_reg: b_reg.dwarf_reg_on(arch),
                            byte_offset: lane_ofs,
                        });
                    }
                }
                if let StackMapLocation::Indirect {
                    base: d_reg,
                    byte_offset: d_ofs,
                    ..
                } = pair.derived
                    && (d_reg != b_reg || d_ofs != b_ofs)
                {
                    self.derived_pairs.push(DerivedSlotRelocation {
                        base_reg: b_reg,
                        base_offset: b_ofs,
                        derived_reg: d_reg,
                        derived_offset: d_ofs,
                    });
                }
            }
        }

        let loc_start = u32::try_from(loc_start_usize).unwrap_or(u32::MAX);
        let loc_count =
            u16::try_from(self.locs.len().saturating_sub(loc_start_usize)).unwrap_or(u16::MAX);
        let derived_pairs_start = u16::try_from(derived_start_usize).unwrap_or(u16::MAX);
        let derived_pairs_count =
            u16::try_from(self.derived_pairs.len().saturating_sub(derived_start_usize))
                .unwrap_or(u16::MAX);
        let frame_sz = u32::try_from(frame_size_bytes).unwrap_or(u32::MAX);
        let csr_mask = arch.encode_csr_mask(csr_live_outs);

        let idx = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        idx.arch = arch;
        idx.sites.push(CompactCallSiteEntry {
            return_pc,
            frame_size_bytes: frame_sz,
            loc_start,
            loc_count,
            csr_mask,
            derived_pairs_start,
            derived_pairs_count,
        });
        idx.sort_state = IndexSortState::Unsorted;
    }

    /// Registers a single decoded [`CallSiteRecord`] from [`StackMapSectionParser`].
    ///
    /// # Arguments
    /// * `rec` - Decoded LLVM `StackMap` v3 [`CallSiteRecord`].
    pub fn register_call_site_record(&mut self, rec: &CallSiteRecord) {
        let arch = self
            .entries
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .arch;
        self.register_call_site_record_for_arch(rec, arch);
    }

    /// Registers a single decoded [`CallSiteRecord`] using `arch`'s callee-saved register ABI.
    ///
    /// # Arguments
    /// * `rec` - Decoded LLVM `StackMap` v3 [`CallSiteRecord`].
    /// * `arch` - Target [`StackMapArch`] governing `rec.callee_saved_live_outs`.
    pub fn register_call_site_record_for_arch(&mut self, rec: &CallSiteRecord, arch: StackMapArch) {
        self.append_compact_call_site(
            rec.return_pc,
            rec.frame_size_bytes,
            &rec.relocations,
            &rec.callee_saved_live_outs,
            arch,
        );
    }

    /// Streams and appends an LLVM `StackMap` v3 byte slice in $O(1)$ amortized time per call site
    /// (`section_id` deduplicates repeated C-init calls).
    ///
    /// # Arguments
    /// * `section_id` - Unique address of the static section (`0` disables address deduplication in unit tests).
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
    /// * `arch` - Target [`StackMapArch`].
    ///
    /// # Returns
    /// Number of call-site entries newly appended (`0` if `section_id` was already registered).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `bytes` fails `StackMap` v3 validation.
    pub fn register_llvm_stackmap_bytes(
        &mut self,
        section_id: usize,
        bytes: &[u8],
        arch: StackMapArch,
    ) -> OlangResult<usize> {
        self.register_llvm_stackmap_bytes_with_slide(section_id, bytes, arch, 0)
    }

    /// Streams and appends an LLVM `StackMap` v3 byte slice while applying ASLR `vm_slide` to all
    /// function and return PCs, and registers each function entry in the `Marshal.Closures` code table.
    ///
    /// # Arguments
    /// * `section_id` - Unique address of the static section (`0` disables address deduplication in unit tests).
    /// * `bytes` - Raw `.llvm_stackmaps` / `__llvm_stackmaps` byte slice.
    /// * `arch` - Target [`StackMapArch`].
    /// * `vm_slide` - Signed ASLR virtual-memory slide offset in bytes.
    ///
    /// # Returns
    /// Number of call-site entries newly appended (`0` if `section_id` was already registered).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `bytes` fails `StackMap` v3 validation or `vm_slide` overflows.
    pub fn register_llvm_stackmap_bytes_with_slide(
        &mut self,
        section_id: usize,
        bytes: &[u8],
        arch: StackMapArch,
        vm_slide: i64,
    ) -> OlangResult<usize> {
        if section_id != 0 && self.registered_stackmap_sections.contains(&section_id) {
            return Ok(0);
        }
        let (orig_sites_len, orig_state, orig_arch) = {
            let idx = self
                .entries
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (idx.sites.len(), idx.sort_state, idx.arch)
        };
        let orig_locs_len = self.locs.len();
        let orig_derived_len = self.derived_pairs.len();
        let mut added_sites = 0_usize;

        let parse_res =
            StackMapSectionParser::visit_section_bytes_with_slide(bytes, arch, vm_slide, |site| {
                crate::marshal::register_code_pointer(site.function_addr);
                self.append_compact_call_site(
                    site.return_pc,
                    site.frame_size_bytes,
                    site.relocations,
                    site.callee_saved_live_outs,
                    arch,
                );
                added_sites = added_sites.saturating_add(1);
            });
        if let Err(err) = parse_res {
            self.locs.truncate(orig_locs_len);
            self.derived_pairs.truncate(orig_derived_len);
            let idx = self
                .entries
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.sites.truncate(orig_sites_len);
            idx.sort_state = orig_state;
            idx.arch = orig_arch;
            return Err(err);
        }

        if added_sites > 0 {
            let key = if section_id != 0 {
                section_id
            } else {
                usize::MAX
            };
            let _ = self.registered_stackmap_sections.insert(key);
        }
        Ok(added_sites)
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

    /// Reconstructs the [`FrametableDescriptor`] (`SP`-relative offsets) for `return_pc`.
    ///
    /// # Arguments
    /// * `return_pc` - Return PC recorded at a call/safepoint frame.
    ///
    /// # Returns
    /// `Some(FrametableDescriptor)` if registered.
    #[must_use]
    pub fn lookup(&self, return_pc: u64) -> Option<FrametableDescriptor> {
        let entry = self.lookup_entry(return_pc)?;
        let live_root_byte_offsets = self
            .site_locations(entry)
            .iter()
            .filter(|loc| loc.base == StackSlotBase::StackPointer)
            .map(|loc| loc.byte_offset)
            .collect();
        Some(FrametableDescriptor {
            return_pc: entry.return_pc,
            frame_size_bytes: entry.frame_size_bytes,
            live_root_byte_offsets,
        })
    }

    /// Returns the total number of unique registered safepoint PCs (lazily deduplicating if needed).
    ///
    /// # Returns
    /// Unique descriptor count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.with_sorted_sites(|sites, _| sites.len())
    }

    /// Returns `true` if no descriptors have been registered.
    ///
    /// # Returns
    /// `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Snapshot of a single domain's live minor bump-allocation interval `[floor_addr, end_addr)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YoungNurseryBounds {
    /// Lowest live first-field word address (`young_ptr + 8`).
    pub floor_addr: usize,
    /// One-past-highest word address (`young_end`).
    pub end_addr: usize,
}

impl YoungNurseryBounds {
    /// Captures the live allocated young block range `[young_ptr + 8, young_end)` of `domain_state`.
    ///
    /// # Arguments
    /// * `domain_state` - Inspected [`CamlDomainState`].
    ///
    /// # Returns
    /// Corresponding [`YoungNurseryBounds`].
    #[must_use]
    pub fn from_domain_state(domain_state: &CamlDomainState) -> Self {
        Self {
            floor_addr: domain_state.young_ptr.addr().saturating_add(8),
            end_addr: domain_state.young_end.addr(),
        }
    }

    /// Tests whether `val` is a heap block pointer strictly inside `[self.floor_addr, self.end_addr)`.
    ///
    /// # Arguments
    /// * `val` - Candidate [`RuntimeValue`].
    ///
    /// # Returns
    /// `true` iff `val.is_block()` and its address lies in `[floor_addr, end_addr)`.
    #[must_use]
    #[inline]
    pub fn contains_value(self, val: RuntimeValue) -> bool {
        if !val.is_block() {
            return false;
        }
        let addr = usize::try_from(val.raw()).unwrap_or(0);
        self.floor_addr <= addr && addr < self.end_addr
    }
}

/// Tests whether `val` lies inside any active domain nursery in `nurseries`.
///
/// # Arguments
/// * `nurseries` - Slice of active domain [`YoungNurseryBounds`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a young block in at least one nursery in `nurseries`.
#[must_use]
#[inline]
pub fn is_young_in_nurseries(nurseries: &[YoungNurseryBounds], val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    nurseries
        .iter()
        .any(|b| b.floor_addr <= addr && addr < b.end_addr)
}

/// Tests whether `val` points into `domain_state`'s live allocated minor bump region `[young_ptr + 8, young_end)`.
///
/// # Arguments
/// * `domain_state` - Owning [`CamlDomainState`].
/// * `val` - Candidate [`RuntimeValue`].
///
/// # Returns
/// `true` if `val` is a block pointer strictly inside `[young_ptr + 8, young_end)`.
#[must_use]
pub fn is_young_block(domain_state: &CamlDomainState, val: RuntimeValue) -> bool {
    if !val.is_block() {
        return false;
    }
    let addr = usize::try_from(val.raw()).unwrap_or(0);
    let floor = domain_state.young_ptr.addr().saturating_add(8);
    let end = domain_state.young_end.addr();
    (floor..end).contains(&addr)
}

/// Cumulative minor GC allocation and promotion counters for a domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MinorGcStats {
    /// Cumulative payload words bump-allocated in the minor arena.
    pub minor_allocated_words: u64,
    /// Cumulative payload words promoted from minor to major heap.
    pub promoted_words: u64,
    /// Number of completed minor GC collections on this domain.
    pub minor_collections: u64,
    /// Arena words (`wosize + 1`) already accounted via [`try_alloc_young`] in the active nursery cycle.
    pub accounted_arena_words: u64,
}

impl MinorGcStats {
    /// Returns cumulative minor-allocated words including any inline compiler bump allocations
    /// currently occupying `[young_ptr, young_end)` that bypassed [`try_alloc_young`].
    ///
    /// # Arguments
    /// * `domain_state` - Owning [`CamlDomainState`] whose nursery pointers are inspected.
    ///
    /// # Returns
    /// Cumulative minor-allocated words on this domain.
    #[must_use]
    pub fn effective_minor_words(&self, domain_state: &CamlDomainState) -> u64 {
        let used_arena_words = u64::try_from(
            domain_state
                .young_end
                .addr()
                .saturating_sub(domain_state.young_ptr.addr())
                / 8,
        )
        .unwrap_or(0);
        let inline_extra = used_arena_words.saturating_sub(self.accounted_arena_words);
        self.minor_allocated_words.saturating_add(inline_extra)
    }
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
    let limit = domain_state.young_limit.load(Ordering::Acquire);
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
    let hdr_ptr = unsafe { domain_state.young_ptr.as_mut_ptr().sub(total_words) };
    domain_state.young_ptr = AbiPtr64::from_mut_ptr(hdr_ptr);
    let hdr = GcHeaderWord::encode(wosize, GcColor::Zero, tag);
    // SAFETY: `hdr_ptr` has `total_words` writable words inside the minor arena.
    let val = unsafe { RuntimeValue::init_block_at(hdr_ptr, hdr, fill_word)? };
    stats.minor_allocated_words = stats.minor_allocated_words.saturating_add(wosize.words());
    stats.accounted_arena_words = stats
        .accounted_arena_words
        .saturating_add(u64::try_from(total_words).unwrap_or(0));
    Ok(Some(val))
}
