// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `DomainSweepCursor`, concurrent bitmap sweeping, `BiBOP` evacuating compaction, and `Infix_tag` relocation.

use super::mark_and_ephemerons::set_header_color_atomic;
use super::{
    EPHEM_INLINE_MAGIC_RAW, Idle, LargeBlockEntry, MajorGcCycle, MajorGcPhase, MajorGcStats,
    MajorHeap, MarkColor, NUM_POOL_SIZE_CLASSES, PoolSizeClass, RunnableFinalizer,
    SLAB_BITMAP_WORDS, SlabHeader, SlabSlotState, WEAK_INLINE_MAGIC_RAW,
};
use crate::ports::{ArenaRegion, OsMemoryPort};
use crate::value::{DecodedHeader, RuntimeValue, ephe_none_sentinel_raw};
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, GcColor};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Per-domain `BiBOP` slab sweep cursor enabling partitioned concurrent bitmap sweeping across domains.
#[derive(Debug, Default)]
pub struct DomainSweepCursor {
    /// Assigned `32 KiB`-aligned slab base addresses reserved (`claimed_flag == 1`) for this domain's sweep.
    slabs: Vec<usize>,
    /// Current slab index inside `slabs`.
    slab_idx: usize,
    /// Next 64-bit bitmap word index (`0..=SLAB_BITMAP_WORDS`) in `slabs[slab_idx]`.
    word_idx: usize,
    /// Remaining `u64::trailing_zeros` even-bit occupancy mask for the active bitmap word.
    word_occ: u64,
}

impl DomainSweepCursor {
    /// Creates an idle [`DomainSweepCursor`].
    ///
    /// # Returns
    /// Empty [`DomainSweepCursor`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slabs: Vec::new(),
            slab_idx: 0,
            word_idx: 0,
            word_occ: 0,
        }
    }

    /// Installs a newly partitioned batch of `32 KiB` slab base addresses onto this sweep cursor.
    ///
    /// # Arguments
    /// * `assigned_slabs` - Reserved slab base addresses to sweep.
    pub fn assign_slabs(&mut self, assigned_slabs: Vec<usize>) {
        self.slabs = assigned_slabs;
        self.slab_idx = 0;
        self.word_idx = 0;
        self.word_occ = 0;
    }

    /// Returns `true` once all assigned slabs in this cursor have finished bitmap sweeping.
    ///
    /// # Returns
    /// `true` when no sweep work remains in this cursor.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.slab_idx >= self.slabs.len()
    }

    /// Returns the number of untouched + active slabs remaining in this cursor.
    ///
    /// # Returns
    /// Remaining slab count.
    #[must_use]
    pub const fn remaining_slabs(&self) -> usize {
        self.slabs.len().saturating_sub(self.slab_idx)
    }

    /// Steals up to half of `victim`'s not-yet-started trailing slabs (`> victim.slab_idx`) when `self` is finished.
    ///
    /// # Arguments
    /// * `victim` - Peer domain's [`DomainSweepCursor`].
    ///
    /// # Returns
    /// Number of untouched slabs transferred from `victim` to `self`.
    pub fn steal_untouched_from(&mut self, victim: &mut Self) -> usize {
        if !self.is_finished() {
            return 0;
        }
        let untouched_start = victim.slab_idx.saturating_add(1);
        if victim.slabs.len() <= untouched_start {
            return 0;
        }
        let untouched_count = victim.slabs.len().saturating_sub(untouched_start);
        let steal_count = untouched_count.div_ceil(2);
        let split_at = victim.slabs.len().saturating_sub(steal_count);
        let stolen = victim.slabs.split_off(split_at);
        let n = stolen.len();
        self.assign_slabs(stolen);
        n
    }
}

impl<M: OsMemoryPort> MajorHeap<M> {
    /// Finishes the marking phase at Mark-Termination STW: converges ephemerons in $O(E)$, processes
    /// `Gc.finalise` (with resurrection), clears dead inline `Weak`/`Ephemeron` slots, enqueues
    /// `Gc.finalise_last`, reserves unclaimed slabs for sweeping, and transitions to `Sweeping`.
    ///
    /// # Returns
    /// Number of resurrected first-pass finalizer targets.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on heap invariant failure.
    ///
    /// # Safety
    /// Heap blocks and registered weak/ephemeron/finaliser values must be valid at STW.
    pub unsafe fn finish_marking_into_sweeping(&mut self) -> OlangResult<usize> {
        // SAFETY: Caller guarantees heap validity at Mark-Termination STW.
        unsafe { self.converge_ephemerons_fixed_point()? };

        let mut retained_first = VecDeque::new();
        let mut resurrected = Vec::new();
        while let Some(reg) = self.first_finalisers.pop_front() {
            // SAFETY: `reg.target` was validated on registration.
            if unsafe { self.is_value_marked_live(reg.target)? } {
                retained_first.push_back(reg);
            } else {
                self.runnable_finalisers
                    .push_back(RunnableFinalizer::FirstPass {
                        callback: reg.callback,
                        target: reg.target,
                    });
                resurrected.push(reg.target);
            }
        }
        self.first_finalisers = retained_first;
        let resurrected_count = resurrected.len();

        if !resurrected.is_empty() {
            for target in resurrected {
                // SAFETY: Resurrecting `target` keeps it alive while `FirstPass` callback runs.
                unsafe { self.shade_value(target)? };
            }
            // SAFETY: Re-converging ephemerons after resurrection.
            unsafe { self.converge_ephemerons_fixed_point()? };
        }

        let mut retained_last = VecDeque::new();
        while let Some(reg) = self.last_finalisers.pop_front() {
            // SAFETY: `reg.target` was validated on registration.
            if unsafe { self.is_value_marked_live(reg.target)? } {
                retained_last.push_back(reg);
            } else {
                self.runnable_finalisers
                    .push_back(RunnableFinalizer::LastPass {
                        callback: reg.callback,
                    });
            }
        }
        self.last_finalisers = retained_last;

        // SAFETY: Marking and resurrection are complete; clear dead inline weak/ephemeron entries.
        unsafe { self.clear_dead_weak_and_ephemerons()? };

        // Remove all slabs from `partial_slabs` and reserve unclaimed slabs (`claimed_flag = 1`) for concurrent sweeping!
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let mut sweepable_slabs = Vec::with_capacity(self.slab_bases.len());
        for &slab_base in &self.slab_bases {
            let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
            // SAFETY: `slab_base` is a live registered `SlabHeader`.
            unsafe {
                if (*slab_ptr).claimed_flag == 0 {
                    (*slab_ptr).claimed_flag = 1;
                    sweepable_slabs.push(slab_base);
                } else {
                    let cap = (*slab_ptr).capacity_slots;
                    for slot_idx in 0..cap {
                        let st = (*slab_ptr).bitmap.get(slot_idx);
                        if matches!(st, SlabSlotState::Black | SlabSlotState::Gray) {
                            (*slab_ptr)
                                .bitmap
                                .set_atomic(slot_idx, SlabSlotState::White);
                            let f0_ptr = (*slab_ptr).slot_header_ptr(slot_idx).add(1);
                            let blk = RuntimeValue::from_block_ptr(f0_ptr)?;
                            let _ = set_header_color_atomic(blk, GcColor::Zero)?;
                        }
                    }
                }
            }
        }
        self.sweep_cursor.assign_slabs(sweepable_slabs);
        self.sweep_large_entries = self
            .large_blocks
            .entries
            .iter()
            .map(|(&addr, &entry)| (addr, entry))
            .collect();
        self.stats.last_swept_blocks = 0;
        self.phase = MajorGcPhase::Sweeping;
        if self.sweep_cursor.is_finished() && self.sweep_large_entries.is_empty() {
            self.complete_sweeping_cycle();
        }
        Ok(resurrected_count)
    }

    /// Partitions the active sweep slabs evenly across `domain_cursors` for concurrent per-domain sweeping.
    ///
    /// # Arguments
    /// * `domain_cursors` - Mutable slice of per-domain [`DomainSweepCursor`]s.
    pub fn partition_sweep_slabs_across_domains(
        &mut self,
        domain_cursors: &mut [&mut DomainSweepCursor],
    ) {
        if domain_cursors.is_empty() || self.sweep_cursor.is_finished() {
            return;
        }
        let all_slabs = core::mem::take(&mut self.sweep_cursor.slabs);
        self.sweep_cursor = DomainSweepCursor::new();
        let n_doms = domain_cursors.len();
        for (idx, cursor) in domain_cursors.iter_mut().enumerate() {
            let bucket: Vec<usize> = all_slabs
                .iter()
                .copied()
                .skip(idx)
                .step_by(n_doms)
                .collect();
            cursor.assign_slabs(bucket);
        }
    }

    /// Finalizes a fully swept `32 KiB` slab (reserved with `claimed_flag == 1` during sweep):
    /// clears `claimed_flag = 0` and either unmaps it via `OsMemoryPort::release_arena` if empty
    /// or returns it to `partial_slabs`.
    ///
    /// # Arguments
    /// * `slab_base` - `32 KiB`-aligned slab base address.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if `release_arena` fails when unmapping an empty slab.
    ///
    /// # Safety
    /// Caller must ensure `slab_base` has just finished bitmap sweeping.
    unsafe fn finalize_swept_slab(&mut self, slab_base: usize) -> OlangResult<()> {
        let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
        // SAFETY: `slab_base` was reserved exclusively for sweeping (`claimed_flag == 1`).
        let (live_slots, cls, has_space) = unsafe {
            (*slab_ptr).claimed_flag = 0;
            (
                (*slab_ptr).live_slots,
                (*slab_ptr).size_class(),
                (*slab_ptr).has_free_space(),
            )
        };
        if live_slots == 0 {
            let _ = self.slab_bases.remove(&slab_base);
            // SAFETY: `live_slots == 0` and `claimed_flag == 0` guarantees zero live references into `backing_region`.
            let region = unsafe { (*slab_ptr).backing_region };
            unsafe { self.memory.release_arena(region)? };
            self.refresh_slab_address_bounds();
        } else if has_space {
            self.partial_list_mut(cls).push(slab_base);
        }
        Ok(())
    }

    /// Sweeps one occupied `BiBOP` slab slot (`White` -> recycle & custom finalize; survivor -> `White`).
    ///
    /// # Arguments
    /// * `slab_ptr` - Enclosing `*mut SlabHeader`.
    /// * `slot_idx` - Occupied slot index (`0..capacity_slots`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if resetting a surviving block header fails.
    ///
    /// # Safety
    /// `slab_ptr` must be valid and `slot_idx` must be an occupied (`!= Free`) slot.
    unsafe fn sweep_single_slab_slot(
        &mut self,
        slab_ptr: *mut SlabHeader,
        slot_idx: u16,
    ) -> OlangResult<()> {
        // SAFETY: `slab_ptr` is exclusively reserved by the sweeping cursor (`claimed_flag == 1`).
        let state = unsafe { (*slab_ptr).bitmap.get(slot_idx) };
        if state == SlabSlotState::White {
            // SAFETY: Recycling dead `White` slot into intrusive slab freelist.
            let (addr, exact_words) = unsafe { (*slab_ptr).recycle_swept_slot(slot_idx) };
            self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
            self.stats.live_words = self.stats.live_words.saturating_sub(exact_words);
            self.stats.last_swept_blocks = self.stats.last_swept_blocks.saturating_add(1);
            if let Some(fin_fn) = self.custom_finalizers.remove(&addr) {
                let c_val = addr.cast_signed();
                // SAFETY: `c_val` is the valid `Custom_tag` block `value` right before reclamation.
                unsafe { fin_fn(c_val) };
            }
        } else {
            // SAFETY: Resetting surviving (`Black` / `Gray`) slot to `White` (`GcColor::Zero`) for next cycle.
            unsafe {
                (*slab_ptr)
                    .bitmap
                    .set_atomic(slot_idx, SlabSlotState::White);
                let f0_ptr = (*slab_ptr).slot_header_ptr(slot_idx).add(1);
                let blk = RuntimeValue::from_block_ptr(f0_ptr)?;
                let _ = set_header_color_atomic(blk, GcColor::Zero)?;
            }
        }
        Ok(())
    }

    /// Sweeps one oversized (`> 128`-word) block `(addr, entry)` from [`LargeBlockList`](super::LargeBlockList).
    ///
    /// # Arguments
    /// * `addr` - Oversized block `field0` address.
    /// * `entry` - Snapshot [`LargeBlockEntry`] metadata at the end of marking.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if `OsMemoryPort::release_arena` fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    unsafe fn sweep_single_large_block(
        &mut self,
        addr: u64,
        entry: LargeBlockEntry,
    ) -> OlangResult<()> {
        if entry.color == MarkColor::White {
            self.large_blocks.entries.remove(&addr);
            self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
            self.stats.live_words = self.stats.live_words.saturating_sub(entry.wosize_words);
            self.stats.last_swept_blocks = self.stats.last_swept_blocks.saturating_add(1);
            if let Some(fin_fn) = entry.custom_finalize {
                let c_val = addr.cast_signed();
                // SAFETY: Invoking C finalizer prior to `release_arena`.
                unsafe { fin_fn(c_val) };
            }
            // SAFETY: `addr` was unmarked and removed from `self.large_blocks`.
            unsafe { self.memory.release_arena(entry.region)? };
        } else {
            self.large_blocks.entries.entry(addr).and_modify(|e| {
                e.color = MarkColor::White;
            });
            let blk = RuntimeValue::from_raw(addr);
            // SAFETY: Reset surviving header color to `GcColor::Zero`.
            let _ = unsafe { set_header_color_atomic(blk, GcColor::Zero)? };
        }
        Ok(())
    }

    /// Advances bitmap sweeping on `cursor` (plus `sweep_large_entries`) by up to `max_blocks`.
    ///
    /// # Arguments
    /// * `cursor` - Domain or central [`DomainSweepCursor`].
    /// * `max_blocks` - Maximum occupied blocks to inspect.
    ///
    /// # Returns
    /// Number of occupied blocks swept in this step.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if releasing an empty slab or large arena fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    pub unsafe fn advance_sweep_cursor(
        &mut self,
        cursor: &mut DomainSweepCursor,
        max_blocks: usize,
    ) -> OlangResult<usize> {
        let mut inspected = 0_usize;
        while inspected < max_blocks {
            if let Some(&slab_base) = cursor.slabs.get(cursor.slab_idx) {
                let slab_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(slab_base);
                while cursor.word_occ == 0 && cursor.word_idx < SLAB_BITMAP_WORDS {
                    let w_idx = cursor.word_idx;
                    cursor.word_idx = cursor.word_idx.saturating_add(1);
                    // SAFETY: `slab_base` is reserved (`claimed_flag == 1`) throughout its sweep step.
                    let occ = unsafe { (*slab_ptr).bitmap.occupied_even_bits(w_idx) };
                    if occ != 0 {
                        cursor.word_occ = occ;
                    }
                }
                if cursor.word_occ == 0 {
                    // SAFETY: All 64 bitmap words of `slab_base` have been swept.
                    unsafe { self.finalize_swept_slab(slab_base)? };
                    cursor.slab_idx = cursor.slab_idx.saturating_add(1);
                    cursor.word_idx = 0;
                    continue;
                }
                let bit_pos = cursor.word_occ.trailing_zeros();
                cursor.word_occ &= cursor.word_occ.wrapping_sub(1);
                let word_base = u16::try_from(cursor.word_idx.saturating_sub(1).saturating_mul(32))
                    .unwrap_or(0);
                let slot_idx = word_base.saturating_add(u16::try_from(bit_pos >> 1).unwrap_or(0));
                inspected = inspected.saturating_add(1);
                // SAFETY: `slot_idx` is an occupied slot in `slab_ptr`.
                unsafe { self.sweep_single_slab_slot(slab_ptr, slot_idx)? };
                continue;
            }

            let Some((large_addr, large_entry)) = self.sweep_large_entries.pop_front() else {
                break;
            };
            inspected = inspected.saturating_add(1);
            // SAFETY: Sweeping oversized block.
            unsafe { self.sweep_single_large_block(large_addr, large_entry)? };
        }
        Ok(inspected)
    }

    /// Transitions [`MajorHeap`] from `Sweeping` back to `Idle` once all sweep cursors and large entries finish.
    pub fn complete_sweeping_cycle(&mut self) {
        self.sweep_cursor = DomainSweepCursor::new();
        self.refresh_slab_address_bounds();
        self.prune_dead_dirty_direct_shr_blocks();
        self.phase = MajorGcPhase::Idle;
        self.live_words_after_last_major = self.stats.live_words;
        self.stats.major_collections = self.stats.major_collections.saturating_add(1);
    }

    /// Sweeps up to `max_blocks` from the central `sweep_cursor` and transitions to `Idle` when finished.
    ///
    /// # Arguments
    /// * `max_blocks` - Maximum blocks to inspect (`usize::MAX` to finish sweeping).
    ///
    /// # Returns
    /// Number of occupied blocks inspected.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) if arena release fails.
    ///
    /// # Safety
    /// Swept `White` blocks must have no remaining live mutator references.
    pub(super) unsafe fn advance_sweeping(&mut self, max_blocks: usize) -> OlangResult<usize> {
        let mut cursor = core::mem::take(&mut self.sweep_cursor);
        // SAFETY: Caller upholds sweep invariants.
        let res = unsafe { self.advance_sweep_cursor(&mut cursor, max_blocks) };
        self.sweep_cursor = cursor;
        let inspected = res?;
        if self.sweep_cursor.is_finished() && self.sweep_large_entries.is_empty() {
            self.complete_sweeping_cycle();
        }
        Ok(inspected)
    }

    /// Executes full evacuating `BiBOP` pool compaction (`Gc.compact`): runs a full major collection,
    /// evacuates surviving blocks out of sparse `32 KiB` slabs into dense target slabs with forwarding
    /// headers, rewrites all root/slab/large-block/weak/ephemeron/`Infix_tag` pointers in a single
    /// linear pass, releases emptied `32 KiB` slabs back to the OS, and increments `compactions`.
    ///
    /// # Arguments
    /// * `root_slots` - All live relocateable `*mut u64` root slots across domains and globals.
    ///
    /// # Returns
    /// Updated [`MajorGcStats`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on corrupted headers or OS arena release failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at STW, all domain slab caches have been released,
    /// and every pointer in `root_slots` is a valid relocateable `*mut u64` slot.
    pub unsafe fn compact(&mut self, root_slots: &[*mut u64]) -> OlangResult<MajorGcStats> {
        let empty_pins = BTreeSet::new();
        // SAFETY: Caller upholds all `compact_with_pinned_slabs` invariants with zero pinned slabs.
        let (stats, _) = unsafe { self.compact_with_pinned_slabs(root_slots, &empty_pins)? };
        Ok(stats)
    }

    /// Executes evacuating `BiBOP` pool compaction while leaving any slab in `pinned_slabs` stationary
    /// as a dense target slab (supporting Bartlett conservative-stack pinning when C/Rust test frames
    /// hold unrooted register copies) and returning `(MajorGcStats, old_to_new_relocations)`.
    ///
    /// # Arguments
    /// * `root_slots` - All live `*mut u64` root slots across domains and globals.
    /// * `pinned_slabs` - Optional set of `32 KiB` slab base addresses kept stationary as target slabs.
    ///
    /// # Returns
    /// Pair `(MajorGcStats, relocation_map)` mapping evacuated `old_field0_addr -> new_field0_addr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on corrupted headers or OS arena release failure.
    ///
    /// # Safety
    /// Caller must ensure all mutators are paused at STW, all domain slab caches have been released,
    /// and every pointer in `root_slots` is dereferenceable.
    pub unsafe fn compact_with_pinned_slabs(
        &mut self,
        root_slots: &[*mut u64],
        pinned_slabs: &BTreeSet<usize>,
    ) -> OlangResult<(MajorGcStats, BTreeMap<u64, u64>)> {
        // SAFETY: Run full major GC first so dead objects and completely empty slabs are already reclaimed.
        let _ = unsafe { self.collect_full_major(root_slots)? };
        let cycle = MajorGcCycle::<Idle>::new(self.mark_epoch).enter_evacuating_compaction();

        let mut relocations: BTreeMap<u64, u64> = BTreeMap::new();
        let mut emptied_slabs: Vec<usize> = Vec::new();

        for cls in (0..NUM_POOL_SIZE_CLASSES).filter_map(PoolSizeClass::from_index) {
            // SAFETY: Packing sparse movable slabs of `cls` into dense target slabs of `cls`.
            unsafe {
                self.evacuate_sparse_slabs_for_class(
                    cls,
                    pinned_slabs,
                    &mut relocations,
                    &mut emptied_slabs,
                );
            }
        }

        if !relocations.is_empty() {
            for &base in &emptied_slabs {
                let _ = self.slab_bases.remove(&base);
            }
            // SAFETY: Rewriting all root slots, finalizer targets, and surviving heap blocks in one linear pass.
            unsafe { self.rewrite_all_compacted_pointers(root_slots, &relocations)? };
            for base in emptied_slabs {
                let sptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(base);
                // SAFETY: `base` was completely evacuated and removed from `self.slab_bases`.
                let region = unsafe { (*sptr).backing_region };
                unsafe { self.memory.release_arena(region)? };
            }
            self.rebuild_partial_slab_lists();
            self.refresh_slab_address_bounds();
        }

        let _idle = cycle.finish_compaction_into_idle(relocations.len());
        self.stats.compactions = self.stats.compactions.saturating_add(1);
        let _ = self.compute_heap_stat_snapshot();
        Ok((self.stats, relocations))
    }

    /// Evacuates sparse movable slabs belonging to `cls` into dense target slabs of `cls`.
    ///
    /// # Arguments
    /// * `cls` - Target [`PoolSizeClass`].
    /// * `pinned_slabs` - Stationary slabs eligible only as evacuation destinations.
    /// * `relocations` - Output `old_addr -> new_addr` forwarding map (including `Infix_tag` interior offsets).
    /// * `emptied_slabs` - Output list of completely evacuated `32 KiB` source slab base addresses.
    ///
    /// # Safety
    /// Must run at STW with all domain slab caches released (`claimed_flag == 0`).
    unsafe fn evacuate_sparse_slabs_for_class(
        &mut self,
        cls: PoolSizeClass,
        pinned_slabs: &BTreeSet<usize>,
        relocations: &mut BTreeMap<u64, u64>,
        emptied_slabs: &mut Vec<usize>,
    ) {
        let mut pinned_targets: Vec<usize> = Vec::new();
        let mut movable: Vec<(usize, u16)> = Vec::new();
        for &base in &self.slab_bases {
            let sptr = core::ptr::with_exposed_provenance::<SlabHeader>(base);
            // SAFETY: `base` is a live `SlabHeader`.
            let (s_cls, live, claimed) = unsafe {
                (
                    (*sptr).size_class(),
                    (*sptr).live_slots,
                    (*sptr).claimed_flag,
                )
            };
            if s_cls != cls || claimed != 0 {
                continue;
            }
            if pinned_slabs.contains(&base) {
                pinned_targets.push(base);
            } else {
                movable.push((base, live));
            }
        }
        // Densest slabs first (`b.1.cmp(&a.1)`), sparsest candidate evacuation sources at the tail.
        movable.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let cap = usize::from(cls.slots_per_slab());
        let pinned_free: usize = pinned_targets
            .iter()
            .map(|&b| {
                let p = core::ptr::with_exposed_provenance::<SlabHeader>(b);
                // SAFETY: `b` is a live `SlabHeader`.
                cap.saturating_sub(usize::from(unsafe { (*p).live_slots }))
            })
            .sum();
        let movable_free_prefix: usize = movable
            .iter()
            .map(|&(_, live)| cap.saturating_sub(usize::from(live)))
            .sum();
        let mut total_free_in_all = pinned_free.saturating_add(movable_free_prefix);

        let mut target_chain: Vec<usize> = pinned_targets;
        target_chain.extend(movable.iter().map(|&(b, _)| b));
        let mut dst_cursor = 0_usize;

        while let Some(&(src_base, src_live_u16)) = movable.last() {
            let src_live = usize::from(src_live_u16);
            let src_own_free = cap.saturating_sub(src_live);
            let free_excluding_src = total_free_in_all.saturating_sub(src_own_free);
            if free_excluding_src < src_live {
                break;
            }
            let _ = movable.pop();
            let _ = target_chain.pop();
            // SAFETY: `free_excluding_src >= src_live` guarantees `target_chain` has capacity for every live slot in `src_base`.
            unsafe {
                self.evacuate_all_slots_of_slab(
                    src_base,
                    &target_chain,
                    &mut dst_cursor,
                    relocations,
                );
            }
            total_free_in_all = free_excluding_src.saturating_sub(src_live);
            emptied_slabs.push(src_base);
        }
    }

    /// Evacuates every occupied slot of `src_base` into free slots of `targets`, installing forwarding
    /// headers (`GcColor::Three`) in `src_base` and recording `old -> new` (plus `Infix_tag`) relocations.
    ///
    /// # Arguments
    /// * `src_base` - Source `32 KiB` slab base address being emptied.
    /// * `targets` - Ordered dense target slab base addresses with sufficient combined free slots.
    /// * `dst_cursor` - Current index into `targets`.
    /// * `relocations` - Output `old_addr -> new_addr` map.
    ///
    /// # Safety
    /// `targets` must be disjoint from `src_base` and have combined free space `>= src_base.live_slots`.
    unsafe fn evacuate_all_slots_of_slab(
        &mut self,
        src_base: usize,
        targets: &[usize],
        dst_cursor: &mut usize,
        relocations: &mut BTreeMap<u64, u64>,
    ) {
        let src_ptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(src_base);
        let mut src_slots: Vec<(u16, *mut u64)> = Vec::new();
        for w_idx in 0..SLAB_BITMAP_WORDS {
            // SAFETY: `src_base` is a live `SlabHeader`.
            let mut occ = unsafe { (*src_ptr).bitmap.occupied_even_bits(w_idx) };
            let word_base = u16::try_from(w_idx.saturating_mul(32)).unwrap_or(0);
            while occ != 0 {
                let bit_pos = occ.trailing_zeros();
                occ &= occ.wrapping_sub(1);
                let slot_idx = word_base.saturating_add(u16::try_from(bit_pos >> 1).unwrap_or(0));
                // SAFETY: `slot_idx` is an occupied slot in `src_ptr`.
                src_slots.push((slot_idx, unsafe { (*src_ptr).slot_header_ptr(slot_idx) }));
            }
        }
        let needed = src_slots.len();
        let mut dst_slots: Vec<*mut u64> = Vec::with_capacity(needed);
        for (idx, &dst_base) in targets.iter().enumerate().skip(*dst_cursor) {
            *dst_cursor = idx;
            let dst_slab = core::ptr::with_exposed_provenance_mut::<SlabHeader>(dst_base);
            // SAFETY: `dst_base` is a live target `SlabHeader`.
            while dst_slots.len() < needed
                && let Some(p) = unsafe { (*dst_slab).try_alloc_slot(SlabSlotState::White) }
            {
                dst_slots.push(p);
            }
            if dst_slots.len() == needed {
                break;
            }
        }

        for ((slot_idx, src_hdr), dst_hdr) in src_slots.into_iter().zip(dst_slots) {
            // SAFETY: Copying occupied slot `slot_idx` from `src_ptr` to disjoint `dst_hdr`.
            unsafe {
                let raw_hdr = src_hdr.read();
                let decoded = DecodedHeader::from_raw(raw_hdr);
                let copy_words = usize::try_from(decoded.wosize_words)
                    .unwrap_or(0)
                    .saturating_add(1);
                core::ptr::copy_nonoverlapping(src_hdr, dst_hdr, copy_words);

                let old_f0 = u64::try_from(src_hdr.add(1).expose_provenance()).unwrap_or(0);
                let new_f0 = u64::try_from(dst_hdr.add(1).expose_provenance()).unwrap_or(0);
                relocations.insert(old_f0, new_f0);
                record_closure_infix_relocations(
                    dst_hdr.add(1),
                    decoded,
                    old_f0,
                    new_f0,
                    relocations,
                );
                if let Some(fin) = self.custom_finalizers.remove(&old_f0) {
                    self.custom_finalizers.insert(new_f0, fin);
                }
                src_hdr.write(decoded.with_color_raw(GcColor::Three));
                src_hdr.add(1).write(new_f0);
                (*src_ptr).bitmap.set_atomic(slot_idx, SlabSlotState::Free);
                (*src_ptr).live_slots = (*src_ptr).live_slots.saturating_sub(1);
            }
        }
    }

    /// Rewrites all `root_slots`, finaliser registrations, inline `Weak`/`Ephemeron` lists, surviving
    /// `BiBOP` slab blocks, and `LargeBlockList` payloads in a single linear pass using `relocations`.
    ///
    /// # Arguments
    /// * `root_slots` - Deduplicated or raw `*mut u64` root slot pointers.
    /// * `relocations` - Map from evacuated `old_addr` to `new_addr`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on malformed block headers.
    ///
    /// # Safety
    /// All pointers in `root_slots` and surviving heap blocks must be valid at STW.
    unsafe fn rewrite_all_compacted_pointers(
        &mut self,
        root_slots: &[*mut u64],
        relocations: &BTreeMap<u64, u64>,
    ) -> OlangResult<()> {
        let mut unique_roots = root_slots.to_vec();
        unique_roots.sort_unstable();
        unique_roots.dedup();
        for slot_ptr in unique_roots {
            // SAFETY: `slot_ptr` is a deduplicated valid root slot.
            let cur = unsafe { slot_ptr.read() };
            if let Some(&new_addr) = relocations.get(&cur) {
                unsafe { slot_ptr.write(new_addr) };
            }
        }
        for reg in &mut self.first_finalisers {
            if let Some(&nw) = relocations.get(&reg.target.raw()) {
                reg.target = RuntimeValue::from_raw(nw);
            }
        }
        for reg in &mut self.last_finalisers {
            if let Some(&nw) = relocations.get(&reg.target.raw()) {
                reg.target = RuntimeValue::from_raw(nw);
            }
        }
        for fin in &mut self.runnable_finalisers {
            if let RunnableFinalizer::FirstPass { target, .. } = fin
                && let Some(&nw) = relocations.get(&target.raw())
            {
                *target = RuntimeValue::from_raw(nw);
            }
        }
        for w_addr in &mut self.weak_blocks {
            if let Some(&nw) = relocations.get(w_addr) {
                *w_addr = nw;
            }
        }
        for e_addr in &mut self.ephemeron_blocks {
            if let Some(&nw) = relocations.get(e_addr) {
                *e_addr = nw;
            }
        }
        for d_addr in &mut self.dirty_direct_shr_blocks {
            if let Some(&nw) = relocations.get(d_addr) {
                *d_addr = nw;
            }
        }
        let surviving_addrs = self.live_block_addresses();
        for blk_addr in surviving_addrs {
            // SAFETY: `blk_addr` is a live surviving block in `self`.
            unsafe { rewrite_single_block_fields(blk_addr, relocations)? };
        }
        Ok(())
    }

    /// Rebuilds `self.partial_slabs` cleanly from `self.slab_bases` after compaction.
    fn rebuild_partial_slab_lists(&mut self) {
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let bases: Vec<usize> = self.slab_bases.iter().copied().collect();
        for base in bases {
            let sptr = core::ptr::with_exposed_provenance::<SlabHeader>(base);
            // SAFETY: `base` is a live `SlabHeader` in `self.slab_bases`.
            let (cls, has_space, claimed) = unsafe {
                (
                    (*sptr).size_class(),
                    (*sptr).has_free_space(),
                    (*sptr).claimed_flag,
                )
            };
            if has_space && claimed == 0 {
                self.partial_list_mut(cls).push(base);
            }
        }
    }
}

/// Records interior `Infix_tag (249)` pointer relocations (`old_f0 + d * 8 -> new_f0 + d * 8`) whenever
/// a `Closure_tag (247)` block containing mutually recursive `Infix_tag` headers is evacuated by `Gc.compact`.
///
/// # Arguments
/// * `dst_f0` - Field-0 pointer of the evacuated `Closure_tag` copy.
/// * `hdr` - [`DecodedHeader`] of the evacuated block.
/// * `old_f0` - Original `Closure_tag` field-0 address.
/// * `new_f0` - New `Closure_tag` field-0 address.
/// * `relocations` - Destination `old -> new` relocation table.
///
/// # Safety
/// `dst_f0` must point to `hdr.wosize_words` valid payload words.
unsafe fn record_closure_infix_relocations(
    dst_f0: *const u64,
    hdr: DecodedHeader,
    old_f0: u64,
    new_f0: u64,
    relocations: &mut BTreeMap<u64, u64>,
) {
    if hdr.tag != BlockTag::Closure {
        return;
    }
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    // SAFETY: `dst_f0` points to `len` valid payload words of `hdr`.
    let infix_limit = unsafe { hdr.closure_infix_scan_limit(dst_f0) };
    let mut idx = 1_usize;
    while idx < len {
        // SAFETY: `idx < len` inside `dst_f0`.
        let word = unsafe { dst_f0.add(idx).read() };
        if DecodedHeader::is_embedded_infix_header_at(word, idx, len, infix_limit) {
            let sub_hdr = DecodedHeader::from_raw(word);
            let infix_field_ofs_bytes =
                u64::try_from(idx.saturating_add(1).saturating_mul(8)).unwrap_or(0);
            if sub_hdr.wosize_words.saturating_mul(8) == infix_field_ofs_bytes {
                relocations.insert(
                    old_f0.saturating_add(infix_field_ofs_bytes),
                    new_f0.saturating_add(infix_field_ofs_bytes),
                );
            }
            idx = idx.saturating_add(2);
            continue;
        }
        idx = idx.saturating_add(1);
    }
}

/// Rewrites relocated pointer fields inside a single surviving major-heap block (covering scannable
/// blocks, `Closure_tag`/`Infix_tag` payloads, and inline `Weak`/`Ephemeron` `Abstract_tag` slots).
///
/// # Arguments
/// * `blk_addr` - Field-0 raw address of a surviving major-heap block.
/// * `relocations` - Map from evacuated `old_addr` to `new_addr`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`](olang_error::OlangError::RuntimeFault) on malformed block pointer/header.
///
/// # Safety
/// `blk_addr` must address a live surviving block in `MajorHeap`.
unsafe fn rewrite_single_block_fields(
    blk_addr: u64,
    relocations: &BTreeMap<u64, u64>,
) -> OlangResult<()> {
    let blk = RuntimeValue::from_raw(blk_addr);
    // SAFETY: `blk` is a live surviving block.
    let hdr = unsafe { blk.read_header()? };
    let ptr = blk.as_block_ptr()?;
    let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
    if hdr.is_scannable() {
        // SAFETY: `ptr` points to `len` payload words of surviving block `blk`.
        let infix_limit = unsafe { hdr.closure_infix_scan_limit(ptr) };
        let mut idx = usize::from(hdr.tag == BlockTag::Closure);
        while idx < len {
            // SAFETY: `idx < len` inside `blk`.
            let fptr = unsafe { ptr.add(idx) };
            let word = unsafe { fptr.read() };
            if DecodedHeader::is_embedded_infix_header_at(word, idx, len, infix_limit) {
                idx = idx.saturating_add(2);
                continue;
            }
            if let Some(&nw) = relocations.get(&word) {
                unsafe { fptr.write(nw) };
            }
            idx = idx.saturating_add(1);
        }
    } else if hdr.tag == BlockTag::AbstractNoScan && len >= 2 {
        // SAFETY: `len >= 2` verified above.
        let magic = unsafe { ptr.read() };
        if magic == WEAK_INLINE_MAGIC_RAW || (magic == EPHEM_INLINE_MAGIC_RAW && len >= 3) {
            let sentinel = ephe_none_sentinel_raw();
            let mut idx = 2_usize;
            while idx < len {
                // SAFETY: `idx < len` inside inline `Weak` / `Ephemeron` block.
                let fptr = unsafe { ptr.add(idx) };
                let word = unsafe { fptr.read() };
                if word != sentinel
                    && let Some(&nw) = relocations.get(&word)
                {
                    unsafe { fptr.write(nw) };
                }
                idx = idx.saturating_add(1);
            }
        }
    }
    Ok(())
}

impl<M: OsMemoryPort> Drop for MajorHeap<M> {
    fn drop(&mut self) {
        let large_regions: Vec<ArenaRegion> = self
            .large_blocks
            .entries
            .values()
            .map(|e| e.region)
            .collect();
        self.large_blocks.entries.clear();
        for region in large_regions {
            // SAFETY: `MajorHeap` is dropping with exclusive `&mut self`.
            let _ = unsafe { self.memory.release_arena(region) };
        }
        for plist in &mut self.partial_slabs {
            plist.clear();
        }
        let slab_bases: Vec<usize> = self.slab_bases.iter().copied().collect();
        self.slab_bases.clear();
        for base in slab_bases {
            let sptr = core::ptr::with_exposed_provenance_mut::<SlabHeader>(base);
            // SAFETY: All `32 KiB` BiBOP slabs belong exclusively to `MajorHeap` which is dropping.
            let region = unsafe { (*sptr).backing_region };
            let _ = unsafe { self.memory.release_arena(region) };
        }
    }
}
