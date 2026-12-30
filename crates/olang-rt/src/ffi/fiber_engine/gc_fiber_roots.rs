// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Active/suspended continuation stackmap root scanning, compaction relocation, and `promote_yielding_fiber_roots`.

use crate::arch::HostFiberArchPort;
#[cfg(not(target_family = "wasm"))]
use crate::arch::{
    MachineContext, evict_paused_context_for_pinned_mc, extract_machine_context_fp,
    extract_machine_context_sp,
};
use crate::domain::CamlRootsBlock;
#[cfg(not(target_family = "wasm"))]
use crate::domain::{AbiPtr64, CamlDomainState};
#[cfg(not(target_family = "wasm"))]
use crate::ffi::or_raise_invalid_arg;
#[cfg(not(target_family = "wasm"))]
use crate::ports::StackContextId;
use crate::ports::{FiberArchPort, HostMemoryPort};
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};
use std::collections::BTreeSet;

use super::continuation_table::HwFiberSlot;
#[cfg(not(target_family = "wasm"))]
use super::continuation_table::{GlobalSuspendedContinuation, global_continuation_table};
use super::{
    CONSUMED_CONT_SENTINEL, ContinuationGcScan, DomainFiberEngine, FiberStackPool, HwFiberKind,
};

impl DomainFiberEngine {
    /// Returns `(low_sp, high_top)` native stack bounds for the currently executing fiber,
    /// plus `(saved_sp, stack_top)` for all attached parent-handler fibers.
    /// Appends GC scan intervals, handler closure slots, and saved `CAMLparam` chains for the active
    /// fiber and any enclosing parent handler fibers directly into stack-first buffers (`0` heap allocations
    /// when `0` continuations/parents are active).
    ///
    /// # Arguments
    /// * `current_sp` - Active stack pointer of the running fiber.
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `handler_slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `local_chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    pub(in crate::ffi) fn collect_active_and_parent_gc_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &mut self,
        current_sp: usize,
        ranges: &mut crate::ffi::StackFirstBuf<(usize, usize), R>,
        handler_slots: &mut crate::ffi::StackFirstBuf<*mut u64, S>,
        local_chains: &mut crate::ffi::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        let arch = &*self.arch;
        let active_id = self.active_fiber;
        let fibers = &mut self.fibers;
        #[cfg(target_family = "wasm")]
        let unconsumed_cont_fids: BTreeSet<u64> = self.continuations.values().copied().collect();
        #[cfg(target_family = "wasm")]
        for pass_active in [true, false] {
            for (fid_ref, boxed_slot) in fibers.entries_mut() {
                let fid = *fid_ref;
                if (fid == active_id) != pass_active {
                    continue;
                }
                if !pass_active && unconsumed_cont_fids.contains(&fid) {
                    continue;
                }
                let slot = &mut **boxed_slot;
                if slot.kind == HwFiberKind::CStack && fid != active_id && slot.parent.is_none() {
                    continue;
                }
                let sp = if pass_active {
                    arch.clear_paused_context(slot.arch_ctx);
                    current_sp
                } else {
                    local_chains.push(slot.saved_local_roots.as_mut_ptr());
                    arch.saved_sp(slot.arch_ctx).unwrap_or(0)
                };
                if sp < slot.stack_top {
                    ranges.push((sp.max(slot.stack_base), slot.stack_top));
                }
                for cseg in &slot.chained_segments {
                    let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                    ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
                }
                push_slot_handler_slots_into(slot, handler_slots);
            }
        }
        #[cfg(not(target_family = "wasm"))]
        for pass_active in [true, false] {
            for (fid_ref, boxed_slot) in fibers.entries_mut() {
                let fid = *fid_ref;
                if (fid == active_id) != pass_active {
                    continue;
                }
                let slot = &mut **boxed_slot;
                if slot.kind == HwFiberKind::CStack && fid != active_id && slot.parent.is_none() {
                    continue;
                }
                let sp = if pass_active {
                    arch.clear_paused_context(slot.arch_ctx);
                    current_sp
                } else {
                    local_chains.push(slot.saved_local_roots.as_mut_ptr());
                    arch.saved_sp(slot.arch_ctx).unwrap_or(0)
                };
                let clamped_low = sp.max(slot.stack_base).min(slot.stack_top);
                ranges.push((clamped_low, slot.stack_top));
                for cseg in &slot.chained_segments {
                    let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                    ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
                }
                push_slot_handler_slots_into(slot, handler_slots);
            }
        }
    }

    /// Returns `(stack_base, stack_top)` for the currently active fiber on this domain.
    ///
    /// # Returns
    /// `Some((stack_base, stack_top))` if the active fiber is registered.
    #[must_use]
    pub(in crate::ffi) fn active_fiber_stack_bounds(&self) -> Option<(usize, usize)> {
        self.fibers
            .get(self.active_fiber)
            .map(|s| (s.stack_base, s.stack_top))
    }

    /// Collects GC scan data for the active fiber and all parent handler fibers (`Vec`-backed wrapper).
    ///
    /// # Arguments
    /// * `current_sp` - Active stack pointer of the running fiber.
    ///
    /// # Returns
    /// Tuple `(stack_ranges, handler_root_slots, saved_local_root_chains)`.
    pub(in crate::ffi) fn active_and_parent_gc_scan_data(
        &mut self,
        current_sp: usize,
    ) -> (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>) {
        let mut ranges = crate::ffi::StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut slots = crate::ffi::StackFirstBuf::<*mut u64, 16>::new(core::ptr::null_mut());
        let mut chains =
            crate::ffi::StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        self.collect_active_and_parent_gc_scan_into(
            current_sp,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        (
            ranges.as_slice().to_vec(),
            slots.as_slice().to_vec(),
            chains.as_slice().to_vec(),
        )
    }

    /// Returns native stack ranges, handler closure slots, and saved `CAMLparam` chains for a
    /// suspended continuation `cont_id` (including its `chained_segments` and `reperform_chain`).
    ///
    /// # Arguments
    /// * `cont_id` - Monotonic continuation identifier stored inside `Cont_tag`.
    ///
    /// # Returns
    /// `Some((stack_ranges, handler_slots, saved_local_root_chains))` when `cont_id` is live.
    #[cfg(target_family = "wasm")]
    pub(in crate::ffi) fn continuation_gc_scan_data(
        &mut self,
        cont_id: i64,
    ) -> Option<ContinuationGcScan> {
        let fid = *self.continuations.get(&cont_id)?;
        let slot = self.fibers.get_mut(fid)?;
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        let mut chains = Vec::new();
        let sp_opt = slot
            .started
            .then(|| self.arch.saved_sp(slot.arch_ctx))
            .flatten();
        collect_detached_slot_gc_scan(
            &self.arch,
            slot,
            sp_opt,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        Some((ranges, slots, chains))
    }

    /// Looks up GC root scan metadata for unconsumed continuation `cont_id` on native targets.
    ///
    /// # Arguments
    /// * `cont_id` - Monotonic continuation identifier stored inside `Cont_tag`.
    ///
    /// # Returns
    /// `Some((stack_ranges, handler_slots, saved_local_root_chains))` when `cont_id` is live.
    #[cfg(not(target_family = "wasm"))]
    pub(in crate::ffi) fn continuation_gc_scan_data(
        &self,
        cont_id: i64,
    ) -> Option<ContinuationGcScan> {
        let mut guard = global_continuation_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.get_mut(&cont_id)?;
        let mut ranges = Vec::new();
        let mut slots = Vec::new();
        let mut chains = Vec::new();
        let sp_opt = if entry.slot.started {
            let sp = extract_machine_context_sp(&entry.machine_ctx);
            let low = sp.max(entry.slot.stack_base).min(entry.slot.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(
                low,
                *entry.machine_ctx,
                &raw mut *entry.machine_ctx,
            );
            Some(sp)
        } else {
            None
        };
        collect_detached_slot_gc_scan(
            &self.arch,
            &mut entry.slot,
            sp_opt,
            &mut ranges,
            &mut slots,
            &mut chains,
        );
        drop(guard);
        Some((ranges, slots, chains))
    }

    /// Appends GC scan data across all unconsumed continuations into stack-first buffers, returning
    /// immediately with `0` allocations when no continuations are suspended.
    ///
    /// # Arguments
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    #[cfg(target_family = "wasm")]
    pub(in crate::ffi) fn collect_all_continuations_minor_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &mut self,
        ranges: &mut crate::ffi::StackFirstBuf<(usize, usize), R>,
        slots: &mut crate::ffi::StackFirstBuf<*mut u64, S>,
        chains: &mut crate::ffi::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        let ids: Vec<i64> = self.continuations.keys().copied().collect();
        if ids.is_empty() {
            return;
        }
        let scans: Vec<ContinuationGcScan> = ids
            .iter()
            .filter_map(|&cid| self.continuation_gc_scan_data(cid))
            .collect();
        for (r_vec, s_vec, l_vec) in scans {
            ranges.extend_slice(&r_vec);
            slots.extend_slice(&s_vec);
            chains.extend_slice(&l_vec);
        }
    }

    /// Appends GC scan data across all unconsumed continuations into stack-first buffers on native targets.
    ///
    /// # Arguments
    /// * `ranges` - Stack-first destination receiving `(low_sp, stack_top)` intervals.
    /// * `slots` - Stack-first destination receiving handler/thunk `*mut u64` slots.
    /// * `chains` - Stack-first destination receiving saved `*mut CamlRootsBlock` heads.
    #[cfg(not(target_family = "wasm"))]
    pub(in crate::ffi) fn collect_all_continuations_minor_scan_into<
        const R: usize,
        const S: usize,
        const C: usize,
    >(
        &self,
        ranges: &mut crate::ffi::StackFirstBuf<(usize, usize), R>,
        slots: &mut crate::ffi::StackFirstBuf<*mut u64, S>,
        chains: &mut crate::ffi::StackFirstBuf<*mut CamlRootsBlock, C>,
    ) {
        let ids: Vec<i64> = global_continuation_table()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .copied()
            .collect();
        if ids.is_empty() {
            return;
        }
        let scans: Vec<ContinuationGcScan> = ids
            .iter()
            .filter_map(|&cid| self.continuation_gc_scan_data(cid))
            .collect();
        for (r_vec, s_vec, l_vec) in scans {
            ranges.extend_slice(&r_vec);
            slots.extend_slice(&s_vec);
            chains.extend_slice(&l_vec);
        }
    }

    /// Computes `(active_fiber_words, all_attached_fiber_words)` across this domain's active and parent fibers.
    ///
    /// # Arguments
    /// * `current_sp` - Observed stack pointer of this domain's currently executing fiber.
    ///
    /// # Returns
    /// Pair `(active_stack_words, domain_live_fiber_words)`.
    #[must_use]
    pub(in crate::ffi) fn domain_active_stack_words(&self, current_sp: usize) -> (usize, usize) {
        let mut active_words = 0_usize;
        let mut total_words = 0_usize;
        for (fid_ref, boxed_slot) in self.fibers.entries() {
            let fid = *fid_ref;
            let slot = &**boxed_slot;
            if slot.kind == HwFiberKind::CStack && fid != self.active_fiber && slot.parent.is_none()
            {
                continue;
            }
            let sp = if fid == self.active_fiber {
                current_sp
            } else {
                self.arch.saved_sp(slot.arch_ctx).unwrap_or(slot.stack_top)
            };
            let mut used_words = slot.stack_top.saturating_sub(sp.max(slot.stack_base)) / 8;
            for cseg in &slot.chained_segments {
                let csp = self.arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
                used_words = used_words
                    .saturating_add(cseg.stack_top.saturating_sub(csp.max(cseg.stack_base)) / 8);
            }
            if fid == self.active_fiber {
                active_words = used_words;
            }
            total_words = total_words.saturating_add(used_words);
        }
        (active_words, total_words)
    }

    /// Computes total used stack words across all unconsumed suspended continuations
    /// (including grown `chained_segments` and nested `%reperform` parent chains).
    ///
    /// # Returns
    /// Cumulative used words across unconsumed continuation fiber segments.
    #[must_use]
    pub(in crate::ffi) fn suspended_continuation_stack_words(&self) -> usize {
        #[cfg(target_family = "wasm")]
        {
            let mut sum = 0_usize;
            for &fid in self.continuations.values() {
                if let Some(slot) = self.fibers.get(fid) {
                    let sp_opt = slot
                        .started
                        .then(|| self.arch.saved_sp(slot.arch_ctx))
                        .flatten();
                    sum = sum.saturating_add(detached_slot_used_words(&self.arch, slot, sp_opt));
                }
            }
            sum
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let guard = global_continuation_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut sum = 0_usize;
            for entry in guard.values() {
                let sp_opt = entry
                    .slot
                    .started
                    .then(|| extract_machine_context_sp(&entry.machine_ctx));
                sum = sum.saturating_add(detached_slot_used_words(&self.arch, &entry.slot, sp_opt));
            }
            drop(guard);
            sum
        }
    }

    /// Collects GC scan data across ALL unconsumed continuations for minor GC promotion (`Vec`-backed wrapper).
    ///
    /// # Returns
    /// Tuple of `(stack_ranges, handler_root_slots, saved_local_root_chains)`.
    #[cfg(not(target_family = "wasm"))]
    pub(in crate::ffi) fn all_continuations_minor_scan_data(
        &self,
    ) -> (Vec<(usize, usize)>, Vec<*mut u64>, Vec<*mut CamlRootsBlock>) {
        let mut ranges = crate::ffi::StackFirstBuf::<(usize, usize), 4>::new((0, 0));
        let mut slots = crate::ffi::StackFirstBuf::<*mut u64, 16>::new(core::ptr::null_mut());
        let mut chains =
            crate::ffi::StackFirstBuf::<*mut CamlRootsBlock, 4>::new(core::ptr::null_mut());
        self.collect_all_continuations_minor_scan_into(&mut ranges, &mut slots, &mut chains);
        (
            ranges.as_slice().to_vec(),
            slots.as_slice().to_vec(),
            chains.as_slice().to_vec(),
        )
    }

    /// Destroys every unconsumed continuation NOT in `live_cont_ids` after major GC marking,
    /// sweeping both grown `chained_segments` and entire `%reperform` `FiberParentChain` trees.
    ///
    /// # Arguments
    /// * `live_cont_ids` - Set of continuation IDs marked reachable during major GC.
    pub(in crate::ffi) fn sweep_unreachable_continuations(
        &mut self,
        live_cont_ids: &BTreeSet<i64>,
    ) {
        #[cfg(target_family = "wasm")]
        {
            let dead_conts: Vec<i64> = self
                .continuations
                .keys()
                .copied()
                .filter(|cid| !live_cont_ids.contains(cid))
                .collect();
            let dead_slots: Vec<HwFiberSlot> = dead_conts
                .iter()
                .filter_map(|cid| self.continuations.remove(cid))
                .filter_map(|fid| self.fibers.remove(fid))
                .collect();
            for slot in &dead_slots {
                recycle_fiber_slot(&self.arch, &mut self.stack_pool, slot);
            }
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let dead_entries: Vec<GlobalSuspendedContinuation> = {
                let mut guard = global_continuation_table()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let dead_cids: Vec<i64> = guard
                    .keys()
                    .copied()
                    .filter(|cid| !live_cont_ids.contains(cid))
                    .collect();
                let mut removed = Vec::with_capacity(dead_cids.len());
                for cid in dead_cids {
                    let _ = guard.remove(&cid).map(|ent| removed.push(ent));
                }
                drop(guard);
                removed
            };
            for entry in &dead_entries {
                recycle_detached_entry_native(
                    &mut self.stack_pool,
                    &entry.machine_ctx,
                    &entry.slot,
                );
            }
        }
    }
}

/// Appends the 3 handler closure pointers and `init_thunk` pointer of `slot` into `handler_slots`.
///
/// # Arguments
/// * `slot` - Mutable [`HwFiberSlot`] owning heap-pinned `handlers` and `init_thunk`.
/// * `handler_slots` - Stack-first destination receiving `*mut u64` root slots.
fn push_slot_handler_slots_into<const S: usize>(
    slot: &mut HwFiberSlot,
    handler_slots: &mut crate::ffi::StackFirstBuf<*mut u64, S>,
) {
    let h_ptr = slot.handlers.as_mut_ptr();
    // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]` array.
    unsafe {
        handler_slots.push(h_ptr);
        handler_slots.push(h_ptr.add(1));
        handler_slots.push(h_ptr.add(2));
    }
    handler_slots.push(&raw mut *slot.init_thunk);
}

/// Recursively collects GC stack ranges, handler slots, and non-null `CAMLparam` root chains
/// across `slot`, its grown `chained_segments`, and its `%reperform` `reperform_chain`.
///
/// # Arguments
/// * `arch` - [`HostFiberArchPort`] for Wasm/active context queries.
/// * `slot` - Detached [`HwFiberSlot`] being scanned.
/// * `sp_opt` - Saved stack pointer of `slot`'s innermost segment (`None` if unstarted).
/// * `ranges` - Destination `(low_sp, stack_top)` vector.
/// * `slots` - Destination `*mut u64` root slot vector.
/// * `chains` - Destination non-null `*mut CamlRootsBlock` vector.
fn collect_detached_slot_gc_scan(
    arch: &HostFiberArchPort,
    slot: &mut HwFiberSlot,
    sp_opt: Option<usize>,
    ranges: &mut Vec<(usize, usize)>,
    slots: &mut Vec<*mut u64>,
    chains: &mut Vec<*mut CamlRootsBlock>,
) {
    #[cfg(not(target_family = "wasm"))]
    let _ = core::ptr::from_ref(arch);
    if let Some(sp) = sp_opt {
        ranges.push((sp.max(slot.stack_base).min(slot.stack_top), slot.stack_top));
    }
    for cseg in &mut slot.chained_segments {
        #[cfg(target_family = "wasm")]
        let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
        #[cfg(not(target_family = "wasm"))]
        let csp = {
            let mc_ptr = cseg
                .exported_mc
                .as_deref_mut()
                .map_or(core::ptr::null_mut(), core::ptr::from_mut);
            let cmc = cseg
                .exported_mc
                .as_deref()
                .copied()
                .unwrap_or(MachineContext::zeroed());
            let s = extract_machine_context_sp(&cmc).max(cseg.stack_base);
            let low = s.min(cseg.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(low, cmc, mc_ptr);
            s
        };
        ranges.push((csp.max(cseg.stack_base).min(cseg.stack_top), cseg.stack_top));
    }
    let h_ptr = slot.handlers.as_mut_ptr();
    // SAFETY: `slot.handlers` is a heap-pinned `[u64; 3]`.
    unsafe {
        slots.push(h_ptr);
        slots.push(h_ptr.add(1));
        slots.push(h_ptr.add(2));
    }
    slots.push(&raw mut *slot.init_thunk);
    let saved_roots = slot.saved_local_roots.as_mut_ptr();
    if !saved_roots.is_null() {
        chains.push(saved_roots);
    }
    for inner in &mut slot.reperform_chain {
        #[cfg(target_family = "wasm")]
        let inner_sp = inner
            .slot
            .started
            .then(|| arch.saved_sp(inner.slot.arch_ctx))
            .flatten();
        #[cfg(not(target_family = "wasm"))]
        let inner_sp = inner.slot.started.then(|| {
            let sp = extract_machine_context_sp(&inner.machine_ctx);
            let low = sp.max(inner.slot.stack_base).min(inner.slot.stack_top);
            crate::arch::record_paused_context_with_ptr_for_sp(
                low,
                *inner.machine_ctx,
                &raw mut *inner.machine_ctx,
            );
            sp
        });
        collect_detached_slot_gc_scan(arch, &mut inner.slot, inner_sp, ranges, slots, chains);
    }
}

/// Recursively sums used stack words across `slot`, its `chained_segments`, and its `reperform_chain`.
///
/// # Arguments
/// * `arch` - [`HostFiberArchPort`] for saved stack-pointer queries.
/// * `slot` - Detached [`HwFiberSlot`].
/// * `sp_opt` - Optional saved stack pointer of `slot`.
///
/// # Returns
/// Total used 64-bit stack words.
#[must_use]
fn detached_slot_used_words(
    arch: &HostFiberArchPort,
    slot: &HwFiberSlot,
    sp_opt: Option<usize>,
) -> usize {
    #[cfg(not(target_family = "wasm"))]
    let _ = core::ptr::from_ref(arch);
    let mut sum = sp_opt.map_or(0, |sp| {
        slot.stack_top.saturating_sub(sp.max(slot.stack_base)) / 8
    });
    for cseg in &slot.chained_segments {
        #[cfg(target_family = "wasm")]
        let csp = arch.saved_sp(cseg.arch_ctx).unwrap_or(cseg.stack_base);
        #[cfg(not(target_family = "wasm"))]
        let csp = cseg
            .exported_mc
            .as_deref()
            .map_or(cseg.stack_base, extract_machine_context_sp);
        sum = sum.saturating_add(cseg.stack_top.saturating_sub(csp.max(cseg.stack_base)) / 8);
    }
    for inner in &slot.reperform_chain {
        #[cfg(target_family = "wasm")]
        let inner_sp = inner
            .slot
            .started
            .then(|| arch.saved_sp(inner.slot.arch_ctx))
            .flatten();
        #[cfg(not(target_family = "wasm"))]
        let inner_sp = inner
            .slot
            .started
            .then(|| extract_machine_context_sp(&inner.machine_ctx));
        sum = sum.saturating_add(detached_slot_used_words(arch, &inner.slot, inner_sp));
    }
    sum
}

/// Recursively unregisters paused contexts and recycles all stack segments for a detached native continuation
/// (including grown `chained_segments` and nested `%reperform` `FiberParentChain` links).
///
/// # Arguments
/// * `pool` - Domain-local [`FiberStackPool`] receiving recycled/unmapped stack arenas.
/// * `mc` - Exported [`MachineContext`] of `slot`.
/// * `slot` - Detached [`HwFiberSlot`] being reclaimed.
#[cfg(not(target_family = "wasm"))]
pub(super) fn recycle_detached_entry_native(
    pool: &mut FiberStackPool<HostMemoryPort>,
    mc: &MachineContext,
    slot: &HwFiberSlot,
) {
    evict_paused_context_for_pinned_mc(mc);
    // SAFETY: `slot` is detached and unreachable; exclusive ownership of its segments is guaranteed.
    let _ = slot.pooled_stack.map(|stk| unsafe { pool.recycle(stk) });
    for cseg in &slot.chained_segments {
        let _ = cseg
            .exported_mc
            .as_deref()
            .map(evict_paused_context_for_pinned_mc);
        // SAFETY: `cseg.stack` belongs exclusively to unreachable `slot`.
        let _ = unsafe { pool.recycle(cseg.stack) };
    }
    for inner in &slot.reperform_chain {
        recycle_detached_entry_native(pool, &inner.machine_ctx, &inner.slot);
    }
}

/// Destroys `slot.arch_ctx` and recycles `slot.pooled_stack`, `chained_segments`, and `reperform_chain` into `pool`.
///
/// # Arguments
/// * `arch` - Owning [`HostFiberArchPort`] context table.
/// * `pool` - Domain-local [`FiberStackPool`] receiving reusable stack segments.
/// * `slot` - Removed [`HwFiberSlot`] to recycle.
pub(super) fn recycle_fiber_slot(
    arch: &HostFiberArchPort,
    pool: &mut FiberStackPool<HostMemoryPort>,
    slot: &HwFiberSlot,
) {
    let _ = arch.destroy_context(slot.arch_ctx);
    if let Some(stk) = slot.pooled_stack {
        // SAFETY: `slot.arch_ctx` was just destroyed and `slot` was removed from `fibers`.
        let _ = unsafe { pool.recycle(stk) };
    }
    #[cfg(target_family = "wasm")]
    for inner in &slot.reperform_chain {
        recycle_fiber_slot(arch, pool, &inner.slot);
    }
}

impl Drop for DomainFiberEngine {
    fn drop(&mut self) {
        while let Some((_, slot)) = self.fibers.pop_first() {
            let target_pool = if slot.kind == HwFiberKind::CStack {
                &mut self.c_stack_pool
            } else {
                &mut self.stack_pool
            };
            recycle_fiber_slot(&self.arch, target_pool, &slot);
        }
    }
}

/// Exports any domain-bound `chained_segments` contexts on `slot` into `exported_mc` snapshots before
/// publishing `slot` for cross-domain continuation migration.
///
/// # Arguments
/// * `arch` - Suspending domain's [`HostFiberArchPort`].
/// * `slot` - Suspending [`HwFiberSlot`].
#[cfg(not(target_family = "wasm"))]
pub(super) fn export_slot_chained_contexts(arch: &HostFiberArchPort, slot: &mut HwFiberSlot) {
    for cseg in &mut slot.chained_segments {
        let exported = cseg
            .exported_mc
            .is_none()
            .then(|| arch.export_and_remove_context(cseg.arch_ctx).ok())
            .flatten();
        let _ = exported.map(|mc| {
            cseg.exported_mc = Some(Box::new(mc));
            cseg.arch_ctx = StackContextId(0);
        });
    }
}

/// Imports any exported `chained_segments` [`MachineContext`] snapshots on `slot` into `arch`
/// when `slot` is claimed by a target domain.
///
/// # Arguments
/// * `arch` - Claiming domain's [`HostFiberArchPort`].
/// * `slot` - Claimed [`HwFiberSlot`].
#[cfg(not(target_family = "wasm"))]
pub(super) fn import_slot_chained_contexts(arch: &HostFiberArchPort, slot: &mut HwFiberSlot) {
    for cseg in &mut slot.chained_segments {
        let _ = cseg.exported_mc.take().map(|boxed_mc| {
            evict_paused_context_for_pinned_mc(&boxed_mc);
            cseg.arch_ctx = arch.import_context(*boxed_mc);
        });
    }
}

/// Promotes `eff_raw`, `handlers`, and the yielding child fiber's private minor roots to `MajorHeap`
/// before publishing a suspended continuation to `global_continuation_table()` in multi-domain mode.
///
/// # Arguments
/// * `ds` - Executing domain's `*mut CamlDomainState`.
/// * `eff_raw` - Performed effect packet word.
/// * `handlers` - `[retc, exnc, effc]` handler closure words.
///
/// # Returns
/// Post-promotion `(eff_raw, handlers)` pair.
///
/// # Safety
/// `ds` must be valid on the calling thread.
#[cfg(not(target_family = "wasm"))]
pub(super) unsafe fn promote_yielding_fiber_roots(
    ds: *mut CamlDomainState,
    eff_raw: u64,
    handlers: [u64; 3],
) -> (u64, [u64; 3]) {
    let [h0, h1, h2] = handlers;
    let mut rooted_words = [eff_raw, h0, h1, h2];
    let mut frame = CamlRootsBlock {
        next: unsafe { (*ds).local_roots },
        ntables: 1,
        nitems: 4,
        tables: [
            AbiPtr64::from_mut_ptr(rooted_words.as_mut_ptr()),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
            AbiPtr64::null(),
        ],
    };
    // SAFETY: `ds` belongs to the calling thread; `frame` is popped immediately after promotion.
    let res = unsafe {
        (*ds).local_roots = AbiPtr64::from_mut_ptr(&raw mut frame);
        let r = crate::ffi::promote_current_domain_minor();
        (*ds).local_roots = frame.next;
        r
    };
    or_raise_invalid_arg(res);
    let [prom_eff, nh0, nh1, nh2] = rooted_words;
    (prom_eff, [nh0, nh1, nh2])
}

/// Captures up to `max_raw` frame-pointer return PCs from an unconsumed `Cont_tag` fiber stack
/// without consuming the continuation (`caml_get_continuation_callstack`).
///
/// # Arguments
/// * `cont_raw` - Raw `Cont_tag` block word.
/// * `max_raw` - Tagged maximum frame count word.
///
/// # Returns
/// Allocated OCaml `raw_backtrace` (`int array`) word.
pub(super) fn inspect_continuation_callstack(cont_raw: u64, max_raw: u64) -> i64 {
    let max_n = RuntimeValue::from_raw(max_raw)
        .to_int63()
        .map_or(16, OcamlInt63::raw);
    let max_frames = usize::try_from(max_n.max(0)).unwrap_or(0).min(4096);
    let cont_rv = RuntimeValue::from_raw(cont_raw);
    if max_frames == 0 || cont_rv.is_immediate() {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    // SAFETY: `cont_rv` is a non-immediate `Cont_tag` block.
    let cid = unsafe { cont_rv.read_field(0) }
        .ok()
        .and_then(|v| v.to_int63().ok())
        .map_or(CONSUMED_CONT_SENTINEL, OcamlInt63::raw);
    if cid <= 0 {
        return RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed();
    }
    #[cfg(target_family = "wasm")]
    {
        let _ = (cid, max_frames);
        RuntimeValue::atom(BlockTag::Structured(0))
            .raw()
            .cast_signed()
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let bounds_opt = {
            let guard = global_continuation_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.get(&cid).filter(|e| e.slot.started).map(|e| {
                let mut segs = Vec::with_capacity(e.slot.chained_segments.len().saturating_add(1));
                let sp = extract_machine_context_sp(&e.machine_ctx);
                let low = sp.max(e.slot.stack_base).min(e.slot.stack_top);
                crate::arch::record_paused_context_for_sp(low, *e.machine_ctx);
                segs.push((low, e.slot.stack_top));
                for cseg in e.slot.chained_segments.iter().rev() {
                    let cmc = cseg
                        .exported_mc
                        .as_deref()
                        .copied()
                        .unwrap_or(MachineContext::zeroed());
                    let csp = extract_machine_context_sp(&cmc).max(cseg.stack_base);
                    let clow = csp.min(cseg.stack_top);
                    crate::arch::record_paused_context_for_sp(clow, cmc);
                    segs.push((clow, cseg.stack_top));
                }
                (extract_machine_context_fp(&e.machine_ctx), segs)
            })
        };
        let pcs = bounds_opt.map_or_else(Vec::new, |(fp, ranges)| {
            crate::ffi::backtrace::walk_callstack_pcs_within_ranges(fp, &ranges, max_frames)
        });
        crate::ffi::backtrace::alloc_raw_backtrace_array(&pcs)
            .raw()
            .cast_signed()
    }
}
