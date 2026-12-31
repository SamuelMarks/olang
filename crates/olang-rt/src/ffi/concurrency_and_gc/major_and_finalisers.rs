// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `AllDomainsMajorRootSnapshot`, concurrent/STW major GC slices, finalisers, and `Gc.*` control/stat primitives.

use crate::domain::DomainId;
use crate::ffi::runtime_ops::olang_rt_apply1;
use crate::ffi::{
    GlobalFfiInner, ThreadDomainContext, catch_caml_exception, collect_scan_roots_hook_slots,
    ensure_thread_domain_ptr, global_runtime, or_raise_invalid_arg,
    poll_current_domain_stw_if_attached, raise_named_with_rust_str, with_all_thread_domains,
    with_gc_roots_frametables_and_inner_no_poll, with_global_inner, with_global_inner_no_poll,
    with_global_roots_write, with_live_stw_thread_domains, with_thread_domain,
    write_block_words_unchecked,
};
#[cfg(not(target_family = "wasm"))]
use crate::frametable::StackMapArch;
use crate::gc_major::{
    DomainMarkStack, DomainSweepCursor, FinalizerCallbackId, GcHeapStatSnapshot, MajorGcPhase,
    MajorHeap, MajorSliceMode, RunnableFinalizer,
};
use crate::gc_minor::{FrametableRegistry, GlobalRootSet};
use crate::ports::HostMemoryPort;
use crate::value::RuntimeValue;
use olang_error::OlangResult;
use olang_types::ocaml_abi::{BlockTag, Wosize};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::obj_weak_ephem::{alloc_young_rooted, collect_peer_young_to_major_slots};
use super::parallel_minor::{
    collect_caml_roots_chain_slots, expand_reachable_continuations_all_domains,
};
#[cfg(not(target_family = "wasm"))]
use super::parallel_minor::{maybe_narrow_active_range, scan_native_stack_ranges};
use super::{
    CACHED_QUICK_STAT, FINALISER_RUNNING_GUARD, NEXT_FINALISER_TOKEN, ensure_promoted_to_major,
    param_int, param_rv, run_minor_gc_coordinated,
};

/// Policy controlling whether domain-local claimed `BiBOP` slabs are retained for concurrent mutator
/// allocation or released back to [`MajorHeap`] during an STW barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainSlabReleasePolicy {
    /// Keep claimed slabs attached (`claimed_flag == 1`) so mutators allocate `BornBlack` lock-free.
    KeepClaimedForConcurrentMutators,
    /// Release all claimed slabs (`claimed_flag = 0`) for full STW sweep or evacuating compaction.
    ReleaseAllForCompactionOrFullStw,
}

/// Snapshot of roots, reachable continuations, and conservatively pinned slabs collected at STW.
struct AllDomainsMajorRootSnapshot {
    /// All live relocateable/traceable `*mut u64` root slots across domains, fibers, and globals.
    root_slots: Vec<*mut u64>,
    /// Continuation IDs transitively reachable from `root_slots`.
    live_continuations: BTreeSet<i64>,
    /// `32 KiB` slab bases conservatively pinned by raw C/Rust stack words when `.llvm_stackmaps` is inactive.
    pinned_slabs: BTreeSet<usize>,
}

/// Collects root slots across all live attached domains under an active STW barrier.
///
/// # Arguments
/// * `domains` - Mutable slice of all attached [`ThreadDomainContext`] boxes.
/// * `leader_dom` - [`DomainId`] of the domain driving the STW barrier.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
/// * `slab_policy` - [`DomainSlabReleasePolicy`] governing claimed `DomainMajorSlabCache` slabs.
/// * `global_roots` - Shared [`GlobalRootSet`].
/// * `frametables` - Shared [`FrametableRegistry`].
/// * `inner` - Locked [`GlobalFfiInner`].
///
/// # Returns
/// [`AllDomainsMajorRootSnapshot`] capturing all root slots, live continuations, and conservative pins.
fn collect_all_domains_major_roots(
    domains: &mut [&mut ThreadDomainContext],
    leader_dom: DomainId,
    caller_sp: usize,
    slab_policy: DomainSlabReleasePolicy,
    global_roots: &GlobalRootSet,
    frametables: &FrametableRegistry,
    inner: &mut GlobalFfiInner,
) -> AllDomainsMajorRootSnapshot {
    let mut root_slots = Vec::new();
    let mut pinned_slabs = BTreeSet::new();
    global_roots.collect_slots(&mut root_slots);
    for dom_ctx in domains.iter_mut() {
        match slab_policy {
            DomainSlabReleasePolicy::KeepClaimedForConcurrentMutators => {
                inner
                    .major_heap
                    .flush_domain_cache_stats(&mut dom_ctx.state.major_slab_cache);
            }
            DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw => {
                inner
                    .major_heap
                    .release_domain_slabs(&mut dom_ctx.state.major_slab_cache);
            }
        }
        let dom_id = dom_ctx.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom_ctx.last_safepoint_sp.load(Ordering::Acquire))
        };
        let (mut ranges, slots, mut chains) = dom_ctx.hw_fibers.active_and_parent_gc_scan_data(sp);
        root_slots.extend(slots);
        crate::ffi::systhreads::collect_suspended_systhread_vec_into(
            dom_ctx,
            &mut ranges,
            &mut root_slots,
            &mut chains,
        );
        root_slots.push(&raw mut *dom_ctx.dls_state);
        root_slots.push(&raw mut *dom_ctx.caught_exn_slot);
        root_slots.push(&raw mut dom_ctx.state.dls_root);
        collect_scan_roots_hook_slots(0, &raw mut *dom_ctx.state, &mut root_slots);
        chains.push(dom_ctx.state.local_roots.as_mut_ptr());
        for chain in chains {
            // SAFETY: Valid `CAMLparam` / `%gc_frame` root chains on stopped domain stacks.
            unsafe { collect_caml_roots_chain_slots(chain, &mut root_slots) };
        }
        #[cfg(target_family = "wasm")]
        let _ = (&mut ranges, &mut pinned_slabs);
        #[cfg(not(target_family = "wasm"))]
        if frametables.has_llvm_stackmaps() {
            let mut unused_derived = Vec::new();
            // SAFETY: `ranges` belong to stopped/leader domain stacks during STW.
            unsafe {
                if dom_id == leader_dom {
                    maybe_narrow_active_range(frametables, &mut ranges);
                }
                frametables.walk_native_stack_ranges(
                    &ranges,
                    StackMapArch::current_host(),
                    &mut root_slots,
                    &mut unused_derived,
                );
            }
        } else if !frametables.is_exact_shadow_stack_mode() {
            let stack_slots =
                scan_native_stack_ranges(&ranges, |w| inner.major_heap.has_block_raw(w));
            for &s_ptr in &stack_slots {
                // SAFETY: `s_ptr` was just read inside `scan_native_stack_ranges`.
                let word = unsafe { s_ptr.read() };
                if let Some(sb) = inner.major_heap.enclosing_slab_base(word) {
                    pinned_slabs.insert(sb);
                }
            }
            root_slots.extend(stack_slots);
        }
        collect_peer_young_to_major_slots(&dom_ctx.state, &inner.major_heap, &mut root_slots);
    }
    let live_continuations = expand_reachable_continuations_all_domains(
        domains,
        &inner.major_heap,
        frametables,
        &mut root_slots,
    );
    AllDomainsMajorRootSnapshot {
        root_slots,
        live_continuations,
        pinned_slabs,
    }
}

/// Drains and executes queued `RunnableFinalizer`s under [`FINALISER_RUNNING_GUARD`], unregistering
/// and freeing each completed finaliser's `Box<u64>` root slot and isolating per-callback exceptions.
pub(in crate::ffi) fn drain_and_run_finalisers() {
    if FINALISER_RUNNING_GUARD
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let ds = ensure_thread_domain_ptr();
    loop {
        let next_opt = with_global_inner(|inner| {
            let fin = inner.major_heap.pop_runnable_finalizer()?;
            let tok = match fin {
                RunnableFinalizer::FirstPass { callback, .. }
                | RunnableFinalizer::LastPass { callback } => callback.0,
            };
            let slot_box = inner.finaliser_roots.remove(&tok);
            Some((fin, slot_box))
        });
        let Some((fin, slot_opt)) = next_opt else {
            break;
        };
        let _ = slot_opt.map(|mut boxed| {
            let cb_raw = *boxed;
            let ptr = &raw mut *boxed;
            with_global_roots_write(|roots| {
                roots.remove_global(ptr);
            });
            drop(boxed);
            let arg_raw = match fin {
                RunnableFinalizer::FirstPass { target, .. } => target.raw(),
                RunnableFinalizer::LastPass { .. } => RuntimeValue::UNIT.raw(),
            };
            catch_caml_exception(|| {
                // SAFETY: `cb_raw` and `arg_raw` are valid live `MajorHeap` values; exceptions are isolated per finaliser.
                let r = unsafe { olang_rt_apply1(ds, cb_raw.cast_signed(), arg_raw.cast_signed()) };
                RuntimeValue::from_raw(r.cast_unsigned())
            })
        });
    }
    FINALISER_RUNNING_GUARD.store(false, Ordering::Release);
}

/// Refreshes [`CACHED_QUICK_STAT`] from an already-locked [`MajorHeap`] and domain stack snapshot.
///
/// # Arguments
/// * `domains` - Slice of attached [`ThreadDomainContext`]s.
/// * `leader_dom` - Calling [`DomainId`].
/// * `caller_sp` - Calling domain stack pointer.
/// * `major_heap` - Mutable [`MajorHeap`] whose slab statistics are snapshotted.
fn refresh_quick_stat_locked<D: AsRef<ThreadDomainContext>>(
    domains: &[D],
    leader_dom: DomainId,
    caller_sp: usize,
    major_heap: &mut MajorHeap<HostMemoryPort>,
) {
    let mut caller_stack_words = 0_usize;
    let mut all_stacks_words = 0_usize;
    for (idx, dom_entry) in domains.iter().enumerate() {
        let dom = dom_entry.as_ref();
        let dom_id = dom.state.domain_id_typed();
        let sp = if dom_id == leader_dom {
            caller_sp
        } else {
            global_runtime()
                .stw
                .paused_safepoint_sp(dom_id)
                .unwrap_or_else(|| dom.last_safepoint_sp.load(Ordering::Acquire))
        };
        let (active_w, dom_w) = dom.hw_fibers.domain_active_stack_words(sp);
        if dom.state.domain_id_typed() == leader_dom {
            caller_stack_words = active_w;
        }
        all_stacks_words = all_stacks_words.saturating_add(dom_w);
        #[cfg(target_family = "wasm")]
        {
            let _ = idx;
            all_stacks_words =
                all_stacks_words.saturating_add(dom.hw_fibers.suspended_continuation_stack_words());
        }
        #[cfg(not(target_family = "wasm"))]
        if idx == 0 {
            all_stacks_words =
                all_stacks_words.saturating_add(dom.hw_fibers.suspended_continuation_stack_words());
        }
    }
    let snap = major_heap.compute_heap_stat_snapshot();
    CACHED_QUICK_STAT.store_snapshot(snap, caller_stack_words, all_stacks_words);
}

/// Executes Stage 1 (Brief Mark-Init STW) when `MajorHeap` is `Idle`: snapshots all domain roots,
/// flips the mark epoch + SATB barrier flag, and partitions initial gray roots across `DomainMarkStack`s.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] initiating the major cycle.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
fn run_major_mark_init_stw(leader_dom: DomainId, caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |live| {
        with_live_stw_thread_domains(live, |domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                inner.invalidate_inline_method_caches();
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::KeepClaimedForConcurrentMutators,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: `snap.root_slots` contains validated `*mut u64` slots at Mark-Init STW.
                let _cycle = or_raise_invalid_arg(unsafe {
                    inner.major_heap.start_marking_cycle(&snap.root_slots)
                });
                let stacks: Vec<&DomainMarkStack> =
                    domains.iter().map(|d| d.mark_stack.as_ref()).collect();
                inner
                    .major_heap
                    .distribute_initial_gray_across_domains(&stacks);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
}

/// Executes Stage 2 (Concurrent Mutator-Paced Marking Slice) **without stopping peer domains**,
/// blackening up to `budget` gray blocks using local LIFO pop and peer FIFO work stealing.
///
/// # Arguments
/// * `budget` - Maximum gray blocks to blacken in this slice.
///
/// # Returns
/// Pair `(marked_blocks, all_mark_stacks_empty)`.
fn run_concurrent_marking_slice_no_stw(budget: usize) -> (usize, bool) {
    let local_stack = with_thread_domain(|tctx| Arc::clone(&tctx.mark_stack));
    let peer_stacks: Vec<Arc<DomainMarkStack>> = with_all_thread_domains(|domains| {
        domains.iter().map(|d| Arc::clone(&d.mark_stack)).collect()
    });
    with_global_inner(|inner| {
        if inner.major_heap.phase() != MajorGcPhase::Marking {
            return (0, false);
        }
        let peer_refs: Vec<&DomainMarkStack> = peer_stacks.iter().map(Arc::as_ref).collect();
        // SAFETY: `local_stack` and `peer_refs` hold live major block values shaded via atomic bitmap CAS.
        let marked = or_raise_invalid_arg(unsafe {
            inner
                .major_heap
                .advance_concurrent_domain_marking(&local_stack, &peer_refs, budget)
        });
        let all_empty =
            inner.major_heap.central_gray_is_empty() && peer_refs.iter().all(|s| s.is_empty());
        (marked, all_empty)
    })
}

/// Drains all per-domain [`DomainMarkStack`] entries into central `inner.major_heap` at STW while `Marking` is active.
///
/// # Arguments
/// * `domains` - Slice of all paused [`ThreadDomainContext`]s.
/// * `inner` - Locked [`GlobalFfiInner`].
fn drain_all_domain_mark_stacks_at_stw(
    domains: &[&mut ThreadDomainContext],
    inner: &mut GlobalFfiInner,
) {
    if inner.major_heap.phase() == MajorGcPhase::Marking {
        for dom in domains {
            for satb_val in dom.mark_stack.drain_all() {
                // SAFETY: `satb_val` is either an already-`Gray` work item or a `White` Yuasa SATB capture.
                or_raise_invalid_arg(unsafe {
                    inner.major_heap.reenqueue_domain_mark_entry(satb_val)
                });
            }
        }
    }
}

/// Executes Stage 3 (Brief Mark-Termination & $O(E)$ Ephemeron Fixpoint STW): drains final SATB
/// stacks + mutator roots, resolves chained ephemerons in $O(E)$, sweeps unreachable continuations
/// across **all** domains, and partitions slabs across per-domain [`DomainSweepCursor`]s.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] driving mark termination.
/// * `caller_sp` - Native stack pointer of `leader_dom`.
fn run_major_mark_termination_stw(leader_dom: DomainId, caller_sp: usize) {
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |live| {
        with_live_stw_thread_domains(live, |domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                drain_all_domain_mark_stacks_at_stw(domains, inner);
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                for &slot_ptr in &snap.root_slots {
                    // SAFETY: `slot_ptr` is a validated mutator/global/continuation root slot at STW.
                    or_raise_invalid_arg(unsafe {
                        inner.major_heap.trace_and_shortcut_slot(slot_ptr)
                    });
                }
                // SAFETY: Draining final gray stack and converging $O(E)$ ephemerons + finalisers at STW.
                let _ =
                    or_raise_invalid_arg(unsafe { inner.major_heap.advance_marking(usize::MAX) });
                let _ = or_raise_invalid_arg(unsafe {
                    inner.major_heap.finish_marking_into_sweeping()
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                let mut cursors: Vec<&mut DomainSweepCursor> =
                    domains.iter_mut().map(|d| &mut d.sweep_cursor).collect();
                inner
                    .major_heap
                    .partition_sweep_slabs_across_domains(&mut cursors);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
}

/// Executes Stage 4 (Concurrent Per-Domain `BiBOP` Bitmap Sweeping) **without stopping peer domains**,
/// sweeping the calling domain's [`DomainSweepCursor`] and stealing untouched slabs from slower peers.
///
/// # Arguments
/// * `leader_dom` - Calling [`DomainId`].
/// * `caller_sp` - Calling domain stack pointer.
/// * `budget` - Maximum occupied slots/arenas to sweep in this slice.
///
/// # Returns
/// Pair `(swept_blocks, cycle_completed_to_idle)`.
fn run_concurrent_sweeping_slice_no_stw(
    leader_dom: DomainId,
    caller_sp: usize,
    budget: usize,
) -> (usize, bool) {
    let mut swept_total = 0_usize;
    let mut my_cursor = with_thread_domain(|tctx| core::mem::take(&mut tctx.sweep_cursor));
    while swept_total < budget {
        if my_cursor.is_finished() {
            let stole = with_all_thread_domains(|domains| {
                for dom in domains.iter_mut() {
                    let n = my_cursor.steal_untouched_from(&mut dom.sweep_cursor);
                    if n > 0 {
                        return true;
                    }
                }
                false
            });
            let has_central =
                with_global_inner(|inner| !inner.major_heap.central_sweep_is_finished());
            if !stole && !has_central {
                break;
            }
        }
        let rem = budget.saturating_sub(swept_total);
        let step = with_global_inner(|inner| {
            // SAFETY: Reserved sweep slabs (`claimed_flag == 1`) have zero concurrent mutator allocations.
            or_raise_invalid_arg(unsafe {
                inner.major_heap.advance_sweep_cursor(&mut my_cursor, rem)
            })
        });
        swept_total = swept_total.saturating_add(step);
        if step == 0 {
            break;
        }
    }
    with_thread_domain(|tctx| {
        tctx.sweep_cursor = my_cursor;
    });
    poll_current_domain_stw_if_attached();
    let completed = with_all_thread_domains(|domains| {
        let all_dom_done = domains.iter().all(|d| d.sweep_cursor.is_finished());
        if !all_dom_done {
            return false;
        }
        with_global_inner_no_poll(|inner| {
            let done = inner.major_heap.central_sweep_is_finished();
            if done {
                inner.major_heap.complete_sweeping_cycle();
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
            }
            done
        })
    });
    (swept_total, completed)
}

/// Computes the exact remaining work budget estimate across central and per-domain mark/sweep queues.
///
/// # Returns
/// Remaining work units (`0` when `MajorHeap::phase() == MajorGcPhase::Idle`).
fn current_remaining_major_work_estimate() -> usize {
    let (extra_gray, extra_sweep) = with_all_thread_domains(|domains| {
        let g: usize = domains.iter().map(|d| d.mark_stack.len()).sum();
        let s: usize = domains
            .iter()
            .map(|d| d.sweep_cursor.remaining_slabs())
            .sum();
        (g, s)
    });
    with_global_inner(|inner| {
        inner
            .major_heap
            .remaining_work_estimate(extra_gray, extra_sweep)
    })
}

/// Executes the root-mark, concurrent-mark, mark-termination, and concurrent-sweep sub-phases of
/// [`run_major_slice_concurrent`] while emitting `Runtime_events` phase spans.
///
/// # Arguments
/// * `leader_dom` - [`DomainId`] driving the slice.
/// * `caller_sp` - Approximate caller stack pointer.
/// * `cur_phase` - Observed [`MajorGcPhase`] at slice entry.
/// * `mode` - Requested [`MajorSliceMode`].
/// * `budget` - Non-zero slice work budget.
///
/// # Returns
/// `true` iff this slice completed a sweeping cycle back to [`MajorGcPhase::Idle`].
fn execute_major_slice_phases(
    leader_dom: DomainId,
    caller_sp: usize,
    cur_phase: MajorGcPhase,
    mode: MajorSliceMode,
    budget: usize,
) -> bool {
    let dom_idx = leader_dom.0;
    if cur_phase == MajorGcPhase::Idle {
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::MajorMarkRoots,
        );
        run_major_mark_init_stw(leader_dom, caller_sp);
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::MajorMarkRoots,
        );
    }
    let mut used = 0_usize;
    if !matches!(mode, MajorSliceMode::SweepOnly { .. }) {
        let mark_phase = if matches!(mode, MajorSliceMode::Idle { .. }) {
            crate::runtime_events::RuntimePhase::MajorMarkOpportunistic
        } else {
            crate::runtime_events::RuntimePhase::MajorMark
        };
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            mark_phase,
        );
        let (marked, all_empty) = run_concurrent_marking_slice_no_stw(budget);
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            mark_phase,
        );
        used = used.saturating_add(marked);
        if all_empty {
            crate::ffi::emit_live_runtime_phase_if_active(
                dom_idx,
                crate::runtime_events::PhaseEdge::Begin,
                crate::runtime_events::RuntimePhase::MajorFinishMarking,
            );
            run_major_mark_termination_stw(leader_dom, caller_sp);
            crate::ffi::emit_live_runtime_phase_if_active(
                dom_idx,
                crate::runtime_events::PhaseEdge::End,
                crate::runtime_events::RuntimePhase::MajorFinishMarking,
            );
        }
    }
    if used < budget {
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::Begin,
            crate::runtime_events::RuntimePhase::MajorSweep,
        );
        let (_, done_now) = run_concurrent_sweeping_slice_no_stw(
            leader_dom,
            caller_sp,
            budget.saturating_sub(used),
        );
        crate::ffi::emit_live_runtime_phase_if_active(
            dom_idx,
            crate::runtime_events::PhaseEdge::End,
            crate::runtime_events::RuntimePhase::MajorSweep,
        );
        done_now
    } else {
        false
    }
}

/// Runs a concurrent mutator-paced major GC slice (`Standard`, **OCaml 5.5** `SweepOnly`, or `Idle`)
/// and returns the true remaining major-cycle work estimate.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
/// * `mode` - Requested [`MajorSliceMode`].
///
/// # Returns
/// Remaining major-cycle work budget (`0` once the cycle returns to `Idle`).
pub(in crate::ffi) fn run_major_slice_concurrent(caller_sp: usize, mode: MajorSliceMode) -> usize {
    crate::ffi::memprof::drain_pending_memprof_samples_at_safepoint();
    let (leader_dom, auto_budget) = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        let min_work = crate::ffi::memprof::tweak_major_slice_min_work();
        (
            tctx.state.domain_id_typed(),
            tctx.runparam.major_slice.value().max(min_work),
        )
    });
    let cur_phase = with_global_inner(|inner| inner.major_heap.phase());
    let budget = match mode {
        MajorSliceMode::Standard { work_budget } => {
            if work_budget == 0 {
                auto_budget
            } else {
                work_budget
            }
        }
        MajorSliceMode::SweepOnly { work_budget } => {
            if cur_phase != MajorGcPhase::Sweeping || work_budget == 0 {
                return current_remaining_major_work_estimate();
            }
            work_budget
        }
        MajorSliceMode::Idle { work_budget } => {
            if cur_phase == MajorGcPhase::Idle || work_budget == 0 {
                return current_remaining_major_work_estimate();
            }
            work_budget
        }
    };

    let dom_idx = leader_dom.0;
    crate::ffi::emit_live_runtime_phase_if_active(
        dom_idx,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::MajorSlice,
    );
    let finished_cycle = execute_major_slice_phases(leader_dom, caller_sp, cur_phase, mode, budget);
    if finished_cycle {
        crate::ffi::memprof::run_post_major_memprof_deallocs(|raw| {
            with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
        });
    }
    drain_and_run_finalisers();
    crate::ffi::emit_live_major_heap_counters_if_active(dom_idx);
    crate::ffi::emit_live_runtime_phase_if_active(
        dom_idx,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::MajorSlice,
    );
    current_remaining_major_work_estimate()
}

/// Drains any active concurrent domain mark stacks and domain sweep cursors back into `MajorHeap` at STW
/// prior to synchronous `collect_full_major` or evacuating `compact_with_pinned_slabs`.
///
/// # Arguments
/// * `domains` - Mutable slice of all paused [`ThreadDomainContext`]s.
/// * `inner` - Locked [`GlobalFfiInner`].
fn consolidate_domain_major_queues_at_stw(
    domains: &mut [&mut ThreadDomainContext],
    inner: &mut GlobalFfiInner,
) {
    drain_all_domain_mark_stacks_at_stw(domains, inner);
    for dom in domains.iter_mut() {
        if !dom.sweep_cursor.is_finished() {
            let mut cur = core::mem::take(&mut dom.sweep_cursor);
            // SAFETY: Finishing `dom`'s reserved sweep slabs at STW before releasing domain caches.
            let _ = or_raise_invalid_arg(unsafe {
                inner.major_heap.advance_sweep_cursor(&mut cur, usize::MAX)
            });
        }
    }
    if inner.major_heap.phase() == MajorGcPhase::Sweeping {
        inner.major_heap.complete_sweeping_cycle();
    }
}

/// Runs a complete synchronous multi-domain major GC cycle (`Gc.full_major` / auto-major).
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
pub(in crate::ffi) fn run_full_major_gc_cycle(caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let leader_dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    crate::ffi::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::Major,
    );
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |live| {
        with_live_stw_thread_domains(live, |domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                inner.invalidate_inline_method_caches();
                consolidate_domain_major_queues_at_stw(domains, inner);
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: `snap.root_slots` contains validated `*mut u64` slots across all live domains.
                let _ = or_raise_invalid_arg(unsafe {
                    inner.major_heap.collect_full_major(&snap.root_slots)
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
            });
        });
    });
    or_raise_invalid_arg(stw_res);
    crate::ffi::memprof::run_post_major_memprof_deallocs(|raw| {
        with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
    });
    drain_and_run_finalisers();
    crate::ffi::emit_live_major_heap_counters_if_active(leader_dom.0);
    crate::ffi::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::Major,
    );
}

/// Completes the currently active major GC cycle (`Gc.major`), or runs one cycle if currently `Idle`.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
fn run_finish_current_major_cycle(caller_sp: usize) {
    with_global_inner(|inner| inner.major_heap.note_forced_major_collection());
    let active = with_global_inner(|inner| inner.major_heap.phase() != MajorGcPhase::Idle);
    if active {
        while run_major_slice_concurrent(caller_sp, MajorSliceMode::Standard { work_budget: 128 })
            > 0
        {}
    } else {
        run_full_major_gc_cycle(caller_sp);
    }
}

/// Executes evacuating `BiBOP` pool compaction (`Gc.compact`), relocating surviving blocks out of
/// sparse `32 KiB` slabs, rewriting all roots/heap/weak/ephemeron/`Infix_tag` pointers, releasing
/// emptied slabs to the OS, and relocating tracked `Gc.Memprof` major entries.
///
/// # Arguments
/// * `caller_sp` - Approximate caller stack pointer for root scanning.
fn run_evacuating_compaction_cycle(caller_sp: usize) {
    or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
    let leader_dom = with_thread_domain(|tctx| {
        tctx.last_safepoint_sp.store(caller_sp, Ordering::Release);
        tctx.state.domain_id_typed()
    });
    crate::ffi::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::Begin,
        crate::runtime_events::RuntimePhase::Compact,
    );
    let stw_res = global_runtime().stw.run_stw_handshake(leader_dom, |live| {
        with_live_stw_thread_domains(live, |domains| {
            with_gc_roots_frametables_and_inner_no_poll(|global_roots, frametables, inner| {
                consolidate_domain_major_queues_at_stw(domains, inner);
                inner.major_heap.note_forced_major_collection();
                let snap = collect_all_domains_major_roots(
                    domains,
                    leader_dom,
                    caller_sp,
                    DomainSlabReleasePolicy::ReleaseAllForCompactionOrFullStw,
                    global_roots,
                    frametables,
                    inner,
                );
                // SAFETY: All mutators are paused at STW, domain slab caches were released, and
                // `snap.pinned_slabs` pins any conservative C/Rust stack-referenced slabs.
                let (_, relocations) = or_raise_invalid_arg(unsafe {
                    inner
                        .major_heap
                        .compact_with_pinned_slabs(&snap.root_slots, &snap.pinned_slabs)
                });
                for dom in domains.iter_mut() {
                    dom.hw_fibers
                        .sweep_unreachable_continuations(&snap.live_continuations);
                }
                inner.invalidate_inline_method_caches();
                refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
                relocations
            })
        })
    });
    let relocations = or_raise_invalid_arg(stw_res);
    crate::ffi::memprof::relocate_tracked_major_blocks(&relocations);
    crate::ffi::memprof::run_post_major_memprof_deallocs(|raw| {
        with_global_inner(|inner| inner.major_heap.has_block_raw(raw))
    });
    drain_and_run_finalisers();
    crate::ffi::emit_live_major_heap_counters_if_active(leader_dom.0);
    crate::ffi::emit_live_runtime_phase_if_active(
        leader_dom.0,
        crate::runtime_events::PhaseEdge::End,
        crate::runtime_events::RuntimePhase::Compact,
    );
}

/// Registers a `Gc.finalise` or `Gc.finalise_last` callback on `params`.
///
/// # Arguments
/// * `prim` - `"caml_final_register"` or `"caml_final_register_called_without_value"`.
/// * `params` - `[callback_closure, target_block]` slice.
/// * `caller_sp` - Native stack pointer for young-to-major promotion.
///
/// # Returns
/// `Val_unit` word.
fn register_gc_finaliser_prim(prim: &str, params: &[i64], caller_sp: usize) -> i64 {
    let raw_cb = param_rv(params, 0);
    let raw_tgt = param_rv(params, 1);
    if raw_tgt.is_immediate() {
        raise_named_with_rust_str("Invalid_argument", "Gc.finalise");
    }
    let [cb, tgt] = ensure_promoted_to_major([raw_cb, raw_tgt], caller_sp);
    let token = NEXT_FINALISER_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mut cb_pin = Box::new(cb.raw());
    let cb_pin_ptr = &raw mut *cb_pin;
    with_global_roots_write(|roots| {
        let _ = roots.register_global(cb_pin_ptr);
    });
    let reg_res = with_global_inner(|inner| {
        let cb_id = FinalizerCallbackId(token);
        let res = if prim == "caml_final_register" {
            inner.major_heap.register_finalise(cb_id, tgt)
        } else {
            inner.major_heap.register_finalise_last(cb_id, tgt)
        };
        if res.is_ok() {
            inner.finaliser_roots.insert(token, cb_pin);
            None
        } else {
            Some((res, cb_pin))
        }
    });
    if let Some((err_res, mut rejected_box)) = reg_res {
        let ptr = &raw mut *rejected_box;
        with_global_roots_write(|roots| {
            roots.remove_global(ptr);
        });
        drop(rejected_box);
        or_raise_invalid_arg(err_res);
    }
    RuntimeValue::UNIT.raw().cast_signed()
}

/// Dispatches `Gc.ramp_up` and `Gc.ramp_down` (`caml_gc_ramp_*`) primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
fn dispatch_gc_ramp_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_gc_ramp_up_begin" => {
            let base = with_global_inner(|inner| inner.major_heap.begin_ramp_up());
            let base_i64 = i64::try_from(base).unwrap_or(i64::MAX >> 1);
            Some(
                RuntimeValue::from_i64_wrapping(base_i64)
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_gc_ramp_up_end" => {
            let start = u64::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            let delta = with_global_inner(|inner| inner.major_heap.end_ramp_up(start));
            let delta_i64 = i64::try_from(delta).unwrap_or(i64::MAX >> 1);
            Some(
                RuntimeValue::from_i64_wrapping(delta_i64)
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_gc_ramp_down" => {
            let words = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            with_global_inner(|inner| inner.major_heap.ramp_down(words));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `Gc` collection, ramp-up/down, finaliser, and `Memprof` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for GC scanning.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_gc_cycle_and_finaliser_prim(
    prim: &str,
    params: &[i64],
    caller_sp: usize,
) -> Option<i64> {
    if let Some(ramp_res) = dispatch_gc_ramp_prim(prim, params) {
        return Some(ramp_res);
    }
    match prim {
        "caml_gc_minor" => {
            or_raise_invalid_arg(run_minor_gc_coordinated(caller_sp));
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major" => {
            run_finish_current_major_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_full_major" => {
            with_global_inner(|inner| inner.major_heap.note_forced_major_collection());
            run_full_major_gc_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_compaction" => {
            run_evacuating_compaction_cycle(caller_sp);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_gc_major_slice" | "caml_gc_major_slice_mode" => {
            let budget = usize::try_from(param_int(params, 0).max(0)).unwrap_or(0);
            let mode = if prim == "caml_gc_major_slice_mode" {
                match param_int(params, 1) {
                    1 => MajorSliceMode::SweepOnly {
                        work_budget: budget,
                    },
                    2 => MajorSliceMode::Idle {
                        work_budget: budget,
                    },
                    _ => MajorSliceMode::Standard {
                        work_budget: budget,
                    },
                }
            } else {
                MajorSliceMode::Standard {
                    work_budget: budget,
                }
            };
            let rem = run_major_slice_concurrent(caller_sp, mode);
            let rem_i64 = i64::try_from(rem).unwrap_or(i64::MAX >> 1);
            Some(RuntimeValue::from_i64_wrapping(rem_i64).raw().cast_signed())
        }
        "caml_final_register" | "caml_final_register_called_without_value" => {
            Some(register_gc_finaliser_prim(prim, params, caller_sp))
        }
        "caml_pin_immortal_const" => {
            let raw = param_rv(params, 0);
            let [promoted] = ensure_promoted_to_major([raw], caller_sp);
            let token = NEXT_FINALISER_TOKEN.fetch_add(1, Ordering::Relaxed);
            let mut pin = Box::new(promoted.raw());
            let pin_ptr = &raw mut *pin;
            with_global_roots_write(|roots| {
                let _ = roots.register_global(pin_ptr);
            });
            with_global_inner(|inner| {
                inner.finaliser_roots.insert(token, pin);
            });
            Some(promoted.raw().cast_signed())
        }
        "caml_final_release" => {
            FINALISER_RUNNING_GUARD.store(false, Ordering::Release);
            drain_and_run_finalisers();
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        p if p.starts_with("caml_eventlog_") => {
            crate::ffi::program_entry::try_dispatch_optional_runtime_events_prim(prim, params)
        }
        "caml_gc_set" => Some(crate::ffi::memprof::handle_caml_gc_set(params)),
        "caml_memprof_start" => Some(crate::ffi::memprof::handle_caml_memprof_start(params)),
        "caml_memprof_stop" => Some(crate::ffi::memprof::handle_caml_memprof_stop()),
        "caml_memprof_stop_checked" => {
            Some(crate::ffi::memprof::handle_caml_memprof_stop_checked())
        }
        "caml_memprof_discard" => Some(crate::ffi::memprof::handle_caml_memprof_discard(params)),
        _ => None,
    }
}

/// Sums `(minor_words, promoted_words, minor_collections)` across all currently attached domains
/// plus previously retired secondary domains.
///
/// # Returns
/// Cumulative `(minor_words, promoted_words, minor_collections)` tuple.
#[must_use]
fn aggregate_process_minor_counters() -> (u64, u64, u64) {
    let (mut min_w, mut prom_w, mut min_c) = crate::ffi::memprof::retired_domain_minor_totals();
    with_all_thread_domains(|domains| {
        for dom in domains.iter() {
            min_w = min_w.saturating_add(dom.minor_stats.effective_minor_words(&dom.state));
            prom_w = prom_w.saturating_add(dom.minor_stats.promoted_words);
            min_c = min_c.saturating_add(dom.minor_stats.minor_collections);
        }
    });
    (min_w, prom_w, min_c)
}

/// Dispatches `Gc` statistics, `Gc.control`, and OCaml 5.5 `Gc.Tweak` primitives.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw signed `i64` parameter slice.
/// * `caller_sp` - Approximate caller stack pointer for stack-size accounting.
///
/// # Returns
/// `Some(result_word)` if `prim` matches, else `None`.
pub(super) fn dispatch_gc_stats_prim(prim: &str, params: &[i64], caller_sp: usize) -> Option<i64> {
    match prim {
        "caml_get_minor_free" => {
            let free = with_thread_domain(|tctx| {
                let yp = tctx.state.young_ptr.addr();
                let ys = tctx.state.young_start.addr();
                i64::try_from(yp.saturating_sub(ys) / 8).unwrap_or(0)
            });
            Some(RuntimeValue::from_i64_wrapping(free).raw().cast_signed())
        }
        "caml_gc_minor_words" => {
            let (min_w, _, _) = aggregate_process_minor_counters();
            let mw = crate::ffi::memprof::u64_to_f64(min_w);
            let b =
                or_raise_invalid_arg(with_global_inner(|inner| inner.major_heap.alloc_double(mw)));
            Some(b.raw().cast_signed())
        }
        "caml_gc_counters" => {
            poll_current_domain_stw_if_attached();
            let (min_w, prom_w, _) = aggregate_process_minor_counters();
            with_all_thread_domains(|domains| {
                with_global_inner_no_poll(|inner| {
                    for dom in domains.iter_mut() {
                        inner
                            .major_heap
                            .flush_domain_cache_stats(&mut dom.state.major_slab_cache);
                    }
                });
            });
            let tup = with_global_inner(|inner| -> OlangResult<RuntimeValue> {
                let min_f = crate::ffi::memprof::u64_to_f64(min_w);
                let prom_f = crate::ffi::memprof::u64_to_f64(prom_w);
                let maj_f =
                    crate::ffi::memprof::u64_to_f64(inner.major_heap.stats().major_allocated_words);
                let f0 = inner.major_heap.alloc_double(min_f)?;
                let f1 = inner.major_heap.alloc_double(prom_f)?;
                let f2 = inner.major_heap.alloc_double(maj_f)?;
                let (tag0, unit) = (BlockTag::Structured(0), RuntimeValue::UNIT.raw());
                let blk = inner
                    .major_heap
                    .alloc_shr(Wosize::new(3)?, tag0, unit, None)?;
                // SAFETY: `blk` has 3 words.
                unsafe { write_block_words_unchecked(blk, &[f0.raw(), f1.raw(), f2.raw()]) };
                Ok(blk)
            });
            Some(or_raise_invalid_arg(tup).raw().cast_signed())
        }
        "caml_gc_stat" => Some(build_exact_gc_stat_record(caller_sp)),
        "caml_gc_quick_stat" => Some(build_cached_gc_quick_stat_record(caller_sp)),
        "caml_gc_get" => Some(crate::ffi::memprof::handle_caml_gc_get()),
        "caml_gc_tweak_set" => Some(crate::ffi::memprof::handle_caml_gc_tweak_set(params)),
        "caml_gc_tweak_get" => Some(crate::ffi::memprof::handle_caml_gc_tweak_get(params)),
        "caml_gc_tweak_list_active" => {
            Some(crate::ffi::memprof::handle_caml_gc_tweak_list_active())
        }
        _ => None,
    }
}

/// Allocates and initializes an 18-field OCaml 5.5 `Gc.stat` record from `(min_w, prom_w, min_cols)`,
/// `snap`, and `(stack_size, live_stacks_words)`.
///
/// # Arguments
/// * `minor_counters` - `(minor_words, promoted_words, minor_collections)` tuple.
/// * `snap` - [`GcHeapStatSnapshot`] metrics.
/// * `stack_size` - Active fiber stack size in words on the calling domain.
/// * `live_stacks_words` - OCaml 5.5 cumulative live fiber/continuation stack words.
///
/// # Returns
/// Tagged OCaml pointer to the 18-field `Gc.stat` block.
fn alloc_gc_stat_record_from_snapshot(
    minor_counters: (u64, u64, u64),
    snap: GcHeapStatSnapshot,
    stack_size: usize,
    live_stacks_words: usize,
) -> i64 {
    let (min_w, prom_w, min_cols) = minor_counters;
    let dtag = BlockTag::Double.to_byte();
    let (f_min, _) = or_raise_invalid_arg(alloc_young_rooted(1, dtag, [RuntimeValue::UNIT]));
    // SAFETY: `f_min` is a 1-word `Double_tag` block.
    unsafe {
        write_block_words_unchecked(f_min, &[crate::ffi::memprof::u64_to_f64(min_w).to_bits()]);
    }
    let (f_prom, [f_min]) = or_raise_invalid_arg(alloc_young_rooted(1, dtag, [f_min]));
    // SAFETY: `f_prom` is a 1-word `Double_tag` block.
    unsafe {
        write_block_words_unchecked(f_prom, &[crate::ffi::memprof::u64_to_f64(prom_w).to_bits()]);
    }
    let (f_maj, [f_min, f_prom]) =
        or_raise_invalid_arg(alloc_young_rooted(1, dtag, [f_min, f_prom]));
    // SAFETY: `f_maj` is a 1-word `Double_tag` block.
    unsafe {
        write_block_words_unchecked(
            f_maj,
            &[crate::ffi::memprof::u64_to_f64(snap.major_allocated_words).to_bits()],
        );
    }
    let (blk, [f_min, f_prom, f_maj]) =
        or_raise_invalid_arg(alloc_young_rooted(18, 0, [f_min, f_prom, f_maj]));
    let tag_u64 =
        |u: u64| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(i64::MAX >> 1)).raw();
    let tag_us =
        |u: usize| RuntimeValue::from_i64_wrapping(i64::try_from(u).unwrap_or(i64::MAX >> 1)).raw();
    let words = [
        f_min.raw(),
        f_prom.raw(),
        f_maj.raw(),
        tag_u64(min_cols),
        tag_u64(snap.major_collections),
        tag_us(snap.heap_words),
        tag_us(snap.heap_chunks),
        tag_us(snap.live_words),
        tag_us(snap.live_blocks),
        tag_us(snap.free_words),
        tag_us(snap.free_blocks),
        tag_us(snap.largest_free),
        tag_us(snap.fragments),
        tag_u64(snap.compactions),
        tag_us(snap.top_heap_words),
        tag_us(stack_size),
        tag_u64(snap.forced_major_collections),
        tag_us(live_stacks_words),
    ];
    // SAFETY: `blk` was freshly allocated with 18 payload words matching OCaml 5.5 `Gc.stat`.
    unsafe { write_block_words_unchecked(blk, &words) };
    blk.raw().cast_signed()
}

/// Scans all `BiBOP` slabs, large blocks, and domain fiber stacks to compute exact `Gc.stat ()`
/// and refreshes [`CACHED_QUICK_STAT`].
///
/// # Arguments
/// * `caller_sp` - Calling domain stack pointer.
///
/// # Returns
/// Tagged OCaml heap pointer to the 18-field `Gc.stat` record.
fn build_exact_gc_stat_record(caller_sp: usize) -> i64 {
    poll_current_domain_stw_if_attached();
    let leader_dom = with_thread_domain(|tctx| tctx.state.domain_id_typed());
    let minor_counters = aggregate_process_minor_counters();
    with_all_thread_domains(|domains| {
        with_global_inner_no_poll(|inner| {
            for dom in domains.iter_mut() {
                inner
                    .major_heap
                    .flush_domain_cache_stats(&mut dom.state.major_slab_cache);
            }
            refresh_quick_stat_locked(domains, leader_dom, caller_sp, &mut inner.major_heap);
        });
    });
    let (snap, stack_sz, live_stacks) = CACHED_QUICK_STAT.load_snapshot();
    alloc_gc_stat_record_from_snapshot(minor_counters, snap, stack_sz, live_stacks)
}

/// Builds the 18-field `Gc.quick_stat ()` record in $O(1)$ lock-free time from [`CACHED_QUICK_STAT`].
///
/// # Arguments
/// * `caller_sp` - Calling domain stack pointer (used only on first uninitialized cold call).
///
/// # Returns
/// Tagged OCaml heap pointer to the 18-field `Gc.stat` record.
fn build_cached_gc_quick_stat_record(caller_sp: usize) -> i64 {
    if !CACHED_QUICK_STAT.initialized.load(Ordering::Acquire) {
        return build_exact_gc_stat_record(caller_sp);
    }
    let minor_counters = aggregate_process_minor_counters();
    let (snap, stack_sz, live_stacks) = CACHED_QUICK_STAT.load_snapshot();
    alloc_gc_stat_record_from_snapshot(minor_counters, snap, stack_sz, live_stacks)
}
