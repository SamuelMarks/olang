// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2A `Lazy` CAS contention, `Weak`/`Ephemeron` corruption guards, simulated compaction, and `Gc.Tweak`/slices.
//!
//! SPEC: specs/07-domains-atomics-and-memory-model.md, specs/08-runtime-representation-and-ffi.md

use super::p2a_parallel_minor_gc::{
    COMPACT_CUSTOM_FIN_HITS, FIBER_STAT_RAN, call_prim, check, compact_custom_fin,
    fiber_body_calling_gc_stat, fiber_heff_return_cont, fiber_hv_passthrough, fn_u64_1, fn_u64_2,
    mk_closure, mk_str, tag_int,
};
use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::DomainId;
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::{
    caml_acquire_runtime_system, caml_alloc_shr, caml_c_thread_register, caml_c_thread_unregister,
    caml_register_global_root, caml_release_runtime_system, caml_remove_global_root,
    catch_caml_exception, from_c_val, olang_rt_shade_old_if_marking, to_c_val,
    write_block_words_unchecked,
};
use olang_rt::gc_major::{
    DomainMarkStack, DomainSweepCursor, EphemeronId, FinalizerCallbackId, LazyEvalOutcome,
    MajorHeap, WeakArrayId, atomic_set_block_tag_preserving_color, claim_lazy_inline_atomic,
};
use olang_rt::gc_slab::{DomainMajorSlabCache, PoolSizeClass};
use olang_rt::ports::SimulatedMemoryPort;
use olang_rt::value::{FORCING_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::collections::BTreeSet;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Exercises 2-thread `Lazy_tag -> Forcing_tag` CAS contention, unpublished `Forcing_tag` spin-timeout,
/// and concurrent `Forcing_tag -> Forward_tag` transition.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `bad_payloads` - Raw payload words exercising `inspect_forcing_payload -> None`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_lazy_cas_contention_and_spin_flip(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    bad_payloads: [u64; 4],
) -> OlangResult<()> {
    let mut lazy_batch = Vec::with_capacity(1_024);
    for _ in 0..1_024 {
        lazy_batch.push(
            heap.alloc_shr(Wosize::new(1)?, BlockTag::Lazy, 1, None)?
                .raw(),
        );
    }
    let lz_step = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let step_ref = &lz_step;
        let b = &lazy_batch;
        let h = scope.spawn(move || {
            for (idx, &raw) in b.iter().enumerate() {
                let target_odd = idx.saturating_mul(2).saturating_add(1);
                let _ = step_ref.fetch_add(1, Ordering::AcqRel);
                while step_ref.load(Ordering::Acquire) < target_odd.saturating_add(1) {
                    core::hint::spin_loop();
                }
                // SAFETY: Racing `Lazy_tag -> Forcing_tag` atomic header CAS on Domain 1.
                let _ =
                    unsafe { claim_lazy_inline_atomic(DomainId(1), RuntimeValue::from_raw(raw)) };
            }
        });
        for (idx, &raw) in lazy_batch.iter().enumerate() {
            let target_even = idx.saturating_mul(2).saturating_add(2);
            let _ = lz_step.fetch_add(1, Ordering::AcqRel);
            while lz_step.load(Ordering::Acquire) < target_even {
                core::hint::spin_loop();
            }
            // SAFETY: Racing `Lazy_tag -> Forcing_tag` atomic header CAS on Domain 0.
            let _ = unsafe { claim_lazy_inline_atomic(DomainId(0), RuntimeValue::from_raw(raw)) };
        }
        let _ = h.join();
    });
    for bad_f0 in bad_payloads {
        let forcing_blk = heap.alloc_shr(
            Wosize::new(1)?,
            BlockTag::Structured(FORCING_TAG_BYTE),
            bad_f0,
            None,
        )?;
        // SAFETY: `forcing_blk` is a live 1-word `Forcing_tag` block spinning through `inspect_forcing_payload -> None`.
        let out = unsafe { claim_lazy_inline_atomic(DomainId(0), forcing_blk)? };
        check(
            out == Ok(LazyEvalOutcome::Value(forcing_blk)),
            "spin-timeout on unpublished Forcing_tag payload",
        )?;
    }
    let spin_lazy = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Structured(FORCING_TAG_BYTE),
        1,
        None,
    )?;
    let spin_raw = spin_lazy.raw();
    std::thread::scope(|scope| -> OlangResult<()> {
        let flipper = scope.spawn(move || {
            let rv = RuntimeValue::from_raw(spin_raw);
            // SAFETY: Flipping `spin_lazy` to `Forward_tag(Val_int(123))` while main thread spins.
            unsafe {
                if let Ok(p) = rv.as_block_ptr() {
                    AtomicU64::from_ptr(p).store(tag_int(123).cast_unsigned(), Ordering::Release);
                }
                let _ = atomic_set_block_tag_preserving_color(rv, BlockTag::Forward);
            }
        });
        // SAFETY: `spin_lazy` transitions to `Forward_tag` mid-loop.
        let res = unsafe { claim_lazy_inline_atomic(DomainId(0), spin_lazy)? };
        let _ = flipper.join();
        let _ = res;
        Ok(())
    })
}

/// Covers corrupted inline `Weak`/`Ephemeron` rejections, `Forward_tag -> immediate` shading,
/// unmanaged `Infix_tag` shading/ephemeron keys, cyclic `Forward_tag` mark error, and 0-slab major cycle.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_corrupted_weak_ephem_and_marking_edges(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
) -> OlangResult<()> {
    let not_abs = heap.alloc_shr(Wosize::new(4)?, BlockTag::Structured(0), 1, None)?;
    let abs_1 = heap.alloc_shr(Wosize::new(1)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs_2_bad = heap.alloc_shr(Wosize::new(2)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs_3_bad = heap.alloc_shr(Wosize::new(3)?, BlockTag::AbstractNoScan, 1, None)?;
    for bad_w in [not_abs, abs_1, abs_2_bad] {
        check(
            heap.weak_check(WeakArrayId(bad_w.raw()), 0).is_err(),
            "corrupted inline Weak rejected",
        )?;
    }
    for bad_e in [not_abs, abs_2_bad, abs_3_bad] {
        check(
            heap.ephemeron_check_data(EphemeronId(bad_e.raw())).is_err(),
            "corrupted inline Ephemeron rejected",
        )?;
    }

    // `ramp_up` / `ramp_down` + `should_trigger_auto_major` suppression while `ramp_up_depth > 0`:
    let _huge = heap.alloc_shr(Wosize::new(600_000)?, BlockTag::String, 0, None)?;
    let base_w = heap.begin_ramp_up();
    check(
        !heap.should_trigger_auto_major(120),
        "auto-major suppressed during ramp_up",
    )?;
    let delta_w = heap.end_ramp_up(base_w);
    let _ = heap.should_trigger_auto_major(120);
    heap.ramp_down(delta_w);
    exercise_simulated_major_instantiation_arms()?;

    // Unmanaged stack `Infix_tag` closure in `shade_value` & `blocking_unmarked_major_addr`,
    // plus `Forward_tag -> immediate` and `Forward_tag -> block` child shortcutting in `blacken_single_gray_block`:
    let mut stack_closure = [
        GcHeaderWord::encode(Wosize::new(5)?, GcColor::Zero, BlockTag::Closure).raw(),
        0x1111,
        1,
        GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw(),
        0x2222,
        1,
    ];
    // SAFETY: `stack_closure[4]` is field 0 of the interior `Infix_tag` sub-header at `stack_closure[3]`.
    let unmanaged_infix =
        unsafe { RuntimeValue::from_block_ptr((&raw mut stack_closure).cast::<u64>().add(4))? };
    let fwd_imm = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Forward,
        tag_int(9).cast_unsigned(),
        None,
    )?;
    let real_child = heap.alloc_string(b"target")?;
    let fwd_blk = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, real_child.raw(), None)?;
    let holder = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Structured(0),
        fwd_blk.raw(),
        None,
    )?;
    let (eph_id, eph_owner) = heap.ephemeron_create(1)?;
    heap.ephemeron_set_key(eph_id, 0, Some(unmanaged_infix))?;
    heap.ephemeron_set_data(eph_id, Some(real_child))?;

    let mut roots = [holder.raw(), eph_owner.raw()];
    let root_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
    // SAFETY: Running marking + concurrent domain marking + empty distribution/partition edge cases.
    unsafe {
        let _ = heap.start_marking_cycle(&root_ptrs)?;
        heap.distribute_initial_gray_across_domains(&[]);
        heap.shade_value(fwd_imm)?;
        heap.shade_value(unmanaged_infix)?;
        let unshaded_cand = heap.alloc_string(b"born_black")?;
        let dstack = DomainMarkStack::new();
        dstack.push_local(unmanaged_infix);
        dstack.push_local(unshaded_cand);
        dstack.push_local(holder);
        let _ = heap.advance_concurrent_domain_marking(&dstack, &[&dstack], 16)?;
        let _ = heap.finish_marking_into_sweeping()?;
        check(
            !heap.central_sweep_is_finished(),
            "central sweep pending with slabs + large",
        )?;
        heap.partition_sweep_slabs_across_domains(&mut []);
        let _ = heap.collect_full_major(&root_ptrs)?;
    }

    cover_duplicate_slab_release_cyclic_fwd_and_zero_slab_edges(heap)?;
    cover_simulated_evacuating_compaction_all_object_kinds()
}

/// Exercises duplicate `partial_slabs` guard in `release_domain_slabs`, cyclic `Forward_tag` error in
/// `advance_marking`, and empty `0`-slab `MajorHeap` `collect_full_major` / `compact`.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_duplicate_slab_release_cyclic_fwd_and_zero_slab_edges(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
) -> OlangResult<()> {
    let cls2 = PoolSizeClass::from_wosize(2).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls2"),
    })?;
    let (claimed_b, slot_p) = heap.claim_and_alloc_slot_for_domain(cls2, None)?;
    // SAFETY: Initializing claimed slot header.
    let _ = unsafe {
        RuntimeValue::init_block_at(
            slot_p,
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::String),
            0,
        )?
    };
    let mut dup_cache1 = DomainMajorSlabCache::new();
    let mut dup_cache2 = DomainMajorSlabCache::new();
    let _ = dup_cache1.install_claimed_slab(cls2, claimed_b);
    let _ = dup_cache2.install_claimed_slab(cls2, claimed_b);
    heap.release_domain_slabs(&mut dup_cache1);
    heap.release_domain_slabs(&mut dup_cache2);

    let cyc_fwd = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, 1, None)?;
    let cyc_parent = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Structured(0),
        cyc_fwd.raw(),
        None,
    )?;
    // SAFETY: Creating intentional self-forwarding `Forward_tag` cycle to verify `advance_marking` error path.
    unsafe {
        cyc_fwd.as_block_ptr()?.write(cyc_fwd.raw());
        let mut bad_root = cyc_parent.raw();
        let _ = heap.start_marking_cycle(&[&raw mut bad_root])?;
        check(
            heap.advance_marking(16).is_err(),
            "cyclic Forward_tag surfaces RuntimeFault in advance_marking",
        )?;
    }

    let mut empty_heap = MajorHeap::new(SimulatedMemoryPort::new());
    // SAFETY: Empty roots on fresh 0-slab heap.
    unsafe {
        let mut empty_cursors: [&mut DomainSweepCursor; 0] = [];
        empty_heap.partition_sweep_slabs_across_domains(&mut empty_cursors);
        let mut one_cursor = DomainSweepCursor::new();
        let mut cursors = [&mut one_cursor];
        empty_heap.partition_sweep_slabs_across_domains(&mut cursors);
        let _ = empty_heap.collect_full_major(&[])?;
        let c_stats = empty_heap.compact(&[])?;
        check(c_stats.compactions == 1, "empty MajorHeap::compact")?;
        let large_only = empty_heap.alloc_shr(Wosize::new(200)?, BlockTag::String, 0, None)?;
        let mut lo_root = large_only.raw();
        let _ = empty_heap.collect_full_major(&[&raw mut lo_root])?;
    }
    Ok(())
}

/// Populates `cls128` sparse + target slabs in `heap` and appends surviving roots to `roots`.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `roots` - Surviving root vector.
///
/// # Returns
/// Surviving `128`-word string [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn populate_cls128_compaction_slabs(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    roots: &mut Vec<u64>,
) -> OlangResult<RuntimeValue> {
    let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls128"),
    })?;
    let cap128 = usize::from(cls128.slots_per_slab());
    let wo128 = Wosize::new(128)?;
    for i in 0..cap128 {
        let b = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
        if i.saturating_add(1) < cap128 {
            roots.push(b.raw());
        }
    }
    for i in 0..cap128 {
        let b = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
        if i.saturating_add(5) < cap128 {
            roots.push(b.raw());
        }
    }
    let sparse_custom = heap.alloc_shr(wo128, BlockTag::Custom, 0, Some(compact_custom_fin))?;
    let sparse_abs = heap.alloc_shr(wo128, BlockTag::AbstractNoScan, 0x9999, None)?;
    let sparse_str = heap.alloc_shr(wo128, BlockTag::String, 0x77, None)?;
    for _ in 3..cap128 {
        let _dead = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
    }
    roots.extend([sparse_custom.raw(), sparse_abs.raw(), sparse_str.raw()]);
    Ok(sparse_str)
}

/// Populates the dense `cls6` destination slab (including unmoved `Weak`, `Ephemeron`, and finalisers).
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `roots` - Surviving root vector.
///
/// # Returns
/// Unmoved dead-then-resurrected `FirstPass` block [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn populate_dense_cls6_compaction_slab(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    roots: &mut Vec<u64>,
) -> OlangResult<RuntimeValue> {
    let cls6 = PoolSizeClass::from_wosize(6).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls6"),
    })?;
    let cap6 = usize::from(cls6.slots_per_slab());
    let wo6 = Wosize::new(6)?;
    let unmoved_fin1 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let unmoved_fin2 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let unmoved_dead_res = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(10), unmoved_fin1)?;
    heap.register_finalise_last(FinalizerCallbackId(11), unmoved_fin2)?;
    heap.register_finalise(FinalizerCallbackId(12), unmoved_dead_res)?;
    let (_, unmoved_weak) = heap.weak_create(4)?;
    let (_, unmoved_ephem) = heap.ephemeron_create(3)?;
    roots.extend([
        unmoved_fin1.raw(),
        unmoved_fin2.raw(),
        unmoved_weak.raw(),
        unmoved_ephem.raw(),
    ]);
    for _ in 0..10 {
        roots.push(heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?.raw());
    }
    for _ in 15..cap6 {
        let _dead = heap.alloc_shr(wo6, BlockTag::String, 0, None)?;
    }
    let abs1_surv = heap.alloc_shr(Wosize::new(1)?, BlockTag::AbstractNoScan, 1, None)?;
    let abs2_ephem_bad = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::AbstractNoScan,
        (0x2A5F_4550_484D_0002_u64 << 1) | 1_u64,
        None,
    )?;
    roots.extend([abs1_surv.raw(), abs2_ephem_bad.raw()]);
    Ok(unmoved_dead_res)
}

/// Exercises `MajorHeap::compact` & `compact_with_pinned_slabs` across sparse multi-slab pools,
/// target-slab spillovers, full/claimed/pinned slabs, `Custom_tag` finalizer relocation,
/// `Gc.finalise`/`finalise_last`/`RunnableFinalizer`, inline `Weak`/`Ephemeron`, and `Infix_tag` closures.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_simulated_evacuating_compaction_all_object_kinds() -> OlangResult<()> {
    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    let mut roots: Vec<u64> = Vec::new();
    let sparse_str = populate_cls128_compaction_slabs(&mut heap, &mut roots)?;
    let unmoved_dead_res = populate_dense_cls6_compaction_slab(&mut heap, &mut roots)?;
    let wo6 = Wosize::new(6)?;
    let dense_slab1_roots: [u64; 0] = [];
    // Second (sparser: `9 < 14` live!) `cls6` slab holds rich special objects that EVACUATE into Slab 1!
    let multi_cl = heap.alloc_shr(wo6, BlockTag::Closure, 1, None)?;
    let bad_infix_cl = heap.alloc_shr(wo6, BlockTag::Closure, 1, None)?;
    let (wid, w_owner) = heap.weak_create(4)?; // 2 + 4 = 6 words (`cls6`)!
    let (eid, e_owner) = heap.ephemeron_create(3)?; // 3 + 3 = 6 words (`cls6`)!
    let fin1_tgt = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let fin2_tgt = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let holder6 = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(1), fin1_tgt)?;
    heap.register_finalise_last(FinalizerCallbackId(2), fin2_tgt)?;

    // Also hold 1 claimed slab in `held_cache` (`claimed != 0`) and 1 pinned slab (`pinned_slabs`) during compaction!
    let mut held_cache = DomainMajorSlabCache::new();
    let claimed_blk =
        heap.alloc_shr_with_domain_cache(&mut held_cache, Wosize::new(16)?, BlockTag::String, 0)?;
    let pinned_blk = heap.alloc_shr(Wosize::new(32)?, BlockTag::String, 0, None)?;
    let mut pinned_set = BTreeSet::new();
    if let Some(pbase) = heap.enclosing_slab_base(pinned_blk.raw()) {
        pinned_set.insert(pbase);
    }

    // SAFETY: Initializing `Infix_tag` closures, `Weak`, `Ephemeron`, and `holder6` references before compaction.
    let mut infix_root_raw: u64;
    unsafe {
        let mp = multi_cl.as_block_ptr()?;
        mp.write(0x1000);
        mp.add(1).write(3);
        mp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        mp.add(3).write(0x2000);
        mp.add(4).write(3);
        mp.add(5).write(sparse_str.raw());
        infix_root_raw = RuntimeValue::from_block_ptr(mp.add(3))?.raw();

        let bp = bad_infix_cl.as_block_ptr()?;
        bp.write(0x1000);
        bp.add(1).write(3);
        bp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(5)?, GcColor::Zero, BlockTag::Infix).raw());
        bp.add(3).write(0x2000);
        bp.add(4).write(3);
        bp.add(5).write(1);

        heap.weak_set(wid, 0, Some(sparse_str))?;
        heap.ephemeron_set_key(eid, 0, Some(sparse_str))?;
        heap.ephemeron_set_data(eid, Some(fin1_tgt))?;

        let hp = holder6.as_block_ptr()?;
        hp.write(infix_root_raw);
        hp.add(1).write(bad_infix_cl.raw());
        hp.add(2).write(w_owner.raw());
        hp.add(3).write(e_owner.raw());
        hp.add(4).write(fin1_tgt.raw());
        hp.add(5).write(fin2_tgt.raw());
    }
    // Queue a `RunnableFinalizer::FirstPass` (and `LastPass`) whose resurrected target ALSO relocates during compaction!
    let dead_resurrected = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    let dead_last = heap.alloc_shr(wo6, BlockTag::Structured(0), 1, None)?;
    heap.register_finalise(FinalizerCallbackId(3), dead_resurrected)?;
    heap.register_finalise_last(FinalizerCallbackId(4), dead_last)?;

    roots.extend(dense_slab1_roots);
    roots.extend([holder6.raw(), claimed_blk.raw(), pinned_blk.raw()]);
    let mut root_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
    root_ptrs.push(&raw mut infix_root_raw);

    let slabs_before = heap.slab_count();
    // SAFETY: All roots are valid; `compact_with_pinned_slabs` runs full major GC (queuing `FirstPass` on
    // `dead_resurrected`, though unrooted in the compaction pass unless rooted after resurrection — let's run
    // `collect_full_major` once to queue `RunnableFinalizer::FirstPass`, root `dead_resurrected`, then compact!).
    unsafe {
        let _ = heap.collect_full_major(&root_ptrs)?;
        let mut res_root = dead_resurrected.raw();
        let mut unmoved_res_root = unmoved_dead_res.raw();
        let mut cmp_ptrs: Vec<*mut u64> = roots.iter_mut().map(ptr::from_mut).collect();
        cmp_ptrs.push(&raw mut infix_root_raw);
        cmp_ptrs.push(&raw mut res_root);
        cmp_ptrs.push(&raw mut unmoved_res_root);
        let (stats, relocs) = heap.compact_with_pinned_slabs(&cmp_ptrs, &pinned_set)?;
        check(
            !relocs.is_empty() && heap.slab_count() < slabs_before && stats.compactions == 1,
            "evacuating compaction relocated sparse slabs and unmapped empty arenas",
        )?;
        let infix_after = RuntimeValue::from_raw(infix_root_raw);
        check(
            infix_after.read_header()?.tag == BlockTag::Infix,
            "relocated interior Infix_tag pointer remains valid",
        )?;
        heap.release_domain_slabs(&mut held_cache);
        let prev_hits = COMPACT_CUSTOM_FIN_HITS.load(Ordering::Relaxed);
        let _ = heap.collect_full_major(&[])?;
        check(
            COMPACT_CUSTOM_FIN_HITS.load(Ordering::Relaxed) > prev_hits,
            "relocated Custom_tag finalizer ran on subsequent sweep",
        )?;
    }
    Ok(())
}

/// Exercises `Gc.quick_stat` (pre-init & post-init), `Gc.ramp_up`/`ramp_down`, OCaml 5.5 `Gc.Tweak`,
/// `Gc.major_slice_mode` (`Standard`/`SweepOnly`/`Idle`), active `Gc.major`, and `Gc.compact` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_gc_tweak_ramp_slice_modes_and_stat_primitives() -> OlangResult<()> {
    // 1. Call `caml_gc_quick_stat` FIRST before any major GC has populated `CACHED_QUICK_STAT`:
    let qs0 = RuntimeValue::from_raw(call_prim("caml_gc_quick_stat", &[]).cast_unsigned());
    // SAFETY: `qs0` is an 18-field OCaml 5.5 `Gc.stat` record (`field 17 = live_stacks_words`).
    unsafe {
        check(
            qs0.read_header()?.wosize_words == 18,
            "18-field OCaml 5.5 Gc.stat",
        )?;
    }

    // 2. Call `caml_gc_stat` inside a running effect fiber with a suspended parent & continuation:
    let hv = mk_closure(fn_u64_1(fiber_hv_passthrough), 1);
    let hx = mk_closure(fn_u64_1(fiber_hv_passthrough), 1);
    let heff = mk_closure(fn_u64_2(fiber_heff_return_cont), 2);
    let body = mk_closure(fn_u64_1(fiber_body_calling_gc_stat), 1);
    let fib = call_prim("caml_alloc_stack", &[hv, hx, heff]);
    let _unstarted_stat = call_prim("caml_gc_stat", &[]);
    let raw_f = call_prim("caml_continuation_use", &[fib]);
    let cont = call_prim("%resume", &[raw_f, body, tag_int(0), tag_int(0)]);
    let _suspended_stat = call_prim("caml_gc_stat", &[]);
    let raw_k = call_prim("caml_continuation_use", &[cont]);
    let res = call_prim("%resume", &[raw_k, hv, tag_int(0), tag_int(0)]);
    check(
        FIBER_STAT_RAN.load(Ordering::SeqCst) && res == tag_int(99),
        "Gc.stat inside active child fiber and with suspended continuation",
    )?;

    // 3. `caml_gc_ramp_up_begin`, `caml_gc_ramp_up_end`, `caml_gc_ramp_down`:
    let r_start = call_prim("caml_gc_ramp_up_begin", &[]);
    let _ = unsafe { caml_alloc_shr(16, 0) };
    let r_delta = call_prim("caml_gc_ramp_up_end", &[r_start]);
    let _ = call_prim("caml_gc_ramp_down", &[r_delta]);

    // 4. OCaml 5.5 `Gc.Tweak` (`set`, `get`, `list_active`, default reset, and error traps):
    for (p, bad) in [
        (
            "caml_gc_tweak_set",
            [mk_str("major_slice_min_work")].as_slice(),
        ),
        (
            "caml_gc_tweak_set",
            [mk_str("unknown_tweak_xyz"), tag_int(1)].as_slice(),
        ),
        ("caml_gc_tweak_get", [].as_slice()),
        (
            "caml_gc_tweak_get",
            [mk_str("unknown_tweak_xyz")].as_slice(),
        ),
    ] {
        let r = catch_caml_exception(|| {
            let _ = call_prim(p, bad);
            RuntimeValue::UNIT
        });
        check(
            matches!(r, ArchCatchOutcome::Raised(_)),
            "Gc.Tweak error trap",
        )?;
    }
    check(
        call_prim("caml_gc_tweak_list_active", &[]) == tag_int(0),
        "initially empty Gc.Tweak.list_active",
    )?;
    for (k, v) in [
        ("satb_buffer_flush_threshold", 2_i64),
        ("major_slice_min_work", 64_i64),
        ("minor_gc_work_steal_batch", 32_i64),
    ] {
        let ks = mk_str(k);
        let _ = call_prim("caml_gc_tweak_set", &[ks, tag_int(v)]);
        check(
            call_prim("caml_gc_tweak_get", &[ks]) == tag_int(v),
            "Gc.Tweak.get matches set value",
        )?;
    }
    check(
        call_prim("caml_gc_tweak_list_active", &[]) != tag_int(0),
        "non-empty Gc.Tweak.list_active",
    )?;
    // Reset `minor_gc_work_steal_batch` back to default `64` (`new_val == default_val` removes entry):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("minor_gc_work_steal_batch"), tag_int(64)],
    );
    cover_gc_major_slice_modes_and_mark_detach()
}

/// Exercises `caml_gc_major_slice_mode` (`Standard` / `SweepOnly` / `Idle`), active `caml_gc_major`,
/// un-flushed SATB compaction consolidation, and foreign-thread detach during `Marking`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn cover_gc_major_slice_modes_and_mark_detach() -> OlangResult<()> {
    let _ = call_prim("caml_gc_full_major", &[]);
    let _ = call_prim("caml_gc_major", &[]); // `active == false` branch!
    let _ = call_prim("caml_make_vect", &[tag_int(300), tag_int(1)]); // large `Array.make` when `Idle`!
    let _ = call_prim("caml_gc_quick_stat", &[]);
    check(
        call_prim("caml_gc_major_slice_mode", &[tag_int(10), tag_int(1)]) == tag_int(0)
            && call_prim("caml_gc_major_slice_mode", &[tag_int(10), tag_int(2)]) == tag_int(0),
        "SweepOnly & Idle return 0 when Idle",
    )?;
    // Build a chain of major blocks + 1 large `200`-word block + 1 single-slot `96`-word slab so we cover:
    // - `central_gray_is_empty() == false` (via SATB flush into central gray stack),
    // - `reenqueue_domain_mark_entry` on un-flushed `White` SATB entry (`threshold = 256`),
    // - multi-domain `SweepOnly` slab stealing (`stole == true`), `has_central == true`, `step == 0`,
    //   `all_dom_done && !central_sweep_is_finished()`, and `consolidate_domain_major_queues_at_stw` with `!dom.sweep_cursor.is_finished()`!
    let mut chain = tag_int(0);
    for _ in 0..350 {
        // SAFETY: Building 350-node linked chain so `run_finish_current_major_cycle` loops >= 3 times.
        let node = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        unsafe { write_block_words_unchecked(node, &[chain.cast_unsigned(), 1]) };
        chain = node.raw().cast_signed();
    }
    let mut big_surv = unsafe { caml_alloc_shr(200, u32::from(BlockTag::String.to_byte())) };
    let mut one_slot_96 = unsafe { caml_alloc_shr(96, u32::from(BlockTag::String.to_byte())) };
    unsafe {
        caml_register_global_root(&raw mut chain);
        caml_register_global_root(&raw mut big_surv);
        caml_register_global_root(&raw mut one_slot_96);
    }
    let rem1 = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    check(rem1 > tag_int(0), "entered Marking with remaining work > 0")?;
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(0), tag_int(2)]);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(1)]);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(2), tag_int(2)]);
    // Flush 3 SATB entries directly into `central_gray` (`threshold = 1`), then step `budget = 1` (`central_gray_is_empty() == false`!):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(1)],
    );
    unsafe {
        for _ in 0..3 {
            let fresh_w = caml_alloc_shr(2, 0); // BornBlack; use `White` tail nodes from `chain`!
            let _ = fresh_w;
        }
        // Walk `chain` to grab 3 still-`White` tail blocks and flush them into `central_gray`:
        let mut cur_rv = from_c_val(chain);
        for _ in 0..30 {
            if cur_rv.is_block() {
                cur_rv = cur_rv.read_field(0)?;
            }
        }
        for _ in 0..3 {
            if cur_rv.is_block() {
                olang_rt_shade_old_if_marking(to_c_val(cur_rv));
                cur_rv = cur_rv.read_field(0)?;
            }
        }
    }
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    // Finish active major cycle via `caml_gc_major` (`active == true` loop!):
    let _ = call_prim("caml_gc_major", &[]);

    // Set `satb_buffer_flush_threshold = 256`, enter `Marking`, push a `White` block onto `dom.mark_stack` WITHOUT flushing,
    // and call `caml_gc_compaction` (`reenqueue_domain_mark_entry` with `is_raw_block_gray == false`!):
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(256)],
    );
    let unwatched_white = unsafe { caml_alloc_shr(1, 0) };
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    unsafe { olang_rt_shade_old_if_marking(unwatched_white) };
    let _ = call_prim("caml_gc_compaction", &[]);

    // Also test a foreign C thread detaching during `MajorGcPhase::Marking` with a queued SATB item on `ctx.mark_stack`:
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(1), tag_int(0)]);
    let mark_exit_blk = unsafe { caml_alloc_shr(1, 0) };
    let mark_detacher = std::thread::spawn(move || {
        // SAFETY: Attaching foreign C thread during `Marking`, pushing SATB entry, and detaching so `detach_domain_by_token` drains it.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            olang_rt_shade_old_if_marking(mark_exit_blk);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = mark_detacher.join();
    let _ = call_prim("caml_gc_compaction", &[]);

    // Exercise multi-domain `SweepOnly` slab stealing + `has_central == true` + `step == 0` + unfinished `dom.sweep_cursor`:
    unsafe {
        caml_remove_global_root(&raw mut big_surv);
    }
    cover_multidomain_sweep_stealing_and_unfinished_sweep_compact();

    unsafe {
        caml_remove_global_root(&raw mut chain);
        caml_remove_global_root(&raw mut one_slot_96);
    }
    Ok(())
}

/// Exercises sibling arms of `MajorHeap<SimulatedMemoryPort>` methods in a single crate disambiguator:
/// `weak_raw_slot_ptr`, `ephemeron_base_and_arity`, `shade_value_into_vec`, `advance_marking(0)`,
/// `blocking_unmarked_major_addr` (managed `Infix_tag`, immediate, `Forward -> imm`, stack non-`Infix`),
/// `distribute_initial_gray_across_domains`, `partition_sweep_slabs_across_domains`, `central_sweep_is_finished`,
/// `collect_full_major` while `Marking`, and `release_domain_slabs` on a full slab.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_simulated_major_instantiation_arms() -> OlangResult<()> {
    let mut sim_heap = MajorHeap::new(SimulatedMemoryPort::new());
    let heap = &mut sim_heap;
    let (ok_w, w_blk) = heap.weak_create(1)?;
    check(
        heap.weak_check(WeakArrayId(9999), 0).is_err()
            && heap.weak_check(ok_w, 5).is_err()
            && !heap.weak_check(ok_w, 0)?
            && heap.ephemeron_check_data(EphemeronId(9999)).is_err(),
        "SimulatedMemoryPort Weak/Ephemeron bounds and unknown-ID checks",
    )?;
    let mut stack_non_infix = [
        GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::String).raw(),
        0xABCD,
    ];
    let managed_cl = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 1, None)?;
    let fwd_imm = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, 1, None)?;
    let dead_key = heap.alloc_string(b"dead_key")?;
    let (eph, e_blk) = heap.ephemeron_create(4)?;
    // SAFETY: Building managed `Infix_tag` inside `managed_cl` and stack non-`Infix` block, then exercising mark/sweep arms.
    unsafe {
        let cp = managed_cl.as_block_ptr()?;
        cp.write(0x1000);
        cp.add(1).write(3);
        cp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        cp.add(3).write(0x2000);
        cp.add(4).write(3);
        let managed_infix = RuntimeValue::from_block_ptr(cp.add(3))?;
        let non_infix_rv =
            RuntimeValue::from_block_ptr((&raw mut stack_non_infix).cast::<u64>().add(1))?;
        heap.ephemeron_set_key(eph, 0, Some(RuntimeValue::UNIT))?;
        heap.ephemeron_set_key(eph, 1, Some(fwd_imm))?;
        heap.ephemeron_set_key(eph, 2, Some(non_infix_rv))?;
        heap.ephemeron_set_key(eph, 3, Some(managed_infix))?;
        heap.ephemeron_set_data(eph, Some(w_blk))?;
        let (eph_dead, e_dead_blk) = heap.ephemeron_create(1)?;
        heap.ephemeron_set_key(eph_dead, 0, Some(dead_key))?;
        let mut rts = [e_blk.raw(), e_dead_blk.raw(), managed_cl.raw()];
        let rptrs: Vec<*mut u64> = rts.iter_mut().map(ptr::from_mut).collect();
        let _ = heap.start_marking_cycle(&rptrs)?;
        let _ = heap.should_trigger_auto_major(120);
        let mut out_g = Vec::new();
        heap.shade_value_into_vec(RuntimeValue::UNIT, &mut out_g)?;
        heap.shade_value_into_vec(non_infix_rv, &mut out_g)?;
        heap.shade_value_into_vec(managed_infix, &mut out_g)?;
        let _ = heap.advance_marking(0)?;
        let ds = DomainMarkStack::new();
        heap.distribute_initial_gray_across_domains(&[&ds]);
        for v in ds.drain_all() {
            heap.reenqueue_domain_mark_entry(v)?;
        }
        let _ = heap.advance_marking(usize::MAX)?;
        let _ = heap.finish_marking_into_sweeping()?;
        let mut cur = DomainSweepCursor::new();
        heap.partition_sweep_slabs_across_domains(&mut [&mut cur]);
        let _ = heap.advance_sweep_cursor(&mut cur, usize::MAX)?;
        heap.complete_sweeping_cycle();
        check(heap.central_sweep_is_finished(), "central sweep finished")?;
        // Also call `collect_full_major` while `phase == Marking` and `release_domain_slabs` on a full slab:
        let _ = heap.start_marking_cycle(&rptrs)?;
        let _ = heap.should_trigger_auto_major(120);
        let _ = heap.collect_full_major(&rptrs)?;
        let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("cls128"),
        })?;
        let mut full_cache = DomainMajorSlabCache::new();
        for _ in 0..cls128.slots_per_slab() {
            let _ = heap.alloc_shr_with_domain_cache(
                &mut full_cache,
                Wosize::new(128)?,
                BlockTag::String,
                0,
            )?;
        }
        heap.release_domain_slabs(&mut full_cache);
    }
    Ok(())
}

/// Steps `Standard(1)` until `Marking` transitions into `Sweeping` (detected when `large_blocks` is empty
/// and `remaining_work_estimate` becomes a positive multiple of `32` after traversing the linear `chain` spine).
///
/// # Arguments
/// * `slice_prim` - Pre-promoted `"caml_gc_major_slice_mode"` `String_tag` word.
pub(super) fn enter_sweeping_with_untouched_slabs(slice_prim: i64) {
    let _ = call_prim("caml_gc_full_major", &[]);
    let std1 = [tag_int(1), tag_int(0)];
    for step in 0..600 {
        // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode(1, Standard)`.
        let rem_tagged = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
        let rem = rem_tagged >> 1;
        if step >= 40 && rem > 0 && rem.trailing_zeros() >= 5 {
            break;
        }
    }
}

/// Steps `Standard(1)` one gray block at a time and drives `SweepOnly(1)` all the way to `Idle` (`0`).
///
/// # Arguments
/// * `slice_prim` - Pre-promoted `"caml_gc_major_slice_mode"` `String_tag` word.
pub(super) fn step_standard1_then_sweeponly1_to_idle(slice_prim: i64) {
    let std1 = [tag_int(1), tag_int(0)];
    let swp1 = [tag_int(1), tag_int(1)];
    // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode`.
    let _ = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
    'mark_to_sweep: for _ in 0..600 {
        for _ in 0..2_500 {
            // SAFETY: Zero-allocation direct dispatch of `caml_gc_major_slice_mode(1, SweepOnly)`.
            let rem = unsafe { olang_rt_stdlib_prim(slice_prim, 2, swp1.as_ptr()) };
            if rem == tag_int(0) {
                break 'mark_to_sweep;
            }
        }
        let _ = unsafe { olang_rt_stdlib_prim(slice_prim, 2, std1.as_ptr()) };
    }
}

/// Exercises 2-domain `SweepOnly` work stealing (`stole == true`), central large-block sweeping (`has_central == true`),
/// 1-slot slab trailing zero-word sweep (`step == 0`), and `consolidate_domain_major_queues_at_stw` on unfinished sweep cursors.
pub(super) fn cover_multidomain_sweep_stealing_and_unfinished_sweep_compact() {
    let mut slice_prim = mk_str("caml_gc_major_slice_mode");
    unsafe { caml_register_global_root(&raw mut slice_prim) };
    let swp1 = [tag_int(1), tag_int(1)];

    // 1. Deterministically enter `Sweeping` with all `>= 4` slabs untouched, probe `SweepOnly(0)`, steal half on `sweeper`, and detach mid-sweep!
    enter_sweeping_with_untouched_slabs(slice_prim);
    let _ = call_prim("caml_gc_major_slice_mode", &[tag_int(0), tag_int(1)]);
    let sp_copy = slice_prim;
    let sweeper = std::thread::spawn(move || {
        // SAFETY: Attaching helper domain and stepping `SweepOnly(1)` once (`stole == true`), then detaching with `>= 1` untouched slab!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let args = [tag_int(1), tag_int(1)];
            let _ = olang_rt_stdlib_prim(sp_copy, 2, args.as_ptr());
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = sweeper.join();
    for _ in 0..5_000 {
        // SAFETY: Finishing Domain 0's remaining sweep slabs via `SweepOnly(1)`.
        if unsafe { olang_rt_stdlib_prim(slice_prim, 2, swp1.as_ptr()) } == tag_int(0) {
            break;
        }
    }

    // 2. Single-domain `SweepOnly(1)` with 3 live oversized `220`-word blocks (`all_dom_done && !done` + `has_central == true`):
    let (mut b1, mut b2, mut b3) = unsafe {
        (
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
            caml_alloc_shr(220, u32::from(BlockTag::String.to_byte())),
        )
    };
    unsafe {
        caml_register_global_root(&raw mut b1);
        caml_register_global_root(&raw mut b2);
        caml_register_global_root(&raw mut b3);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    step_standard1_then_sweeponly1_to_idle(slice_prim);

    // 3. Unroot all oversized blocks (`sweep_large_entries` EMPTY) and step `SweepOnly(1)` to `0` (`step == 0` on 1-slot slab!):
    unsafe {
        caml_remove_global_root(&raw mut b1);
        caml_remove_global_root(&raw mut b2);
        caml_remove_global_root(&raw mut b3);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    step_standard1_then_sweeponly1_to_idle(slice_prim);

    // 4. Deterministically enter `Sweeping` with untouched slabs and call `caml_gc_compaction` (`!dom.sweep_cursor.is_finished()`):
    enter_sweeping_with_untouched_slabs(slice_prim);
    let _ = call_prim("caml_gc_compaction", &[]);
    unsafe { caml_remove_global_root(&raw mut slice_prim) };
}
