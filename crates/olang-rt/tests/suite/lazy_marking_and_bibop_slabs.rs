// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cheney write-barrier promotion, concurrent `Lazy`/marking/finalisers, and BIBOP slab allocator coverage.

use super::domains_and_minor_roots::{
    build_young_test_graph, ensure, exercise_caml_modify_barriers,
};
use olang_error::{OlangError, OlangResult};
use olang_rt::domain::{AbiPtr64, CamlDomainState, CamlRootsBlock, DomainId, DomainOutcome};
use olang_rt::gc_major::{
    EphemeronId, FinalizerCallbackId, LazyEvalOutcome, LazyForceMode, MajorGcPhase, MajorHeap,
    MajorSliceMode, RunnableFinalizer, WeakArrayId,
};
use olang_rt::gc_minor::{
    FiberRootRole, FiberStackRoots, FrametableDescriptor, FrametableRegistry, GlobalRootSet,
    MinorGcStats, MinorRootBundle, RememberedSet, StackFrameActivation, collect_minor,
    is_young_block, try_alloc_young,
};
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::{ArenaRegion, HostMemoryPort, SimulatedMemoryPort};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Exercises minor GC Cheney promotion across frametables, `Infix_tag` closures, and write barriers.
///
/// # Errors
/// Returns [`OlangError`] if any minor promotion or write-barrier check fails.
#[test]
fn minor_gc_barriers_and_cheney_promotion() -> OlangResult<()> {
    let mut reg = FrametableRegistry::new();
    reg.register_descriptor(FrametableDescriptor {
        return_pc: 0x4000,
        frame_size_bytes: 32,
        live_root_byte_offsets: vec![0, 8],
    });
    let mem = SimulatedMemoryPort::new();
    let young_arena = mem.allocate_arena(4096, 16)?;
    let mut ds = CamlDomainState::from_minor_arena(DomainId(0), young_arena);
    let mut major = MajorHeap::new(HostMemoryPort);
    let mut stats = MinorGcStats::default();
    let mut globals = GlobalRootSet::new();
    let mut remset = RememberedSet::new();

    // SAFETY: Allocating young objects, linking cyclic/shared pointers, and running `collect_minor`.
    unsafe {
        let (y_str, y_dbl, y_fwd, y_cyc, y_mut_cl, y_infix_first, y_infix_unfwd) =
            build_young_test_graph(&mut ds, &mut stats)?;
        let mut ext_raw_block = [
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0)).raw(),
            RuntimeValue::TRUE.raw(),
        ];
        let ext_blk_val =
            RuntimeValue::from_block_ptr((&raw mut ext_raw_block).cast::<u64>().add(1))?;
        let mut hc = y_dbl.raw();
        let mut frame_words = [y_cyc.raw(), y_mut_cl.raw(), 1, 1];
        let maj_holder = exercise_caml_modify_barriers(&ds, &mut remset, &mut major, y_cyc, y_fwd)?;

        let mut c_root_slot = y_str.raw();
        let mut c_frame = CamlRootsBlock {
            next: AbiPtr64::null(),
            ntables: 1,
            nitems: 1,
            tables: [
                AbiPtr64::from_mut_ptr(&raw mut c_root_slot),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
                AbiPtr64::null(),
            ],
        };
        ds.local_roots = AbiPtr64::from_mut_ptr(&raw mut c_frame);
        let mut g_slot = y_dbl.raw();
        let mut gen_slot = y_infix_first.raw();
        globals.register_global(&raw mut g_slot)?;
        globals.register_generational(&raw mut gen_slot)?;

        let f_roots = [FiberStackRoots {
            role: FiberRootRole::Active,
            frames: vec![StackFrameActivation {
                return_pc: 0x4000,
                frame_base: (&raw mut frame_words).cast::<u8>(),
            }],
            handler_closure_slots: vec![&raw mut hc],
        }];
        let y_fwd_imm = try_alloc_young(
            &mut ds,
            Wosize::new(1)?,
            BlockTag::Forward,
            RuntimeValue::TRUE.raw(),
            &mut stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("y_fwd_imm"),
        })?;
        let mut extra_slot = y_fwd.raw();
        let mut extra_fwd_imm = y_fwd_imm.raw();
        let mut extra_infix2 = y_infix_unfwd.raw();
        let mut extra_ext = ext_blk_val.raw();
        let extra_slots = [
            &raw mut extra_slot,
            &raw mut extra_slot,
            &raw mut extra_fwd_imm,
            &raw mut extra_infix2,
            &raw mut extra_ext,
        ];
        let mut bundle = MinorRootBundle {
            frametables: &reg,
            fiber_stacks: &f_roots,
            globals: &globals,
            remembered_set: &mut remset,
            extra_root_slots: &extra_slots,
        };
        collect_minor(&mut ds, &mut major, &mut bundle, &mut stats)?;
        globals.remove_global(&raw mut g_slot);
        globals.remove_generational(&raw mut gen_slot);
        ensure(
            stats.minor_collections == 1
                && !is_young_block(&ds, RuntimeValue::from_raw(c_root_slot))
                && RuntimeValue::from_raw(c_root_slot).string_bytes()? == b"hi"
                && !is_young_block(&ds, maj_holder.read_field(0)?)
                && RuntimeValue::from_raw(gen_slot).read_header()?.tag == BlockTag::Infix
                && RuntimeValue::from_raw(extra_infix2).read_header()?.tag == BlockTag::Infix
                && extra_fwd_imm == RuntimeValue::TRUE.raw()
                && extra_ext == ext_blk_val.raw()
                && remset.is_empty(),
            "Cheney promotion updated all roots, Infix_tag closures & remset",
        )?;
        mem.release_arena(young_arena)
    }
}

/// Counts `Custom_tag` sweeps in `MajorHeap` tests.
static CUSTOM_FIN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Custom finalizer incrementing `CUSTOM_FIN_COUNT`.
///
/// # Arguments
/// * `_v` - Finalized custom block C `value`.
///
/// # Safety
/// Safe atomic increment.
unsafe extern "C" fn bump_custom_fin(_v: i64) {
    let _ = CUSTOM_FIN_COUNT.fetch_add(1, Ordering::SeqCst);
}

/// Exercises `Lazy` lifecycles (`Forward_tag`, cached/uncached exceptions, `Undefined`, `RacyLazy`) on `heap`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Forced `lz_ok` [`RuntimeValue`] (`Forward_tag` -> `42`).
///
/// # Errors
/// Returns [`OlangError`] if any `Lazy` transition fails.
///
/// # Safety
/// `heap` must remain valid throughout the test.
unsafe fn exercise_lazy_lifecycles(
    heap: &mut MajorHeap<HostMemoryPort>,
) -> OlangResult<RuntimeValue> {
    let lz_ok = heap.alloc_lazy(RuntimeValue::from_i64_wrapping(20))?;
    let lz_exn_cached = heap.alloc_lazy(RuntimeValue::UNIT)?;
    let lz_exn_uncached = heap.alloc_lazy(RuntimeValue::UNIT)?;
    let lz_reentrant = heap.alloc_lazy(RuntimeValue::UNIT)?;
    // SAFETY: Exercising `MajorHeap` `Lazy` state transitions.
    unsafe {
        ensure(
            heap.lazy_is_val(RuntimeValue::TRUE)?
                && !heap.lazy_is_val(lz_ok)?
                && heap.force_lazy(
                    DomainId(0),
                    RuntimeValue::TRUE,
                    LazyForceMode::CacheExceptions,
                    |_, _| DomainOutcome::Returned(RuntimeValue::TRUE),
                )? == LazyEvalOutcome::Value(RuntimeValue::TRUE),
            "lazy immediate",
        )?;
        let mut thunk_eval_fn = |_: &mut MajorHeap<HostMemoryPort>, thunk: RuntimeValue| {
            let n = thunk.to_int63().map_or(0, OcamlInt63::raw);
            DomainOutcome::Returned(RuntimeValue::from_i64_wrapping(n.saturating_add(22)))
        };
        let eval_initial: &mut dyn FnMut(
            &mut MajorHeap<HostMemoryPort>,
            RuntimeValue,
        ) -> DomainOutcome = &mut thunk_eval_fn;
        let v_forced = heap.force_lazy(
            DomainId(0),
            lz_ok,
            LazyForceMode::CacheExceptions,
            eval_initial,
        )?;
        let zero_atom_lz = RuntimeValue::atom(BlockTag::Lazy);
        let eval_cached: &mut dyn FnMut(
            &mut MajorHeap<HostMemoryPort>,
            RuntimeValue,
        ) -> DomainOutcome = &mut thunk_eval_fn;
        let forced_again = heap.force_lazy(
            DomainId(0),
            lz_ok,
            LazyForceMode::CacheExceptions,
            eval_cached,
        )?;
        let eval_fault: &mut dyn FnMut(
            &mut MajorHeap<HostMemoryPort>,
            RuntimeValue,
        ) -> DomainOutcome = &mut thunk_eval_fn;
        let atom_force_res = heap.force_lazy(
            DomainId(0),
            zero_atom_lz,
            LazyForceMode::CacheExceptions,
            eval_fault,
        );
        ensure(
            v_forced == LazyEvalOutcome::Value(RuntimeValue::from_i64_wrapping(42))
                && heap.lazy_is_val(lz_ok)?
                && forced_again == v_forced
                && atom_force_res.is_err(),
            "lazy Forward_tag shortcut",
        )?;

        let exn_tag = RuntimeValue::from_i64_wrapping(999);
        let _ = heap.force_lazy(
            DomainId(0),
            lz_exn_cached,
            LazyForceMode::CacheExceptions,
            |_, _| DomainOutcome::Raised(exn_tag),
        )?;
        ensure(
            heap.force_lazy(
                DomainId(0),
                lz_exn_cached,
                LazyForceMode::CacheExceptions,
                |_, _| DomainOutcome::Returned(RuntimeValue::UNIT),
            )? == LazyEvalOutcome::RaisedExn(exn_tag),
            "lazy cached exception",
        )?;

        let _ = heap.force_lazy(
            DomainId(0),
            lz_exn_uncached,
            LazyForceMode::UncachedExceptions,
            |_, _| DomainOutcome::Raised(exn_tag),
        )?;
        ensure(
            heap.force_lazy(
                DomainId(0),
                lz_exn_uncached,
                LazyForceMode::UncachedExceptions,
                |_, _| DomainOutcome::Returned(RuntimeValue::UNIT),
            )? == LazyEvalOutcome::UndefinedFault,
            "lazy force_val PoisonedUndefined",
        )?;

        let _ = heap.claim_lazy(DomainId(0), lz_reentrant)?;
        ensure(
            heap.claim_lazy(DomainId(0), lz_reentrant)? == Ok(LazyEvalOutcome::UndefinedFault)
                && heap.claim_lazy(DomainId(1), lz_reentrant)?
                    == Ok(LazyEvalOutcome::RacyLazyFault)
                && heap.claim_lazy(DomainId(0), zero_atom_lz).is_err(),
            "Lazy.Undefined, RacyLazy, and zero-word Lazy_tag atom",
        )?;
    }
    Ok(lz_ok)
}

/// Runs OCaml 5.5 incremental `Idle`, `SweepOnly`, `Standard`, and `collect_full_major` pacing cycles.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `roots` - Root slot pointers.
///
/// # Errors
/// Returns [`OlangError`] if any pacing transition fails.
///
/// # Safety
/// Every pointer in `roots` must point to a valid `u64` root slot.
unsafe fn exercise_major_pacing_cycles(
    heap: &mut MajorHeap<HostMemoryPort>,
    roots: &[*mut u64],
) -> OlangResult<()> {
    // SAFETY: All `roots` point to valid caller stack slots.
    unsafe {
        // Cycle 2: `collect_full_major` directly from `Idle`!
        let _ = heap.collect_full_major(roots)?;

        // Cycle 3: Start `Marking`, finish `Marking` + sweep in a single `Standard { work_budget: 512 }` slice!
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 512 }, roots)?;
        ensure(
            heap.phase() == MajorGcPhase::Idle,
            "Standard completed mark+sweep",
        )?;

        // Cycle 4: Enter `Sweeping` via `Standard { work_budget: 1 }` loop (`done == work_budget` -> `done < work_budget` is false!),
        // then test `SweepOnly(0)`, `Idle(1)`, `Standard(1)` in `Sweeping`, and exact-count `SweepOnly` finishing `sweep_queue`!
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        while heap.phase() == MajorGcPhase::Marking {
            let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        }
        ensure(heap.phase() == MajorGcPhase::Sweeping, "paused in Sweeping")?;
        ensure(
            heap.major_slice(MajorSliceMode::SweepOnly { work_budget: 0 }, roots)? == 0,
            "SweepOnly budget 0 in Sweeping",
        )?;
        let _ = heap.major_slice(MajorSliceMode::Idle { work_budget: 1 }, roots)?;
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        while heap.phase() == MajorGcPhase::Sweeping {
            let _ = heap.major_slice(MajorSliceMode::SweepOnly { work_budget: 1 }, roots)?;
        }

        // Cycle 5: Pause in `Sweeping` and invoke `collect_full_major` from `Sweeping`!
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        while heap.phase() == MajorGcPhase::Marking {
            let _ = heap.major_slice(MajorSliceMode::Idle { work_budget: 1 }, roots)?;
        }
        let _ = heap.collect_full_major(roots)?;

        // Cycle 6: Start `Marking` (`work_budget = 1`) and invoke `collect_full_major` from `Marking`!
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        let full_stats = heap.collect_full_major(roots)?;
        ensure(
            full_stats.major_collections >= 6,
            "collect_full_major from Marking",
        )
    }
}

/// Validates `Weak`, `Ephemeron`, and `Gc.finalise` error guards and registers test finalizers + closures.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `wid` - Live [`WeakArrayId`].
/// * `e1` - First [`EphemeronId`].
/// * `live_k1` - Rooted key value.
///
/// # Returns
/// Tuple `(fin_first, infix_ref)`.
///
/// # Errors
/// Returns [`OlangError`] if any validation or allocation check fails.
///
/// # Safety
/// `heap` and `live_k1` must remain valid.
unsafe fn setup_finalisers_and_closures(
    heap: &mut MajorHeap<HostMemoryPort>,
    wid: WeakArrayId,
    e1: EphemeronId,
    live_k1: RuntimeValue,
) -> OlangResult<(RuntimeValue, RuntimeValue)> {
    // SAFETY: Exercising `Weak`/`Ephemeron` error guards and initializing major closures.
    unsafe {
        ensure(
            heap.force_lazy(
                DomainId(0),
                live_k1,
                LazyForceMode::CacheExceptions,
                |_, _| DomainOutcome::Returned(RuntimeValue::UNIT),
            )? == LazyEvalOutcome::Value(live_k1),
            "force_lazy on non-Lazy block",
        )?;
        ensure(
            heap.weak_check(wid, 0)?
                && !heap.weak_check(wid, 2)?
                && heap.weak_set(WeakArrayId(999), 0, None).is_err()
                && heap.weak_set(wid, 9, None).is_err()
                && heap.weak_get(WeakArrayId(999), 0).is_err()
                && heap.weak_get(wid, 9).is_err()
                && heap.weak_check(WeakArrayId(999), 0).is_err()
                && heap.weak_check(wid, 9).is_err(),
            "Weak validation",
        )?;
        ensure(
            heap.ephemeron_set_key(EphemeronId(999), 0, None).is_err()
                && heap.ephemeron_set_key(e1, 9, None).is_err()
                && heap.ephemeron_get_key(EphemeronId(999), 0).is_err()
                && heap.ephemeron_get_key(e1, 9).is_err()
                && heap.ephemeron_set_data(EphemeronId(999), None).is_err()
                && heap.ephemeron_get_data(EphemeronId(999)).is_err(),
            "Ephemeron validation",
        )?;
        ensure(
            heap.register_finalise(FinalizerCallbackId(1), RuntimeValue::UNIT)
                .is_err()
                && heap
                    .register_finalise_last(FinalizerCallbackId(2), RuntimeValue::UNIT)
                    .is_err(),
            "finalise rejects immediates",
        )?;
        let fin_first = heap.alloc_string(b"resurrect_me")?;
        let fin_last = heap.alloc_string(b"last_pass")?;
        heap.register_finalise(FinalizerCallbackId(10), fin_first)?;
        heap.register_finalise(FinalizerCallbackId(11), live_k1)?;
        heap.register_finalise_last(FinalizerCallbackId(20), fin_last)?;
        heap.register_finalise_last(FinalizerCallbackId(21), live_k1)?;

        let simple_cl = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        simple_cl.as_block_ptr()?.write(0x0500);
        simple_cl.as_block_ptr()?.add(1).write(live_k1.raw());

        let mut_cl = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 0, None)?;
        let mp = mut_cl.as_block_ptr()?;
        mp.write(0x1000);
        mp.add(1).write(simple_cl.raw());
        mp.add(2)
            .write(GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw());
        mp.add(3).write(0x2000);
        mp.add(4).write(live_k1.raw());
        let infix_ref = RuntimeValue::from_block_ptr(mp.add(3))?;
        Ok((fin_first, infix_ref))
    }
}

/// Exercises `Marking`-phase `Lazy`/`Weak`/`Ephemeron` read & write barriers and finishes Cycle 1.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `roots` - Root slot pointers.
/// * `wid` - Live [`WeakArrayId`].
/// * `ephem_ids` - `(e1, e_special, e_nodata)` handles.
/// * `live_k1` - Rooted key value.
///
/// # Errors
/// Returns [`OlangError`] if any barrier or pacing slice fails.
///
/// # Safety
/// `heap` and `roots` must be valid.
unsafe fn exercise_marking_barriers_and_first_sweep(
    heap: &mut MajorHeap<HostMemoryPort>,
    roots: &[*mut u64],
    wid: WeakArrayId,
    ephem_ids: (EphemeronId, EphemeronId, EphemeronId),
    live_k1: RuntimeValue,
) -> OlangResult<()> {
    let (e1, e_special, e_nodata) = ephem_ids;
    // SAFETY: Exercising read/write barriers during `Marking` and advancing into `Idle`.
    unsafe {
        ensure(
            heap.major_slice(MajorSliceMode::SweepOnly { work_budget: 10 }, roots)? == 0
                && heap.major_slice(MajorSliceMode::Idle { work_budget: 10 }, roots)? == 0
                && heap.major_slice(MajorSliceMode::Standard { work_budget: 0 }, roots)? == 0,
            "SweepOnly/Idle no-op when Idle",
        )?;
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;
        ensure(heap.phase() == MajorGcPhase::Marking, "entered Marking")?;
        ensure(
            heap.major_slice(MajorSliceMode::Idle { work_budget: 0 }, roots)? == 0,
            "Idle budget 0",
        )?;
        let _ = heap.major_slice(MajorSliceMode::Idle { work_budget: 1 }, roots)?;
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, roots)?;

        let lz_mark_ok = heap.alloc_lazy(RuntimeValue::UNIT)?;
        let lz_mark_exn = heap.alloc_lazy(RuntimeValue::UNIT)?;
        let _ = heap.force_lazy(
            DomainId(0),
            lz_mark_ok,
            LazyForceMode::CacheExceptions,
            |_, _| DomainOutcome::Returned(live_k1),
        )?;
        let _ = heap.force_lazy(
            DomainId(0),
            lz_mark_exn,
            LazyForceMode::CacheExceptions,
            |_, _| DomainOutcome::Raised(live_k1),
        )?;
        let _ = heap.weak_get(wid, 0)?;
        let _ = heap.weak_get(wid, 2)?;
        heap.weak_set(wid, 2, Some(live_k1))?;
        heap.weak_set(wid, 2, None)?;
        let _ = heap.ephemeron_get_key(e1, 0)?;
        let _ = heap.ephemeron_get_key(e_special, 3)?;
        heap.ephemeron_set_key(e_special, 3, Some(live_k1))?;
        heap.ephemeron_set_key(e_special, 3, None)?;
        let _ = heap.ephemeron_get_data(e1)?;
        let _ = heap.ephemeron_get_data(e_nodata)?;
        heap.ephemeron_set_data(e_nodata, Some(live_k1))?;
        heap.ephemeron_set_data(e_nodata, None)?;

        let lz_key_fwd = heap.alloc_lazy(RuntimeValue::UNIT)?;
        let _ = heap.force_lazy(
            DomainId(0),
            lz_key_fwd,
            LazyForceMode::CacheExceptions,
            |_, _| DomainOutcome::Returned(RuntimeValue::from_i64_wrapping(7)),
        )?;
        heap.ephemeron_set_key(e_special, 1, Some(lz_key_fwd))?;

        let _ = heap.major_slice(MajorSliceMode::Idle { work_budget: 64 }, roots)?;
        let _ = heap.major_slice(MajorSliceMode::SweepOnly { work_budget: 256 }, roots)?;
        ensure(
            heap.phase() == MajorGcPhase::Idle,
            "completed via Idle + SweepOnly",
        )
    }
}

/// Creates the 3-hop chained `(e1, e2, e3, e_dead)` ephemeron graph on `heap`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `vals` - `(live_k1, chain_k2, chain_k3, dead_val)`.
///
/// # Returns
/// `[(e1, e1_owner), (e2, e2_owner), (e3, e3_owner)]`.
///
/// # Errors
/// Returns [`OlangError`] if ephemeron creation or key/data wiring fails.
fn create_chained_ephemerons(
    heap: &mut MajorHeap<HostMemoryPort>,
    vals: (RuntimeValue, RuntimeValue, RuntimeValue, RuntimeValue),
) -> OlangResult<[(EphemeronId, RuntimeValue); 3]> {
    let (live_k1, chain_k2, chain_k3, dead_val) = vals;
    let e1_pair = heap.ephemeron_create(1)?;
    let e2_pair = heap.ephemeron_create(2)?;
    let e3_pair = heap.ephemeron_create(1)?;
    let (e_dead, _e_dead_owner) = heap.ephemeron_create(1)?;
    heap.ephemeron_set_data(e_dead, Some(dead_val))?;
    heap.ephemeron_set_key(e1_pair.0, 0, Some(live_k1))?;
    heap.ephemeron_set_data(e1_pair.0, Some(chain_k2))?;
    heap.ephemeron_set_key(e2_pair.0, 0, Some(live_k1))?;
    heap.ephemeron_set_key(e2_pair.0, 1, Some(chain_k2))?;
    heap.ephemeron_set_data(e2_pair.0, Some(chain_k3))?;
    heap.ephemeron_set_key(e3_pair.0, 0, Some(dead_val))?;
    heap.ephemeron_set_data(e3_pair.0, Some(dead_val))?;
    Ok([e1_pair, e2_pair, e3_pair])
}

/// Exercises `MajorHeap` pacing, `Lazy`, `Weak`, chained `Ephemeron` fixed-point marking, and finalisers.
///
/// # Errors
/// Returns [`OlangError`] if any major GC invariant or pacing slice fails.
#[test]
fn major_gc_pacing_lazy_weak_ephemeron_chains_and_finalisers() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let _ = heap.memory_port();
    ensure(heap.stats().major_collections == 0, "initial stats")?;
    ensure(
        heap.alloc_shr(Wosize::new(0)?, BlockTag::Structured(0), 0, None)?
            == RuntimeValue::atom(BlockTag::Structured(0)),
        "major zero atom",
    )?;
    let _large = heap.alloc_shr(
        Wosize::new(40)?,
        BlockTag::Structured(0),
        RuntimeValue::UNIT.raw(),
        None,
    )?;
    let _cust = heap.alloc_shr(Wosize::new(2)?, BlockTag::Custom, 0, Some(bump_custom_fin))?;

    // SAFETY: Exercising `MajorHeap` `Lazy`, `Weak`, `Ephemeron`, finalizer, and slice APIs.
    unsafe {
        let lz_ok = exercise_lazy_lifecycles(&mut heap)?;
        let (wid, w_owner) = heap.weak_create(3)?;
        let (_wid_dead, _w_dead_owner) = heap.weak_create(1)?;
        let live_k1 = heap.alloc_string(b"k1")?;
        let chain_k2 = heap.alloc_string(b"k2")?;
        let chain_k3 = heap.alloc_string(b"k3")?;
        let dead_val = heap.alloc_string(b"dead")?;
        heap.weak_set(wid, 0, Some(live_k1))?;
        heap.weak_set(wid, 1, Some(dead_val))?;
        heap.weak_set(wid, 2, None)?;
        let [(e1, e1_owner), (e2, e2_owner), (e3, e3_owner)] =
            create_chained_ephemerons(&mut heap, (live_k1, chain_k2, chain_k3, dead_val))?;

        let (fin_first, infix_ref) = setup_finalisers_and_closures(&mut heap, wid, e1, live_k1)?;

        // Ephemeron `e_special` exercising immediate, `Forward->immediate`, `Infix_tag`, and `None` keys with `data = None`,
        // plus `e_unmanaged` with an unmanaged stack block key!
        let mut ext_stack_blk = [
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0)).raw(),
            RuntimeValue::TRUE.raw(),
        ];
        let ext_rv = RuntimeValue::from_block_ptr((&raw mut ext_stack_blk).cast::<u64>().add(1))?;
        let (e_special, e_spec_owner) = heap.ephemeron_create(4)?;
        heap.ephemeron_set_key(e_special, 0, Some(RuntimeValue::TRUE))?;
        heap.ephemeron_set_key(e_special, 1, Some(lz_ok))?;
        heap.ephemeron_set_key(e_special, 2, Some(infix_ref))?;
        heap.ephemeron_set_key(e_special, 3, None)?;
        heap.ephemeron_set_data(e_special, Some(live_k1))?;
        let (e_nodata, e_nodata_owner) = heap.ephemeron_create(1)?;
        heap.ephemeron_set_key(e_nodata, 0, Some(RuntimeValue::TRUE))?;
        heap.ephemeron_set_data(e_nodata, None)?;
        ensure(
            heap.ephemeron_get_key(e_special, 0)? == Some(RuntimeValue::TRUE),
            "ephemeron_get_key while Idle",
        )?;

        let (e_unmg, e_unmg_owner) = heap.ephemeron_create(1)?;
        heap.ephemeron_set_key(e_unmg, 0, Some(ext_rv))?;
        heap.ephemeron_set_data(e_unmg, Some(live_k1))?;

        // OCaml 5.5 pacing slices:
        let mut root_vals = [
            w_owner.raw(),
            live_k1.raw(),
            e1_owner.raw(),
            e2_owner.raw(),
            e3_owner.raw(),
            e_spec_owner.raw(),
            e_nodata_owner.raw(),
            e_unmg_owner.raw(),
            infix_ref.raw(),
            lz_ok.raw(),
            ext_rv.raw(),
        ];
        let roots: Vec<*mut u64> = root_vals.iter_mut().map(ptr::from_mut).collect();
        exercise_marking_barriers_and_first_sweep(
            &mut heap,
            &roots,
            wid,
            (e1, e_special, e_nodata),
            live_k1,
        )?;
        ensure(
            heap.weak_get(wid, 0)? == Some(live_k1)
                && heap.weak_get(wid, 1)?.is_none()
                && heap.ephemeron_get_data(e2)? == Some(chain_k3)
                && heap.ephemeron_get_data(e3)?.is_none()
                && heap.ephemeron_get_data(e_unmg)? == Some(live_k1)
                && CUSTOM_FIN_COUNT.load(Ordering::SeqCst) >= 1
                && root_vals.get(9).copied() == Some(RuntimeValue::from_i64_wrapping(42).raw()),
            "post-sweep weak, ephemeron, custom, and forward invariants",
        )?;
        ensure(
            heap.pop_runnable_finalizer()
                == Some(RunnableFinalizer::FirstPass {
                    callback: FinalizerCallbackId(10),
                    target: fin_first,
                })
                && heap.pop_runnable_finalizer()
                    == Some(RunnableFinalizer::LastPass {
                        callback: FinalizerCallbackId(20),
                    })
                && heap.pop_runnable_finalizer().is_none(),
            "FIFO FirstPass before LastPass finalisers",
        )?;
        exercise_major_pacing_cycles(&mut heap, &roots)
    }
}

/// Clones `val` explicitly to cover derived `Clone` implementations.
///
/// # Arguments
/// * `val` - Value reference to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_gc_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Exercises `PoolSizeClass`, `SlabSlotState`, `SlabMarkBitmap`, `SlabHeader`, `LargeBlockEntry`,
/// and `DomainMajorSlabCache` primitives and derived traits at 100% branch coverage.
///
/// # Errors
/// Returns [`OlangError`] if any slab primitive check fails.
#[test]
fn bibop_slab_primitives_and_bitmap_boundaries() -> OlangResult<()> {
    use olang_rt::gc_major::{
        DomainMajorSlabCache, LargeBlockEntry, LargeBlockList, MarkColor, NUM_POOL_SIZE_CLASSES,
        PoolSizeClass, SLAB_HEADER_WORDS, SLAB_SIZE_BYTES, SlabHeader, SlabMarkBitmap,
        SlabSlotState,
    };
    use std::collections::{BTreeSet, HashSet};

    ensure(
        size_of::<SlabHeader>() == SLAB_HEADER_WORDS.saturating_mul(8)
            && PoolSizeClass::from_wosize(0).is_none()
            && PoolSizeClass::from_wosize(129).is_none(),
        "SlabHeader layout & PoolSizeClass bounds 0 and >128",
    )?;
    let mut cls_btree = BTreeSet::new();
    let mut cls_hash = HashSet::new();
    for wo in 1..=128 {
        let cls = PoolSizeClass::from_wosize(wo).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("missing PoolSizeClass"),
        })?;
        let _ = cls_btree.insert(clone_gc_val(&cls));
        let _ = cls_hash.insert(cls);
        ensure(
            cls.slot_wosize() >= wo
                && cls.stride_words() == cls.slot_wosize().saturating_add(1)
                && cls.slots_per_slab() >= 30,
            "PoolSizeClass geometry",
        )?;
    }
    ensure(
        cls_btree.len() == NUM_POOL_SIZE_CLASSES
            && cls_hash.len() == NUM_POOL_SIZE_CLASSES
            && PoolSizeClass::from_index(NUM_POOL_SIZE_CLASSES).is_none(),
        "22 distinct size classes",
    )?;

    for (bits, state) in [
        (0_u64, SlabSlotState::Free),
        (1, SlabSlotState::White),
        (2, SlabSlotState::Gray),
        (3, SlabSlotState::Black),
    ] {
        ensure(
            SlabSlotState::from_bits(bits) == clone_gc_val(&state) && state.to_bits() == bits,
            "SlabSlotState roundtrip",
        )?;
    }

    let mut bm = SlabMarkBitmap::zeroed();
    bm.set(2048, SlabSlotState::Black);
    ensure(
        bm.get(2048) == SlabSlotState::Free && bm.occupied_even_bits(64) == 0,
        "SlabMarkBitmap OOB guards",
    )?;
    bm.set(3, SlabSlotState::White);
    ensure(
        bm.shade_white_to_gray(3) && !bm.shade_white_to_gray(3),
        "shade_white_to_gray transition",
    )?;
    let bm_copy = clone_gc_val(&bm);
    let cache_def = DomainMajorSlabCache::default();
    let llist = LargeBlockList::default();
    ensure(
        !format!("{cls_btree:?}{bm_copy:?}{cache_def:?}{llist:?}").is_empty(),
        "Debug formatting on slab types",
    )?;

    let mem = SimulatedMemoryPort::new();
    let reg = mem.allocate_arena(SLAB_SIZE_BYTES, SLAB_SIZE_BYTES)?;
    let lentry = LargeBlockEntry {
        color: MarkColor::White,
        wosize_words: 150,
        region: reg,
        custom_finalize: None,
    };
    let lentry_c = clone_gc_val(&lentry);
    ensure(!format!("{lentry_c:?}").is_empty(), "LargeBlockEntry Debug")?;
    verify_slab_header_exhaustion_and_freelist(&mem, reg)
}

/// Verifies `SlabHeader` initialization, slot address validation, bump exhaustion, and freelist reuse.
///
/// # Arguments
/// * `mem` - Backing [`SimulatedMemoryPort`].
/// * `reg` - `32 KiB`-aligned simulated [`ArenaRegion`].
///
/// # Errors
/// Returns [`OlangError`] if any `SlabHeader` invariant fails.
fn verify_slab_header_exhaustion_and_freelist(
    mem: &SimulatedMemoryPort,
    reg: ArenaRegion,
) -> OlangResult<()> {
    use olang_rt::gc_major::{PoolSizeClass, SLAB_HEADER_WORDS, SlabHeader, SlabSlotState};

    let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls128"),
    })?;
    // SAFETY: `reg` is a valid `32 KiB`-aligned simulated slab arena.
    unsafe {
        let hdr_ptr = SlabHeader::init_in_region(reg, cls128);
        let base_addr = usize::try_from((*hdr_ptr).slab_base_addr).unwrap_or(0);
        let f0_ofs = SLAB_HEADER_WORDS.saturating_add(1).saturating_mul(8);
        let oob_slot_ofs = SLAB_HEADER_WORDS
            .saturating_add(1)
            .saturating_add(usize::from(cls128.slots_per_slab()).saturating_mul(129))
            .saturating_mul(8);
        ensure(
            (*hdr_ptr)
                .resolve_live_slot(base_addr.saturating_sub(8))
                .is_none()
                && (*hdr_ptr)
                    .resolve_live_slot(base_addr.saturating_add(3))
                    .is_none()
                && (*hdr_ptr)
                    .resolve_live_slot(base_addr.saturating_add(16))
                    .is_none()
                && (*hdr_ptr)
                    .resolve_live_slot(base_addr.saturating_add(f0_ofs))
                    .is_none()
                && (*hdr_ptr)
                    .resolve_live_slot(base_addr.saturating_add(f0_ofs.saturating_add(8)))
                    .is_none()
                && (*hdr_ptr)
                    .resolve_live_slot(base_addr.saturating_add(oob_slot_ofs))
                    .is_none(),
            "SlabHeader::resolve_live_slot rejection guards",
        )?;
        let mut count = 0_u16;
        while let Some(sptr) = (*hdr_ptr).try_alloc_slot(SlabSlotState::White) {
            let hdr_w = GcHeaderWord::encode(Wosize::new(128)?, GcColor::Zero, BlockTag::String);
            let _ = RuntimeValue::init_block_at(sptr, hdr_w, 0)?;
            count = count.saturating_add(1);
        }
        ensure(
            count == cls128.slots_per_slab()
                && !(*hdr_ptr).has_free_space()
                && (*hdr_ptr).try_alloc_slot(SlabSlotState::White).is_none()
                && (*hdr_ptr).resolve_live_slot(base_addr.saturating_add(f0_ofs)) == Some(0)
                && !format!("{:?}", *hdr_ptr).is_empty(),
            "SlabHeader bump exhaustion",
        )?;
        let _ = (*hdr_ptr).recycle_swept_slot(0);
        ensure(
            (*hdr_ptr).try_alloc_slot(SlabSlotState::White).is_some(),
            "SlabHeader freelist reuse",
        )?;
        mem.release_arena(reg)
    }
}

/// Exercises `MajorHeap<SimulatedMemoryPort>` slab exhaustion, empty-slab unmapping, gap lookup,
/// `LargeBlockList` (`> 128` words), `should_trigger_auto_major`, and `DomainMajorSlabCache` lifecycles.
///
/// # Errors
/// Returns [`OlangError`] if any `BiBOP` collector or `SimulatedMemoryPort` invariant fails.
#[test]
fn bibop_slab_exhaustion_reclamation_large_blocks_and_domain_cache() -> OlangResult<()> {
    use olang_rt::gc_major::{DomainMajorSlabCache, PoolSizeClass};

    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    let mut cache = DomainMajorSlabCache::new();
    let wo128 = Wosize::new(128)?;
    let wo140 = Wosize::new(140)?;
    let wo1 = Wosize::new(1)?;

    // 1. Domain cache miss on `> 128` words and unclaimed class, then claim + local fast hits + exhaustion:
    // SAFETY: `heap.phase() == Idle` on single test thread.
    unsafe {
        ensure(
            cache
                .try_alloc_local_fast(wo140, BlockTag::String, 0)?
                .is_none()
                && cache
                    .try_alloc_local_fast(wo128, BlockTag::String, 0)?
                    .is_none(),
            "DomainMajorSlabCache miss on >128 and unclaimed",
        )?;
    }
    let first_128 = heap.alloc_shr_with_domain_cache(&mut cache, wo128, BlockTag::String, 0)?;
    let second_128 = heap.alloc_shr_with_domain_cache(&mut cache, wo128, BlockTag::String, 0)?;
    let _large_via_cache =
        heap.alloc_shr_with_domain_cache(&mut cache, wo140, BlockTag::String, 0)?;
    ensure(
        heap.contains_block(first_128) && heap.contains_block(second_128) && heap.slab_count() == 1,
        "DomainMajorSlabCache claimed and hit locally",
    )?;
    // Fill the 1st claimed 128-word slab to exact capacity (`31` slots) and call `release_domain_slabs`
    // while `has_free_space() == false`, then claim a 2nd slab!
    let cls128 = PoolSizeClass::from_wosize(128).ok_or_else(|| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("cls128"),
    })?;
    let rem_to_fill = usize::from(cls128.slots_per_slab()).saturating_sub(2);
    for _ in 0..rem_to_fill {
        let _ = heap.alloc_shr_with_domain_cache(&mut cache, wo128, BlockTag::String, 0)?;
    }
    heap.release_domain_slabs(&mut cache);
    // Exhaust another claimed slab so `claim_and_alloc_slot_for_domain` runs with `prev_claimed = Some(full_slab)`:
    for _ in 0..=usize::from(cls128.slots_per_slab()) {
        let _ = heap.alloc_shr_with_domain_cache(&mut cache, wo128, BlockTag::String, 0)?;
    }
    ensure(
        heap.slab_count() >= 3,
        "exhausted domain slab claimed fresh slab",
    )?;

    // Release partial slab back to `partial_slabs`, then re-claim it via `claim_and_alloc_slot_for_domain`
    // (`prev_claimed` partial + `partial_slabs` hit!):
    heap.release_domain_slabs(&mut cache);
    let (reclaimed_base, raw_slot) = heap.claim_and_alloc_slot_for_domain(cls128, None)?;
    // SAFETY: Initializing claimed slot header so sweep sees valid `wosize`.
    let _ = unsafe {
        RuntimeValue::init_block_at(
            raw_slot,
            GcHeaderWord::encode(wo128, GcColor::Zero, BlockTag::String),
            0,
        )?
    };
    heap.record_domain_local_alloc(128, 1);
    let (third_base, raw_slot2) =
        heap.claim_and_alloc_slot_for_domain(cls128, Some(reclaimed_base))?;
    // SAFETY: Initializing claimed slot header.
    let _ = unsafe {
        RuntimeValue::init_block_at(
            raw_slot2,
            GcHeaderWord::encode(wo128, GcColor::Zero, BlockTag::String),
            0,
        )?
    };
    heap.record_domain_local_alloc(128, 1);
    let _ = cache.install_claimed_slab(cls128, third_base);
    let _ = heap.alloc_shr_with_domain_cache(&mut cache, wo1, BlockTag::Structured(0), 1)?;
    heap.release_domain_slabs(&mut cache);

    // 2. Shared `alloc_shr`: build 1 completely rooted full slab (`has_space == false` on sweep) +
    // 1 full slab with 1 rooted survivor (`!plist.contains` == `true` on sweep) + 1 claimed empty-survivor slab:
    let _ = unsafe { heap.collect_full_major(&[])? };
    let mut full_slab_roots = Vec::new();
    for _ in 0..cls128.slots_per_slab() {
        full_slab_roots.push(heap.alloc_shr(wo128, BlockTag::String, 0, None)?.raw());
    }
    let one_survivor_in_full = heap.alloc_shr(wo128, BlockTag::String, 0, None)?.raw();
    for _ in 1..cls128.slots_per_slab() {
        let _ = heap.alloc_shr(wo128, BlockTag::String, 0, None)?;
    }
    full_slab_roots.push(one_survivor_in_full);
    let mut held_cache = DomainMajorSlabCache::new();
    let _unrooted_in_claimed =
        heap.alloc_shr_with_domain_cache(&mut held_cache, wo1, BlockTag::String, 0)?;
    let root_ptrs: Vec<*mut u64> = full_slab_roots.iter_mut().map(ptr::from_mut).collect();
    // SAFETY: `root_ptrs` point into `full_slab_roots`.
    let _ = unsafe { heap.collect_full_major(&root_ptrs)? };
    heap.release_domain_slabs(&mut held_cache);
    let _ = heap.take_dirty_direct_shr_blocks();

    exercise_large_blocks_and_empty_slab_unmapping(&mut heap)
}

/// Exercises `LargeBlockList` (`> 128` words) marking/sweeping, gap address rejection,
/// `should_trigger_auto_major`, and full empty-slab unmapping back to `0` slabs.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_large_blocks_and_empty_slab_unmapping(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
) -> OlangResult<()> {
    let wo140 = Wosize::new(140)?;
    let live_large = heap.alloc_shr(
        wo140,
        BlockTag::Structured(0),
        RuntimeValue::UNIT.raw(),
        None,
    )?;
    let dead_large_plain = heap.alloc_shr(wo140, BlockTag::String, 0, None)?;
    let _dead_large_cust = heap.alloc_shr(wo140, BlockTag::Custom, 0, Some(bump_custom_fin))?;
    let (wid_lg, w_lg_owner) = heap.weak_create(2)?;
    heap.weak_set(wid_lg, 0, Some(live_large))?;
    heap.weak_set(wid_lg, 1, Some(dead_large_plain))?;
    let addrs = heap.live_block_addresses();
    ensure(
        addrs.contains(&live_large.raw())
            && !heap.should_trigger_auto_major(120)
            && !heap.should_trigger_auto_major(usize::MAX),
        "live_block_addresses & should_trigger_auto_major below threshold",
    )?;

    // Allocate `> 600,000` words so `should_trigger_auto_major(120)` becomes `true`!
    let _huge_tmp = heap.alloc_shr(Wosize::new(600_000)?, BlockTag::String, 0, None)?;
    ensure(
        heap.should_trigger_auto_major(120),
        "should_trigger_auto_major fires above growth threshold",
    )?;

    // Start `Marking`, check `should_trigger_auto_major` returns `false` while `phase != Idle`,
    // shade `live_large` twice, step `Sweeping` 1 block at a time across `sweep_large_entries`,
    // then finish keeping ONLY `live_large`!
    let mut cache_mark = olang_rt::gc_major::DomainMajorSlabCache::new();
    let mut root_vals = [live_large.raw(), w_lg_owner.raw()];
    let roots: Vec<*mut u64> = root_vals.iter_mut().map(ptr::from_mut).collect();
    // SAFETY: Single-threaded simulated `MajorHeap` test.
    unsafe {
        let _ = heap.major_slice(MajorSliceMode::Standard { work_budget: 1 }, &roots)?;
        ensure(
            !heap.should_trigger_auto_major(120),
            "should_trigger_auto_major false while Marking",
        )?;
        heap.shade_value(live_large)?;
        heap.shade_value(live_large)?;
        let _born_black_large = heap.alloc_shr(wo140, BlockTag::String, 0, None)?;
        let _mark_fallback = heap.alloc_shr_with_domain_cache(
            &mut cache_mark,
            Wosize::new(2)?,
            BlockTag::String,
            0,
        )?;
        while heap.phase() == MajorGcPhase::Marking {
            let _ = heap.major_slice(MajorSliceMode::Idle { work_budget: 1 }, &roots)?;
        }
        while heap.phase() == MajorGcPhase::Sweeping {
            let _ = heap.major_slice(MajorSliceMode::SweepOnly { work_budget: 1 }, &roots)?;
        }
        heap.release_domain_slabs(&mut cache_mark);
        let mut only_large = live_large.raw();
        let stats = heap.collect_full_major(&[ptr::from_mut(&mut only_large)])?;
        ensure(
            stats.live_blocks == 1
                && heap.slab_count() == 0
                && heap.contains_block(live_large)
                && !heap.has_block_raw(0x1000_0000),
            "100% of empty 32 KiB BiBOP slabs unmapped while live_large survived",
        )?;

        // Allocate 2 slabs with non-contiguous simulated addresses to exercise gap rejection in `lookup_slab_slot`,
        // then drop all roots so `collect_full_major` sweeps `live_large` too!
        let keep_a = heap.alloc_shr(Wosize::new(2)?, BlockTag::String, 0, None)?;
        let spacer = heap.memory_port().allocate_arena(65_536, 4096)?;
        let keep_b = heap.alloc_shr(Wosize::new(4)?, BlockTag::String, 0, None)?;
        let lo_addr = keep_a.raw().min(keep_b.raw());
        let hi_addr = keep_a.raw().max(keep_b.raw());
        if hi_addr.saturating_sub(lo_addr) > 65_536 {
            let mid_gap = lo_addr.saturating_add(32_768);
            let _ = heap.has_block_raw(mid_gap);
        }
        mem_release_with_empty_sweep(heap, spacer)
    }
}

/// Releases `spacer` and sweeps `heap` with zero roots, verifying `0` live blocks and `0` active arenas.
///
/// # Arguments
/// * `heap` - Simulated [`MajorHeap`].
/// * `spacer` - Temporary spacer [`ArenaRegion`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
///
/// # Safety
/// Caller must hold no remaining references to blocks inside `heap` or `spacer`.
unsafe fn mem_release_with_empty_sweep(
    heap: &mut MajorHeap<SimulatedMemoryPort>,
    spacer: ArenaRegion,
) -> OlangResult<()> {
    // SAFETY: Releasing spacer and running rootless full major GC.
    unsafe {
        heap.memory_port().release_arena(spacer)?;
        let final_stats = heap.collect_full_major(&[])?;
        ensure(
            final_stats.live_blocks == 0
                && heap.slab_count() == 0
                && heap.memory_port().active_region_count() == 0,
            "all slabs and large blocks reclaimed cleanly",
        )?;
        // Leave 1 slab block and 1 large block (> 128 words) live when `heap` drops to cover `Drop`:
        let _drop_small = heap.alloc_shr(Wosize::new(1)?, BlockTag::String, 0, None)?;
        let _drop_large = heap.alloc_shr(Wosize::new(140)?, BlockTag::String, 0, None)?;
        Ok(())
    }
}

/// Covers [`FiberStackRoots::collect_root_slots`] filtering `FramePointer` locations alongside
/// `StackPointer` locations and [`olang_rt::gc_slab::DomainMajorSlabCache::try_alloc_local_fast`]
/// across unrolled `wosize == 1`, `2`, `3`, and `>= 4` sizes.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn compact_frametable_fiber_roots_and_unrolled_slab_fast_alloc() -> OlangResult<()> {
    use olang_rt::frametable::{CallSiteRecord, GcRelocationPair, StackMapLocation, StackSlotBase};
    use olang_rt::gc_slab::DomainMajorSlabCache;

    let mut reg = FrametableRegistry::new();
    let rec = CallSiteRecord {
        patchpoint_id: 1,
        function_addr: 0x3000,
        return_pc: 0x3010,
        frame_size_bytes: 32,
        calling_conv: 0,
        flags: 0,
        relocations: vec![
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 0,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::StackPointer,
                    byte_offset: 0,
                    byte_size: 8,
                },
            },
            GcRelocationPair {
                base: StackMapLocation::Indirect {
                    base: StackSlotBase::FramePointer,
                    byte_offset: -8,
                    byte_size: 8,
                },
                derived: StackMapLocation::Indirect {
                    base: StackSlotBase::FramePointer,
                    byte_offset: -8,
                    byte_size: 8,
                },
            },
        ],
        callee_saved_live_outs: Vec::new(),
    };
    reg.register_call_site_record(&rec);

    let mut stack_word: u64 = 1;
    let fib = FiberStackRoots {
        role: FiberRootRole::Active,
        frames: vec![StackFrameActivation {
            return_pc: 0x3010,
            frame_base: ptr::from_mut(&mut stack_word).cast::<u8>(),
        }],
        handler_closure_slots: Vec::new(),
    };
    let mut collected = Vec::new();
    // SAFETY: `stack_word` is live and 8-byte aligned on this stack frame.
    unsafe { fib.collect_root_slots(&reg, &mut collected)? };
    ensure(
        collected.len() == 1,
        "FiberStackRoots collects SP slot and skips FP slot",
    )?;

    let mut heap = MajorHeap::new(SimulatedMemoryPort::new());
    heap.memory_port().inject_fail_after(0);
    ensure(
        heap.alloc_shr(Wosize::new(1)?, BlockTag::Structured(0), 1, None)
            .is_err(),
        "MajorHeap::allocate_fresh_slab OOM propagated",
    )?;
    let mut cache = DomainMajorSlabCache::new();
    for words in [1_u64, 2, 3, 4] {
        let ws = Wosize::new(words)?;
        let _claim =
            heap.alloc_shr_with_domain_cache(&mut cache, ws, BlockTag::Structured(0), 1)?;
        // SAFETY: `heap` is idle; `cache` now owns a claimed slab for `ws`.
        let fast = unsafe { cache.try_alloc_local_fast(ws, BlockTag::Structured(0), 1)? };
        ensure(fast.is_some(), "unrolled try_alloc_local_fast hit")?;
    }
    ensure(
        !heap.has_block_raw(u64::MAX - 1),
        "SimulatedMemoryPort lookup_slab_slot above max_slab_end",
    )?;
    heap.release_domain_slabs(&mut cache);
    Ok(())
}

/// Verifies 0-word young blocks (`hdr.wosize_words == 0`) evacuate to `RuntimeValue::atom` without
/// writing a forwarding pointer into the adjacent young block's header.
///
/// # Errors
/// Returns [`OlangError`] on unexpected minor GC failure.
#[test]
fn zero_word_young_block_evacuates_to_atom_without_clobbering_neighbor() -> OlangResult<()> {
    let z_arena = HostMemoryPort.allocate_arena(4096, 16)?;
    let mut z_dom = CamlDomainState::from_minor_arena(DomainId(9), z_arena);
    let mut z_heap = MajorHeap::new(HostMemoryPort);
    let mut z_stats = MinorGcStats::default();
    // SAFETY: `z_dom` owns `z_arena`; bumping 1-word block then 0-word block header downward in `[young_start, young_end)`.
    let (mut y_neighbor_raw, mut y_zero_raw) = unsafe {
        let one_rv = try_alloc_young(
            &mut z_dom,
            Wosize::new(1)?,
            BlockTag::Structured(0),
            RuntimeValue::from_i64_wrapping(77).raw(),
            &mut z_stats,
        )?
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("1-word young alloc failed"),
        })?;
        let zero_hdr_ptr = z_dom.young_ptr.as_mut_ptr().sub(1);
        z_dom.young_ptr = AbiPtr64::from_mut_ptr(zero_hdr_ptr);
        let zero_hdr =
            GcHeaderWord::encode(Wosize::new(0)?, GcColor::Zero, BlockTag::Structured(0));
        zero_hdr_ptr.write(zero_hdr.raw());
        let zero_rv = RuntimeValue::from_block_ptr(zero_hdr_ptr.add(1))?;
        (one_rv.raw(), zero_rv.raw())
    };
    let z_ft = FrametableRegistry::new();
    let z_globals = GlobalRootSet::new();
    let mut z_rem = RememberedSet::new();
    let z_extra = [&raw mut y_zero_raw, &raw mut y_neighbor_raw];
    let mut z_bundle = MinorRootBundle {
        frametables: &z_ft,
        fiber_stacks: &[],
        globals: &z_globals,
        remembered_set: &mut z_rem,
        extra_root_slots: &z_extra,
    };
    // SAFETY: Both extra root slots are live aligned stack `u64` words.
    unsafe {
        collect_minor(&mut z_dom, &mut z_heap, &mut z_bundle, &mut z_stats)?;
        ensure(
            y_zero_raw == RuntimeValue::atom(BlockTag::Structured(0)).raw()
                && RuntimeValue::from_raw(y_neighbor_raw).read_field(0)?
                    == RuntimeValue::from_i64_wrapping(77),
            "0-word young block evacuates to canonical atom without clobbering adjacent young block",
        )?;
        HostMemoryPort.release_arena(z_arena)?;
    }
    Ok(())
}
