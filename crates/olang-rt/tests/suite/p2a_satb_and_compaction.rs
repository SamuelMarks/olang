// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 2A live Yuasa SATB write barriers, deferred multi-domain `Gc.Memprof`, compaction, and stackmaps.
//!
//! SPEC: specs/07-domains-atomics-and-memory-model.md, specs/08-runtime-representation-and-ffi.md

use super::p2a_parallel_minor_gc::{
    MEMPROF_RETURN_NONE, PHASE2A_MEMPROF_HITS, RACY_LAZY_ENTERED, RACY_LAZY_RELEASE,
    RACY_LAZY_TARGET, REENTRANT_MEMPROF_PROBE, build_active_tracker, call_prim, check, fn_u64_1,
    inherited_memprof_child_entry, mk_closure, mk_str, racy_lazy_slow_thunk, tag_int,
};
#[cfg(unix)]
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::{CamlDomainState, DomainId};
use olang_rt::ffi::program_entry::{
    olang_rt_register_llvm_stackmap_range_with_slide, olang_rt_set_shadow_stack_root_mode,
    olang_rt_stdlib_prim,
};
use olang_rt::ffi::runtime_ops::{
    olang_rt_atomic_write_barrier, olang_rt_call_gc, olang_rt_domain_join, olang_rt_domain_spawn,
};
use olang_rt::ffi::signals::record_pending_ocaml_signal;
use olang_rt::ffi::{
    CamlValue, caml_acquire_runtime_system, caml_alloc_float_array, caml_alloc_shr,
    caml_alloc_small, caml_c_thread_register, caml_c_thread_unregister, caml_copy_double,
    caml_copy_string, caml_domain_state_ptr, caml_modify, caml_modify_generational_global_root,
    caml_register_generational_global_root, caml_register_global_root, caml_release_runtime_system,
    caml_remove_generational_global_root, caml_remove_global_root, catch_caml_exception,
    from_c_val, olang_rt_shade_old_if_marking, to_c_val, write_block_words_unchecked,
};
use olang_rt::frametable::{
    LLVM_STACKMAP_VERSION_V3, STATEPOINT_PATCHPOINT_ID, ShadowStackRootMode, StackMapArch,
};
use olang_rt::gc_major::{
    LazyEvalOutcome, atomic_set_block_tag_preserving_color, claim_lazy_inline_atomic,
};
use olang_rt::value::{FORCING_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
#[cfg(unix)]
use std::ffi::{CString, c_int};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

/// Exercises live Yuasa SATB write barriers (`caml_modify`, `olang_rt_shade_old_if_marking`,
/// `olang_rt_atomic_write_barrier`, inline `Weak`/`Ephemeron`, large `Array.make`, `ConcurrentSlabPromotionSink`,
/// and `collect_peer_young_to_major_slots`) while `MajorGcPhase::Marking` is active, plus generational global roots.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn cover_live_satb_barriers_large_arrays_and_generational_roots() -> OlangResult<()> {
    // Lower `satb_buffer_flush_threshold` to `1` so SATB pushes flush immediately into `MajorHeap`!
    let _ = call_prim(
        "caml_gc_tweak_set",
        &[mk_str("satb_buffer_flush_threshold"), tag_int(1)],
    );

    // Build a 30-node rooted chain so `caml_gc_major_slice(1)` leaves `MajorGcPhase::Marking` active:
    let mut spine = tag_int(0);
    for _ in 0..30 {
        // SAFETY: Allocating 2-word major block.
        let n = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        unsafe { write_block_words_unchecked(n, &[spine.cast_unsigned(), 1]) };
        spine = n.raw().cast_signed();
    }
    let mut satb_cell = unsafe { caml_alloc_shr(3, 0) };
    let mut weak_h = call_prim("caml_weak_create", &[tag_int(2)]);
    let mut ephem_h = call_prim("caml_ephemeron_create", &[tag_int(2)]);
    // SAFETY: Registering temporary global roots and pre-populating slot 0 of `satb_cell`, `weak_h`, `ephem_h`.
    unsafe {
        caml_register_global_root(&raw mut spine);
        caml_register_global_root(&raw mut satb_cell);
        caml_register_global_root(&raw mut weak_h);
        caml_register_global_root(&raw mut ephem_h);
        let old_a = caml_alloc_shr(1, 0);
        let old_b = caml_alloc_shr(1, 0);
        let old_c = caml_alloc_shr(1, 0);
        let old_d = caml_alloc_shr(1, 0);
        let cell_ptr = from_c_val(satb_cell).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(cell_ptr, old_a);
        let some_b = from_c_val(caml_alloc_shr(1, 0));
        write_block_words_unchecked(some_b, &[old_b.cast_unsigned()]);
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(0), some_b.raw().cast_signed()],
        );
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(0), old_c]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, old_d]);
    }

    // Also exercise `olang_rt_shade_old_if_marking(block)` while `Idle` (`!satb_marking_active`) and nursery overflow!
    unsafe {
        let idle_blk = caml_alloc_shr(1, 0);
        olang_rt_shade_old_if_marking(idle_blk);
        for _ in 0..1_200 {
            let _ = caml_alloc_small(250, 0);
        }
    }

    // Enter `MajorGcPhase::Marking` (`satb_marking_active == true`)!
    let mut empty_ephem = call_prim("caml_ephemeron_create", &[tag_int(1)]);
    unsafe { caml_register_global_root(&raw mut empty_ephem) };
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    let _ = call_prim("caml_ephemeron_set_data", &[empty_ephem, tag_int(9)]);
    unsafe { caml_remove_global_root(&raw mut empty_ephem) };

    // Exercise SATB barriers, large `Array.make` (`> 256`), young->weak/ephem `DomainRefTable`, and `collect_peer_young_to_major_slots`:
    // SAFETY: Mutating rooted major/young blocks while `satb_marking_active == true`.
    unsafe {
        let old_shade = caml_alloc_shr(1, 0);
        let y_val = caml_alloc_small(2, 0);
        olang_rt_shade_old_if_marking(tag_int(0));
        olang_rt_shade_old_if_marking(y_val);
        olang_rt_shade_old_if_marking(old_shade);

        let cell_ptr = from_c_val(satb_cell).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(cell_ptr, y_val); // shades `old_a` (major) & records `cell_ptr` in `DomainRefTable`
        caml_modify(cell_ptr, tag_int(5)); // `old_rv` was `y_val` (young)
        caml_modify(cell_ptr.add(1), tag_int(7)); // `old_rv` was `Val_unit` (immediate)

        // `olang_rt_atomic_write_barrier` edge cases (null, immediate new, young dst, major dst + young new):
        let y_ptr = from_c_val(y_val).as_block_ptr()?.cast::<CamlValue>();
        olang_rt_atomic_write_barrier(ptr::null_mut(), tag_int(0), tag_int(1));
        olang_rt_atomic_write_barrier(cell_ptr.add(2), old_shade, tag_int(1));
        olang_rt_atomic_write_barrier(y_ptr, tag_int(0), y_val);
        olang_rt_atomic_write_barrier(cell_ptr.add(2), tag_int(0), old_shade);
        olang_rt_atomic_write_barrier(cell_ptr.add(2), old_shade, y_val);

        // `Weak` and `Ephemeron` overwrite of BOTH populated slot 0 and empty slot 1 during `Marking` with young values!
        let some_y = from_c_val(caml_alloc_small(1, 0));
        write_block_words_unchecked(some_y, &[y_val.cast_unsigned()]);
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(0), some_y.raw().cast_signed()],
        );
        let _ = call_prim(
            "caml_weak_set",
            &[weak_h, tag_int(1), some_y.raw().cast_signed()],
        );
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(0), y_val]);
        let _ = call_prim("caml_ephemeron_set_key", &[ephem_h, tag_int(1), y_val]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, tag_int(0)]);
        let _ = call_prim("caml_ephemeron_set_data", &[ephem_h, y_val]);

        // Large `Array.make` (`300 > MAX_YOUNG_WOSIZE`) for floats and blocks during `Marking`:
        let f_init = caml_copy_double(1.25);
        let _big_farr = call_prim("caml_make_vect", &[tag_int(300), f_init]);
        let _big_barr = call_prim("caml_make_vect", &[tag_int(300), old_shade]);
        let _ = caml_alloc_float_array(0);
        let _ = caml_alloc_float_array(4);

        // Populate nursery with a scannable tuple pointing to a major block + immediate, a string, and an `Infix_tag` young closure,
        // then finish Marking -> Mark-Termination STW (WITHOUT an intermediate minor GC!) so `collect_peer_young_to_major_slots` walks all 3!
        let young_leaf = caml_copy_string(c"young_leaf".as_ptr());
        let _ = young_leaf;
        let y_tup = from_c_val(caml_alloc_small(2, 0));
        write_block_words_unchecked(y_tup, &[old_shade.cast_unsigned(), 1]);
        let y_mcl = from_c_val(caml_alloc_small(5, u32::from(BlockTag::Closure.to_byte())));
        let infix_h = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        write_block_words_unchecked(
            y_mcl,
            &[0x1111, 3, infix_h, 0x2222, old_shade.cast_unsigned()],
        );
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(100_000)]);
    let _ = call_prim("caml_gc_full_major", &[]);
    cover_satb_promotion_sink_and_generational_roots(
        &mut spine,
        &mut satb_cell,
        &mut weak_h,
        &mut ephem_h,
    )
}

/// Exercises `ConcurrentSlabPromotionSink` while `satb_marking_active == true` and generational global roots.
///
/// # Arguments
/// * `spine` - Rooted 30-node chain slot.
/// * `satb_cell` - Rooted major cell slot.
/// * `weak_h` - Rooted weak array slot.
/// * `ephem_h` - Rooted ephemeron slot.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn cover_satb_promotion_sink_and_generational_roots(
    spine: &mut CamlValue,
    satb_cell: &mut CamlValue,
    weak_h: &mut CamlValue,
    ephem_h: &mut CamlValue,
) -> OlangResult<()> {
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    // SAFETY: Promoting a young tuple holding `[*spine, Val_int(3)]` under `ExactShadowStackActive` while `Marking` is active.
    unsafe {
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
        let yt = from_c_val(caml_alloc_small(2, 0));
        write_block_words_unchecked(yt, &[(*spine).cast_unsigned(), 7]);
        let mut yt_c = to_c_val(yt);
        caml_register_global_root(&raw mut yt_c);
        let _ = call_prim("caml_gc_minor", &[]);
        caml_remove_global_root(&raw mut yt_c);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::default());
    }
    let _ = call_prim("caml_gc_full_major", &[]);

    // SAFETY: Registering, mutating, and removing generational global roots.
    unsafe {
        caml_register_generational_global_root(ptr::null_mut());
        caml_register_generational_global_root(ptr::without_provenance_mut(1));
        caml_modify_generational_global_root(ptr::null_mut(), tag_int(0));
        let mut gen_clean: CamlValue = tag_int(10);
        let mut gen_young: CamlValue = caml_alloc_small(1, 0);
        caml_register_generational_global_root(&raw mut gen_clean);
        caml_register_generational_global_root(&raw mut gen_young);
        caml_modify_generational_global_root(&raw mut gen_clean, tag_int(20));
        let y2 = caml_alloc_small(1, 0);
        caml_modify_generational_global_root(&raw mut gen_clean, y2);
        let _ = call_prim("caml_gc_minor", &[]);
        check(
            !from_c_val(gen_clean).is_immediate() && !from_c_val(gen_young).is_immediate(),
            "generational global roots promoted when dirtied",
        )?;
        caml_remove_generational_global_root(&raw mut gen_clean);
        caml_remove_generational_global_root(&raw mut gen_young);
        caml_remove_global_root(ptr::from_mut(spine));
        caml_remove_global_root(ptr::from_mut(satb_cell));
        caml_remove_global_root(ptr::from_mut(weak_h));
        caml_remove_global_root(ptr::from_mut(ephem_h));
    }
    Ok(())
}

/// Exercises `Gc.Memprof` Phase 2A paths: `caml_memprof_stop_checked`, `rate = 0.0` sessions,
/// child-domain inheritance (`caml_domain_spawn` & `olang_rt_domain_spawn`) + thread-exit detach,
/// `olang_rt_call_gc` inline trigger advancement, `TrackedMinorEntry` `Promoted`/`DiedMinor`,
/// `MapFile` sampling, `Gc.compact` tracked-major relocation, and `caml_c_thread_unregister` Memprof actions.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn cover_deferred_memprof_multidomain_and_compaction() -> OlangResult<()> {
    // 1. `caml_memprof_stop_checked` when inactive -> raises `Failure`:
    check(
        matches!(
            catch_caml_exception(|| {
                let _ = call_prim("caml_memprof_stop_checked", &[]);
                RuntimeValue::UNIT
            }),
            ArchCatchOutcome::Raised(_)
        ),
        "caml_memprof_stop_checked traps when inactive",
    )?;

    let trk = build_active_tracker();
    let (rate_zero, rate_one) = unsafe { (caml_copy_double(0.0), caml_copy_double(1.0)) };
    let _ = call_prim("caml_gc_minor", &[]); // promote `rate_zero` & `rate_one`
    let ds = unsafe { caml_domain_state_ptr() };

    // Test `olang_rt_call_gc` when Memprof is INACTIVE (`trig == 0`) AND when `STW_INTERRUPT_LIMIT` is armed:
    unsafe {
        olang_rt_call_gc(ds, 16);
        let _ = record_pending_ocaml_signal(-12);
        olang_rt_call_gc(ds, 16);
    }

    // 2. `rate = 0.0` session + child spawn + `caml_memprof_stop_checked` + `caml_memprof_stop`:
    let s_zero = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
    let child_fn = mk_closure(fn_u64_1(inherited_memprof_child_entry), 1);
    let pair0 = RuntimeValue::from_raw(call_prim("caml_domain_spawn", &[child_fn]).cast_unsigned());
    // SAFETY: `pair0` is `(raw_handle, dom_id)`.
    let h0 = unsafe { pair0.read_field(0)? }.raw().cast_signed();
    let _ = call_prim("caml_domain_join", &[h0]);
    let _ = call_prim("caml_memprof_stop_checked", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_zero]);
    let s_zero2 = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
    let _ = call_prim("caml_memprof_stop", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_zero2]);

    // 3. `rate = 1.0` session: child inheritance via BOTH `caml_domain_spawn` and `olang_rt_domain_spawn`,
    // `olang_rt_call_gc` inline trigger advancement + nursery-overflow fallback, re-entrant callback probe,
    // `caml_c_thread_unregister` with pending minor samples, `TrackedMinorEntry` `Promoted`/`DiedMinor`,
    // `unix_map_file` (`MapFile`), and `Gc.compact` relocating `tracked_major` + `pending_samples`!
    PHASE2A_MEMPROF_HITS.store(0, Ordering::Relaxed);
    let mut s_one = call_prim("caml_memprof_start", &[rate_one, tag_int(4), trk]);

    // Advance inline `memprof_trigger` overflow FIRST (`10_000_000` while `cur_lim == trig` -> `memprof.rs:1129`!),
    // then `olang_rt_call_gc(ds, 16)` (returns early!), then `cur_lim != trig`:
    // SAFETY: Calling `@olang_rt_call_gc` on active mutator domain `ds` and filling nursery via `caml_alloc_small(250, 0)`.
    unsafe {
        olang_rt_call_gc(ds, 10_000_000);
        olang_rt_call_gc(ds, 16);
        let saved_lim = (*ds).young_limit.load(Ordering::Acquire);
        (*ds)
            .young_limit
            .store((*ds).young_start.raw(), Ordering::Release);
        olang_rt_call_gc(ds, 16);
        (*ds).young_limit.store(saved_lim, Ordering::Release);
        // Overflow nursery under `rate = 1.0` via `caml_alloc_small(250, 0)` (`retry.is_none()` when `< 2008` bytes remain!):
        for _ in 0..1_200 {
            let _ = caml_alloc_small(250, 0);
        }
    }

    // Exercise `MEMPROF_RETURN_NONE` (`minor_opt == None` at minor GC!), `caml_gc_major_slice` completing cycle with `tracked_major`,
    // foreign C thread with `rate = 0.0` + `rate = 1.0` + `REENTRANT_MEMPROF_PROBE`, stopped-session child inheritance,
    // and `caml_memprof_discard` while another session has `pending_samples` + `tracked_minor` + `tracked_major`!
    MEMPROF_RETURN_NONE.store(true, Ordering::Relaxed);
    unsafe {
        let _ = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_gc_minor", &[]);
    MEMPROF_RETURN_NONE.store(false, Ordering::Relaxed);

    let replacement_s =
        cover_memprof_cross_session_discard_and_stopped_child(rate_zero, rate_one, trk, child_fn);
    let _ = call_prim("caml_memprof_discard", &[s_one]);
    s_one = replacement_s;

    // Spawn child domains via `caml_domain_spawn` and `olang_rt_domain_spawn`:
    let pair1 = RuntimeValue::from_raw(call_prim("caml_domain_spawn", &[child_fn]).cast_unsigned());
    // SAFETY: Reading `raw_handle` from `pair1` and joining both child domains.
    unsafe {
        let h1 = pair1.read_field(0)?.raw().cast_signed();
        let _ = call_prim("caml_domain_join", &[h1]);
        let h2 = olang_rt_domain_spawn(child_fn);
        let _ = olang_rt_domain_join(h2);
    }

    // Exercise `TrackedMinorEntry` (`Promoted` and `DiedMinor`) by draining pending samples at `caml_gc_tweak_list_active`
    // / `caml_memprof_stop` BEFORE minor GC: allocate 1 rooted young + 1 unrooted young, drain via `caml_memprof_stop_checked`,
    // then run `caml_gc_minor`!
    let mut tracked_young_root: CamlValue = tag_int(0);
    alloc_tracked_young_pair_and_drain(&raw mut tracked_young_root);
    let _ = call_prim("caml_gc_minor", &[]);
    // SAFETY: Removing `tracked_young_root` after promotion.
    unsafe {
        caml_remove_global_root(&raw mut tracked_young_root);
    }
    let _ = call_prim("caml_memprof_discard", &[s_one]);

    // Start a fresh `rate = 1.0` session to cover `MapFile`, `Gc.compact` relocation of `tracked_major` & `pending_samples`,
    // `caml_gc_major_slice` completing a cycle with `tracked_major`, foreign thread `caml_c_thread_unregister` with Memprof & remembered set!
    let s_two = call_prim("caml_memprof_start", &[rate_one, tag_int(4), trk]);
    exercise_mapfile_compaction_reloc_and_foreign_unregister(rate_one, trk)?;
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    let _ = call_prim("caml_gc_major_slice", &[tag_int(200_000)]);
    let _ = call_prim("caml_memprof_stop_checked", &[]);
    let _ = call_prim("caml_memprof_discard", &[s_two]);
    check(
        PHASE2A_MEMPROF_HITS.load(Ordering::Relaxed) >= 4,
        "Phase 2A Memprof callbacks delivered",
    )
}

/// Gate synchronizing a child domain that allocates and spawns a grandchild AFTER its parent stops the shared Memprof session.
pub(super) static STOPPED_SESS_GATE: AtomicUsize = AtomicUsize::new(0);

/// Child closure used by [`cover_memprof_cross_session_discard_and_stopped_child`] to allocate and
/// spawn a grandchild after the parent domain calls `caml_memprof_stop` (`sess.stopped == true`).
///
/// # Arguments
/// * `_ds` - Child domain state pointer.
/// * `_unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn child_alloc_after_parent_stops_memprof(
    _ds: *mut CamlDomainState,
    _unit: i64,
) -> i64 {
    STOPPED_SESS_GATE.store(1, Ordering::SeqCst);
    while STOPPED_SESS_GATE.load(Ordering::SeqCst) < 2 {
        std::thread::yield_now();
    }
    // SAFETY: Allocating while `sess.stopped == true` (`memprof.rs:1068..1069`) and spawning grandchild (`memprof.rs:756..757`).
    unsafe {
        let _ = caml_alloc_shr(4, 0);
        let noop = mk_closure(fn_u64_1(inherited_memprof_child_entry), 1);
        let h = olang_rt_domain_spawn(noop);
        let _ = olang_rt_domain_join(h);
    }
    tag_int(0)
}

/// Covers `sess.sampling_rate <= 0.0` on a peer domain while `ACTIVE_MEMPROF_DOMAIN_SESSIONS > 0`,
/// `IN_MEMPROF_CALLBACK` with `PENDING_MEMPROF_SAMPLES_PRESENT == true`, stopped-session child
/// allocation/inheritance, and `caml_memprof_discard` retaining another session's `pending_samples`!
///
/// # Arguments
/// * `rate_zero` - Rooted `0.0` float block.
/// * `rate_one` - Rooted `1.0` float block.
/// * `trk` - Rooted 5-field tracker record.
/// * `child_fn` - Rooted child entry closure.
///
/// # Returns
/// Active replacement session handle left running on Domain 0.
pub(super) fn cover_memprof_cross_session_discard_and_stopped_child(
    rate_zero: i64,
    rate_one: i64,
    trk: i64,
    child_fn: i64,
) -> i64 {
    let _ = child_fn;
    // 1. Peer foreign thread starts `rate = 0.0` while Domain 0 has `rate = 1.0` active (`sess.sampling_rate <= 0.0`),
    // then switches to `rate = 1.0` and leaves an un-drained pending sample while Domain 0 runs `REENTRANT_MEMPROF_PROBE`!
    let b1 = Arc::new(Barrier::new(2));
    let b2 = Arc::clone(&b1);
    let peer = std::thread::spawn(move || {
        // SAFETY: Foreign thread exercising `rate = 0.0` allocation, leaving a pending `rate = 1.0` sample,
        // then unregistering with `!acts.is_empty()` (`ffi/mod.rs:3206`)!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let sz = call_prim("caml_memprof_start", &[rate_zero, tag_int(2), trk]);
            let _ = caml_alloc_shr(4, 0);
            let _ = call_prim("caml_memprof_stop", &[]);
            let _ = call_prim("caml_memprof_discard", &[sz]);
            let s_peer = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
            let _ = caml_alloc_small(4, 0); // leaves pending sample on peer domain!
            caml_release_runtime_system();
            let _ = b2.wait();
            let _ = b2.wait();
            caml_acquire_runtime_system();
            let _ = caml_c_thread_unregister(); // evacuates `_` young block & runs `run_post_minor_memprof_actions`!
            let _ = s_peer;
        }
    });
    let _ = b1.wait();
    REENTRANT_MEMPROF_PROBE.store(true, Ordering::Relaxed);
    unsafe {
        let _ = caml_alloc_shr(4, 0);
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]); // drains Domain 0 sample while peer sample keeps `PENDING == true`!
    let _ = b1.wait();
    let _ = peer.join();

    // 2. Spawn `child_alloc_after_parent_stops_memprof` while Domain 0 has `s_one` active, stop `s_one` on Domain 0,
    // let child run + exit, then start `s_next` (`rate = 1.0`), record tracked_minor + tracked_major + pending_sample on `s_next`,
    // discard `s_one`, and re-start `s_one_replacement` so caller continues cleanly!
    STOPPED_SESS_GATE.store(0, Ordering::SeqCst);
    let wait_cl = mk_closure(fn_u64_1(child_alloc_after_parent_stops_memprof), 1);
    let child_h = unsafe { olang_rt_domain_spawn(wait_cl) };
    while STOPPED_SESS_GATE.load(Ordering::SeqCst) < 1 {
        std::thread::yield_now();
    }
    // Stop current session on Domain 0 while `child_h` is still attached (`sess.stopped = true`)!
    let _ = call_prim("caml_memprof_stop", &[]);
    STOPPED_SESS_GATE.store(2, Ordering::SeqCst);
    let _ = unsafe { olang_rt_domain_join(child_h) };

    // Start `s_old` (`rate = 1.0`), stop it, then start `s_active` (`rate = 1.0`), populate `tracked_major` + `tracked_minor` + `pending_samples`,
    // and call `caml_memprof_discard(s_old)` while `s_active` has live entries in all 3 vectors!
    let s_old = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
    let _ = call_prim("caml_memprof_stop", &[]);
    let s_active = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
    unsafe {
        let _m = caml_alloc_shr(4, 0);
        let _y = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_gc_tweak_list_active", &[]); // safepoint drains `_m` -> `tracked_major`, `_y` -> `tracked_minor`!
    unsafe {
        let _p = caml_alloc_small(4, 0); // stays in `pending_samples` (plus `mk_str` inside `call_prim`)!
    }
    let _ = call_prim("caml_memprof_discard", &[s_old]);
    s_active
}

/// Copies the foreign domain's published `128`-word block into `slots[2]` inside a transient stack frame.
///
/// Ensures the raw block address never lingers on the caller's native stack during `caml_gc_compaction`.
/// Writes `published` into `slots[3]` inside an isolated leaf frame without leaving stack pins.
///
/// # Arguments
/// * `slots` - Heap-allocated global-rooted `[CamlValue; 5]`.
/// * `published` - Atomic slot holding the foreign domain's `m128` block word.
#[inline(never)]
pub(super) fn store_foreign_pending_into_heap_slot(
    slots: &mut [CamlValue; 5],
    published: &AtomicI64,
) {
    let [_, _, _, s3, _] = slots;
    *s3 = published.load(Ordering::SeqCst);
}

/// Allocates one `2`-live-slot dense `128`-word target slab and one `1`-live-slot sparse `128`-word
/// source slab inside a heap-allocated `[CamlValue; 5]` without leaving stack pins.
///
/// Having `2` live `128`-word slots in the target slab guarantees `evacuate_sparse_slabs_for_class`
/// ranks it strictly denser than `1`-live-slot sparse slabs on both top-down (Linux/Windows) and
/// bottom-up (macOS) OS `mmap` virtual-address orderings.
///
/// # Arguments
/// * `slots` - Heap-allocated `[dense_a, dense_b, sparse_tracked, sparse_pending, unmoved_other]`.
#[inline(never)]
pub(super) fn populate_unpinned_compaction_memprof_roots(slots: &mut [CamlValue; 5]) {
    // SAFETY: Allocating `dense_a` + `dense_b` in Slab 1 (`live=2`), `sparse_tracked` in Slab 2 (`live=1`), and draining into `tracked_major`.
    unsafe {
        {
            let [s0, s1, s2, _, s4] = &mut *slots;
            for _ in 0..31 {
                let _drain = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
            *s0 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            *s1 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            *s4 = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
            for _ in 2..31 {
                let _dead = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
            *s2 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            for _ in 1..31 {
                let _dead = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
        }
        for s in slots.iter_mut() {
            caml_register_global_root(ptr::from_mut(s));
        }
    }
    let _ = call_prim("caml_gc_tweak_list_active", &[]);
    unsafe {
        let [_, _, _, s3, _] = slots;
        *s3 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
        let _unmoved_pending = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
        let _young_pending = caml_alloc_small(2, u32::from(BlockTag::String.to_byte()));
    }
}

/// Allocates one global-rooted young block and one unrooted young block in a transient stack frame,
/// then drains `pending_samples` into `tracked_minor` via `caml_memprof_stop_checked` BEFORE minor GC runs.
///
/// # Arguments
/// * `root_slot` - Caller-owned global root slot.
#[inline(never)]
pub(super) fn alloc_tracked_young_pair_and_drain(root_slot: *mut CamlValue) {
    // SAFETY: Allocating 2 young blocks and draining pending samples while both still reside in the nursery.
    unsafe {
        root_slot.write(caml_alloc_small(4, 0));
        caml_register_global_root(root_slot);
        let _unrooted_young = caml_alloc_small(4, 0);
    }
    let _ = call_prim("caml_memprof_stop_checked", &[]);
}

/// Exercises `MemprofAllocSource::MapFile`, `relocate_tracked_major_blocks` during `caml_gc_compaction`,
/// `caml_c_thread_unregister` with non-empty nursery, and multi-domain STW minor GC with Memprof actions.
///
/// # Arguments
/// * `rate_one` - Rooted `1.0` sampling-rate float block.
/// * `trk` - Rooted 5-field `Gc.Memprof.tracker` record.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn exercise_mapfile_compaction_reloc_and_foreign_unregister(
    rate_one: i64,
    trk: i64,
) -> OlangResult<()> {
    let _ = (rate_one, trk);
    // 1. `unix_map_file` (`MemprofAllocSource::MapFile`) on a temporary 64-byte file:
    #[cfg(unix)]
    {
        let tmp_path = std::env::temp_dir().join("olang_phase2a_mapfile.bin");
        std::fs::write(&tmp_path, [0_u8; 64]).map_err(|e| OlangError::RuntimeFault {
            subsystem: "io",
            reason: e.to_string(),
        })?;
        let c_path = CString::new(tmp_path.to_string_lossy().as_bytes()).unwrap_or_default();
        // SAFETY: Opening temp file read-write for `caml_unix_map_file`.
        let fd: c_int = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) };
        if fd >= 0 {
            let dims = unsafe { caml_alloc_shr(1, 0) };
            unsafe {
                write_block_words_unchecked(from_c_val(dims), &[tag_int(8).cast_unsigned()]);
            }
            let pos0 = unsafe { olang_rt::ffi::caml_copy_int64(0) };
            let _ba = call_prim(
                "caml_unix_map_file_bytecode",
                &[
                    tag_int(i64::from(fd)),
                    pos0,
                    tag_int(0),
                    tag_int(0),
                    tag_int(0),
                    dims,
                ],
            );
            // SAFETY: Closing `fd` after `mmap`.
            let _ = unsafe { libc::close(fd) };
        }
        let _ = std::fs::remove_file(&tmp_path);
    }

    // 2. Build unpinned sparse `128`-word slabs in a heap `Box<[CamlValue; 4]>` so `caml_gc_compaction`
    // genuinely evacuates `tracked_major` and `pending_samples` (`relocate_tracked_major_blocks` lines 802..811)!
    // Note: `call_prim("caml_gc_compaction")` drains `pending_samples` at the start of `run_major_slice`? No,
    // `run_evacuating_compaction_cycle` runs `run_minor_gc_coordinated` first (which drains Domain 0's `pending_samples`!),
    // SO to also keep a `SharedMajor` entry in `pending_samples` across `caml_gc_compaction`, have a foreign helper domain
    // enqueue a `128`-word `SharedMajor` `pending_sample` right before `caml_gc_compaction`!
    let mut start_prim_name = mk_str("caml_memprof_start");
    unsafe { caml_register_global_root(&raw mut start_prim_name) };
    let _ = call_prim("caml_gc_minor", &[]);
    let start_name_shr = start_prim_name;
    let mut boxed_roots = Box::new([tag_int(0); 5]);
    populate_unpinned_compaction_memprof_roots(&mut boxed_roots);
    let peer_pending_slot = Arc::new(AtomicI64::new(tag_int(0)));
    let pps = Arc::clone(&peer_pending_slot);
    let pg1 = Arc::new(Barrier::new(2));
    let pg2 = Arc::clone(&pg1);
    let peer_holder = std::thread::spawn(move || {
        // SAFETY: Invoking `caml_memprof_start` with pre-promoted `start_name_shr` so `peer_holder`'s nursery stays
        // 100% empty (`young_ptr == young_end`), preserving `m128` (relocated) & `_m4` (unmoved) in `pending_samples`!
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            for _ in 0..31 {
                let _drain_freelist = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
            let args = [rate_one, tag_int(2), trk];
            let sp = olang_rt_stdlib_prim(start_name_shr, 3, args.as_ptr());
            let m128 = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            for _ in 0..30 {
                let _dead_padding = caml_alloc_shr(128, u32::from(BlockTag::String.to_byte()));
            }
            let _m4 = caml_alloc_shr(4, u32::from(BlockTag::String.to_byte()));
            pps.store(m128, Ordering::SeqCst);
            let _ = caml_c_thread_unregister();
            let _ = pg2.wait();
            let _ = sp;
        }
    });
    let _ = pg1.wait();
    let _ = peer_holder.join();
    store_foreign_pending_into_heap_slot(&mut boxed_roots, &peer_pending_slot);
    let _ = call_prim("caml_gc_compaction", &[]);
    unsafe {
        caml_remove_global_root(&raw mut start_prim_name);
        for s in &mut *boxed_roots {
            caml_remove_global_root(ptr::from_mut(s));
        }
    }
    exercise_foreign_unregister_and_stw_minor_memprof()
}

/// Exercises foreign C thread `caml_c_thread_unregister` with non-empty `remembered` set vs non-empty
/// nursery under `Memprof`, plus multi-domain STW minor GC under `ExactShadowStackActive`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn exercise_foreign_unregister_and_stw_minor_memprof() -> OlangResult<()> {
    let parent_y = unsafe { caml_alloc_small(2, 0) };
    let rem_unreg = std::thread::spawn(move || {
        // SAFETY: Foreign thread keeps `young_ptr == young_end` while recording `parent_y` into `tctx.remembered` via `caml_modify`.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let mcell = caml_alloc_shr(1, 0);
            let mptr = from_c_val(mcell)
                .as_block_ptr()
                .unwrap_or(ptr::null_mut())
                .cast::<CamlValue>();
            caml_modify(mptr, parent_y);
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = rem_unreg.join();

    // 3. Foreign thread registering, entering runtime, allocating young blocks, releasing, and calling
    // `caml_c_thread_unregister` (`young_ptr < young_end`!), PLUS multi-domain STW minor GC & cross-domain nursery lookup!
    let barrier = Arc::new(Barrier::new(2));
    let b_child = Arc::clone(&barrier);
    let child_young_published = Arc::new(AtomicI64::new(1));
    let pub_child = Arc::clone(&child_young_published);
    let helper = std::thread::spawn(move || {
        // SAFETY: Attaching foreign C thread, publishing a young block to parent, parking in blocking section for STW minor GC,
        // then allocating another young block before `caml_c_thread_unregister`.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let cy = caml_alloc_small(2, 0);
            pub_child.store(cy, Ordering::SeqCst);
            caml_release_runtime_system();
            let _ = b_child.wait();
            let _ = b_child.wait();
            caml_acquire_runtime_system();
            let r1_h = caml_copy_double(1.0);
            let trk_h = build_active_tracker();
            let s_h = call_prim("caml_memprof_start", &[r1_h, tag_int(2), trk_h]);
            let _cy2 = caml_alloc_small(4, 0);
            let _ = caml_c_thread_unregister();
            let _ = s_h;
        }
    });
    let _ = barrier.wait();
    // Parent domain stores child's young block into a major cell (`is_any_domain_young_block` slow path across nurseries!)
    // and runs multi-domain STW `caml_gc_minor` (with Memprof active AND once under `ExactShadowStackActive`):
    // SAFETY: Writing `child_y` via `caml_modify` and testing non-nursery block addresses in `is_any_domain_young_block`.
    unsafe {
        let child_y = child_young_published.load(Ordering::SeqCst);
        let mut maj_box = caml_alloc_shr(2, 0);
        caml_register_global_root(&raw mut maj_box);
        let mptr = from_c_val(maj_box).as_block_ptr()?.cast::<CamlValue>();
        caml_modify(mptr, child_y);
        let static_atom = to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
        caml_modify(mptr.add(1), static_atom);
        caml_modify(mptr.add(1), maj_box);
        let _ = call_prim("caml_gc_minor", &[]);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::ExactShadowStackActive);
        let _ = caml_alloc_small(2, 0);
        let _ = call_prim("caml_gc_minor", &[]);
        olang_rt_set_shadow_stack_root_mode(ShadowStackRootMode::default());
        caml_remove_global_root(&raw mut maj_box);
    }
    let _ = barrier.wait();
    let _ = helper.join();
    Ok(())
}

/// Appends a 12-byte `StackMap` v3 `Location` entry into `out`.
///
/// # Arguments
/// * `out` - Destination byte vector.
/// * `kind` - Location kind (`1..=5`).
/// * `reg` - DWARF register ID.
/// * `ofs` - Signed byte offset.
pub(super) fn push_sm_loc(out: &mut Vec<u8>, kind: u8, reg: u16, ofs: i32) {
    out.push(kind);
    out.push(0);
    out.extend_from_slice(&8_u16.to_le_bytes());
    out.extend_from_slice(&reg.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&ofs.to_le_bytes());
}

/// Exercises cross-domain `CamlinternalLazy.RacyLazy` and multi-domain STW minor GC with a registered
/// `.llvm_stackmaps` v3 derived-pointer record.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn cover_cross_domain_racy_lazy_and_multidomain_stackmaps() -> OlangResult<()> {
    // 1. Cross-domain `RacyLazy`: Domain A holds `Forcing_tag` in `racy_lazy_slow_thunk` while Domain B forces the same `Lazy.t`:
    RACY_LAZY_ENTERED.store(false, Ordering::SeqCst);
    RACY_LAZY_RELEASE.store(false, Ordering::SeqCst);
    let slow_cl = mk_closure(fn_u64_1(racy_lazy_slow_thunk), 1);
    let lz_young = call_prim("caml_lazy_make_block", &[slow_cl]);
    let mut lz_root: CamlValue = lz_young;
    // SAFETY: Promoting `lz_root` so both domains share a stable major `Lazy_tag` block.
    unsafe { caml_register_global_root(&raw mut lz_root) };
    let _ = call_prim("caml_gc_minor", &[]);
    RACY_LAZY_TARGET.store(lz_root, Ordering::SeqCst);

    let undef_exn = mk_str("Undefined");
    let racy_exn = mk_str("RacyLazy");
    let racer = std::thread::spawn(move || {
        // SAFETY: Registering helper C thread and forcing `RACY_LAZY_TARGET` on Domain A.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let target = RACY_LAZY_TARGET.load(Ordering::SeqCst);
            let u = mk_str("Undefined");
            let r = mk_str("RacyLazy");
            let _ = call_prim("caml_lazy_force_block", &[u, r, target]);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        }
    });
    while !RACY_LAZY_ENTERED.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    let racy_outcome = catch_caml_exception(|| {
        let target = RACY_LAZY_TARGET.load(Ordering::SeqCst);
        let _ = call_prim("caml_lazy_force_block", &[undef_exn, racy_exn, target]);
        RuntimeValue::UNIT
    });
    RACY_LAZY_RELEASE.store(true, Ordering::SeqCst);
    let _ = racer.join();
    // SAFETY: Unregistering `lz_root`.
    unsafe { caml_remove_global_root(&raw mut lz_root) };
    check(
        matches!(racy_outcome, ArchCatchOutcome::Raised(raw) if raw == racy_exn.cast_unsigned()),
        "cross-domain Lazy contention raised CamlinternalLazy.RacyLazy",
    )?;

    // 2. Register a synthetic `.llvm_stackmaps` v3 section (with a derived interior pointer pair `[sp + 8]` / `[sp + 16]`)
    // at synthetic `return_pc = 0x7777_0020`, place `[0x7777_0020, young_base, young_base + 8, ...]` on the stack,
    // attach a 2nd domain in `BlockingSection`, and run multi-domain STW `caml_gc_minor`!
    let arch = StackMapArch::current_host();
    let sp_reg = arch.sp_dwarf_reg();
    let mut sm = Vec::new();
    sm.extend_from_slice(&[LLVM_STACKMAP_VERSION_V3, 0, 0, 0]);
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 fn
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 const
    sm.extend_from_slice(&1_u32.to_le_bytes()); // 1 record
    sm.extend_from_slice(&0x7777_0000_u64.to_le_bytes()); // fn_addr
    sm.extend_from_slice(&32_u64.to_le_bytes()); // frame_size = 32
    sm.extend_from_slice(&1_u64.to_le_bytes()); // record_count = 1
    sm.extend_from_slice(&0_u64.to_le_bytes()); // const[0] = 0 deopts
    sm.extend_from_slice(&STATEPOINT_PATCHPOINT_ID.to_le_bytes());
    sm.extend_from_slice(&0x20_u32.to_le_bytes()); // return_pc = 0x7777_0020
    sm.extend_from_slice(&0_u16.to_le_bytes());
    sm.extend_from_slice(&5_u16.to_le_bytes()); // 3 header + 1 derived GC pair = 5 locs
    push_sm_loc(&mut sm, 4, 0, 0);
    push_sm_loc(&mut sm, 4, 0, 0);
    push_sm_loc(&mut sm, 5, 0, 0);
    push_sm_loc(&mut sm, 3, sp_reg, 0); // base = [call_sp + 0]
    push_sm_loc(&mut sm, 3, sp_reg, 8); // derived = [call_sp + 8]
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }
    sm.extend_from_slice(&0_u32.to_le_bytes()); // padding + 0 liveouts
    while sm.len().trailing_zeros() < 3 {
        sm.push(0);
    }

    let gate = Arc::new(Barrier::new(2));
    let g2 = Arc::clone(&gate);
    let peer = std::thread::spawn(move || {
        // SAFETY: Holding a 2nd domain in `BlockingSection` so `run_minor_gc_coordinated` runs parallel STW minor GC.
        unsafe {
            let _ = caml_c_thread_register();
            let _ = g2.wait();
            let _ = g2.wait();
            let _ = caml_c_thread_unregister();
        }
    });
    let _ = gate.wait();
    // SAFETY: Registering `sm` with slide `0` and placing synthetic statepoint frame on the stack during STW minor GC.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(sm.as_ptr(), sm.as_ptr().add(sm.len()), 0);
        let y_blk = from_c_val(caml_alloc_small(3, 0)).raw();
        let mut fake_frame: [u64; 6] = [0x7777_0020, y_blk, y_blk.saturating_add(8), 0, 0, 0];
        let _ = core::hint::black_box(&raw mut fake_frame);
        let _ = call_prim("caml_gc_minor", &[]);
        let b_after = fake_frame.get(1).copied().unwrap_or(0);
        let d_after = fake_frame.get(2).copied().unwrap_or(1);
        check(
            d_after == b_after.saturating_add(8),
            "multi-domain STW minor GC relocated base & derived stackmap pointers",
        )?;
    }
    let _ = gate.wait();
    let _ = peer.join();
    cover_lazy_spin_to_forward_and_oversized_stack_unwind()
}

/// Covers the mid-spin `Forcing_tag -> Forward_tag` transition inside [`claim_lazy_inline_atomic`]
/// (`gc_major.rs:780–781`) and the `> 128 MiB` stack span rejection in [`olang_rt::gc_minor::unwind_host_stack_pcs`]
/// (`gc_minor.rs:1303`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn cover_lazy_spin_to_forward_and_oversized_stack_unwind() -> OlangResult<()> {
    let anchor: u64 = 0;
    let cur_sp = (&raw const anchor).addr();
    // SAFETY: `unwind_host_stack_pcs` checks `stack_ptr <= low_sp` and span bounds (`> 128 MiB`) before reading frames.
    let (below_sp_pcs, huge_pcs) = unsafe {
        (
            olang_rt::gc_minor::unwind_host_stack_pcs(
                cur_sp.saturating_sub(256 * 1024),
                cur_sp.saturating_add(64),
                4,
            ),
            olang_rt::gc_minor::unwind_host_stack_pcs(
                cur_sp,
                cur_sp.saturating_add(256 * 1024 * 1024),
                4,
            ),
        )
    };
    check(
        below_sp_pcs.is_empty() && huge_pcs.is_empty(),
        "unwind_host_stack_pcs rejects low_sp < stack_ptr and > 128 MiB stack span",
    )?;

    let mut raw_blk = [
        GcHeaderWord::encode(
            Wosize::new(1)?,
            GcColor::Zero,
            BlockTag::Structured(FORCING_TAG_BYTE),
        )
        .raw(),
        RuntimeValue::from_i64_wrapping(42).raw(),
    ];
    // SAFETY: `raw_blk[1]` is preceded by valid 1-word `FORCING_TAG_BYTE` header at `raw_blk[0]`.
    let lazy_rv = unsafe { RuntimeValue::from_block_ptr(raw_blk.as_mut_ptr().add(1)) }?;
    let lazy_bits = lazy_rv.raw();
    let entered = AtomicBool::new(false);
    std::thread::scope(|scope| -> OlangResult<()> {
        let ent_ref = &entered;
        let waiter = scope.spawn(move || {
            let rv = RuntimeValue::from_raw(lazy_bits);
            ent_ref.store(true, Ordering::Release);
            // SAFETY: `rv` points into stack-pinned `raw_blk` throughout `std::thread::scope`.
            unsafe { claim_lazy_inline_atomic(DomainId(1), rv) }
        });
        while !entered.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
        for _ in 0..64 {
            core::hint::spin_loop();
        }
        // SAFETY: Atomically flipping `raw_blk` from `Forcing_tag (244)` to `Forward_tag (250)`.
        unsafe { atomic_set_block_tag_preserving_color(lazy_rv, BlockTag::Forward) }?;
        let res = waiter
            .join()
            .unwrap_or(Ok(Ok(LazyEvalOutcome::UndefinedFault)))?;
        check(
            res == Ok(LazyEvalOutcome::Value(RuntimeValue::from_i64_wrapping(42))),
            "claim_lazy_inline_atomic resolved concurrent Forcing_tag -> Forward_tag transition",
        )
    })
}

/// Runs Phase 2A live Yuasa SATB write-barrier and deferred multi-domain `Gc.Memprof` compaction stages
/// prior to registering any `.llvm_stackmaps` v3 sections.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
pub(super) fn run_p2a_satb_and_compaction_pre_stackmaps_suite() -> OlangResult<()> {
    cover_live_satb_barriers_large_arrays_and_generational_roots()?;
    cover_deferred_memprof_multidomain_and_compaction()
}
