// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-domain STW Major GC, finalisers, non-shading ephemerons, `Obj` primitives, and `Gc.Memprof` helpers.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::compare::CustomOperations;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::memprof::{
    f64_nonneg_trunc_to_u64, record_retired_domain_minor_stats, retired_domain_minor_totals,
    u64_to_f64,
};
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::{
    caml_input_value_from_bytes, caml_output_value_to_bytes, olang_rt_perform,
};
use olang_rt::ffi::signals::{caml_process_pending_signals, caml_set_action_pending};
use olang_rt::ffi::{
    CamlScanningAction, CamlValue, caml_acquire_runtime_system, caml_alloc_initialized_string,
    caml_alloc_shr, caml_alloc_small, caml_c_thread_register, caml_c_thread_unregister,
    caml_copy_double, caml_copy_int64, caml_domain_state_ptr, caml_modify,
    caml_register_custom_operations, caml_register_global_root, caml_release_runtime_system,
    caml_remove_global_root, catch_caml_exception, from_c_val, write_block_words_unchecked,
};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

/// Counter incremented by custom finaliser callbacks.
pub(super) static FINALISER_RUN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by `Gc.Memprof` allocation/promotion/deallocation tracker callbacks.
pub(super) static MEMPROF_EVENT_MASK: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented when the asynchronous OCaml signal callback fires.
pub(super) static SIGNAL_CALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global slot scanned via `caml_scan_roots_hook`.
pub(super) static HOOK_SCANNED_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Static root cell whose pointer is passed to `scanning_action` by [`custom_scan_roots_hook_fn`].
pub(super) static HOOK_STATIC_ROOT_SLOT: AtomicI64 = AtomicI64::new(15);

/// Active child fiber ID passed once to [`cross_domain_fiber_body`] to test self-resume rejection.
pub(super) static SELF_FIBER_ID_SLOT: AtomicI64 = AtomicI64::new(0);

/// Session ID passed to [`memprof_self_discard_cb`] so the callback stops & discards its own session mid-sample.
pub(super) static SELF_DISCARD_SID_SLOT: AtomicI64 = AtomicI64::new(0);

/// Minimal `CustomOperations` table used to exercise unattached `with_global_inner` and `MemprofAllocSource::Custom`.
pub(super) static TEST_MIN_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_md_custom".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] on failure.
///
/// # Arguments
/// * `cond` - Boolean condition expected to hold.
/// * `msg` - Failure reason.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "multidomain_gc_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `n` as a tagged OCaml immediate `i64`.
///
/// # Arguments
/// * `n` - Signed integer value.
///
/// # Returns
/// Tagged OCaml `int` word.
pub(super) const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Converts a unary OCaml C closure function pointer to `u64` without `as` casts.
///
/// # Arguments
/// * `func` - Unary closure function pointer.
///
/// # Returns
/// 64-bit code address.
pub(super) fn fn_u64_1(func: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> u64 {
    // SAFETY: Thin `extern "C" fn` pointer has pointer-width representation.
    let raw = unsafe { ptr::from_ref(&func).cast::<usize>().read() };
    u64::try_from(raw).unwrap_or(0)
}

/// Converts a binary OCaml C closure function pointer to `u64` without `as` casts.
///
/// # Arguments
/// * `func` - Binary closure function pointer.
///
/// # Returns
/// 64-bit code address.
pub(super) fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
    // SAFETY: Thin `extern "C" fn` pointer has pointer-width representation.
    let raw = unsafe { ptr::from_ref(&func).cast::<usize>().read() };
    u64::try_from(raw).unwrap_or(0)
}

/// Allocates a `String_tag` block from `text`.
///
/// # Arguments
/// * `text` - UTF-8 string slice.
///
/// # Returns
/// Raw `i64` OCaml string value.
pub(super) fn mk_str(text: &str) -> i64 {
    let len_u64 = u64::try_from(text.len()).unwrap_or(0);
    // SAFETY: `text.as_ptr()` points to `text.len()` readable UTF-8 bytes.
    unsafe { caml_alloc_initialized_string(len_u64, text.as_ptr().cast::<c_char>()) }
}

/// Invokes `olang_rt_stdlib_prim` for `prim` with `params`.
///
/// # Arguments
/// * `prim` - Runtime primitive name.
/// * `params` - Raw `i64` arguments.
///
/// # Returns
/// Raw `i64` return word.
pub(super) fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name = mk_str(prim);
    let len = i64::try_from(params.len()).unwrap_or(0);
    let p = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name` is a live `String_tag` block and `params` has `len` elements.
    unsafe { olang_rt_stdlib_prim(name, len, p) }
}

/// Builds an `arity`-argument `Closure_tag` block with zero captured environment variables.
///
/// # Arguments
/// * `code_u64` - Function entry address.
/// * `arity` - Positive arity (`1..=8`).
///
/// # Returns
/// Raw `i64` `Closure_tag` value.
pub(super) fn mk_closure(code_u64: u64, arity: u64) -> i64 {
    // SAFETY: Allocating 2-word `Closure_tag` block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())) });
    let info = (arity << 1) | 1;
    // SAFETY: `blk` has 2 payload slots.
    unsafe { write_block_words_unchecked(blk, &[code_u64, info]) };
    blk.raw().cast_signed()
}

/// Finaliser callback that increments [`FINALISER_RUN_COUNT`].
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Finalised target or unit argument.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn finaliser_ok_cb(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let prev = FINALISER_RUN_COUNT.fetch_add(1, Ordering::Relaxed);
    if prev <= 20 {
        // Trigger a re-entrant `drain_and_run_finalisers` check while `FINALISER_RUNNING_GUARD` is held:
        let _ = call_prim("caml_gc_major_slice", &[tag_int(8)]);
    }
    tag_int(0)
}

/// Finaliser callback that raises an OCaml exception to verify per-finaliser exception isolation.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `arg` - Target value raised as exception payload.
///
/// # Returns
/// Never returns normally.
pub(super) extern "C" fn finaliser_raising_cb(_ds: *mut CamlDomainState, arg: i64) -> i64 {
    let _ = FINALISER_RUN_COUNT.fetch_add(10, Ordering::Relaxed);
    let _ = call_prim("%raise", &[arg]);
    tag_int(0)
}

/// `Memprof` `alloc_minor` callback returning `Some (Val_int 101)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_alloc` - 4-field `Memprof.allocation` record.
///
/// # Returns
/// `Some 101` (`1`-word tag-0 block).
pub(super) extern "C" fn memprof_alloc_minor_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
    let _ = MEMPROF_EVENT_MASK.fetch_or(1, Ordering::Relaxed);
    // SAFETY: Allocating `Some(101)` block.
    let some = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: 1-word block.
    unsafe { write_block_words_unchecked(some, &[tag_int(101).cast_unsigned()]) };
    some.raw().cast_signed()
}

/// `Memprof` `alloc_major` callback returning `Some (Val_int 202)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_alloc` - 4-field `Memprof.allocation` record.
///
/// # Returns
/// `Some 202`.
pub(super) extern "C" fn memprof_alloc_major_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
    let _ = MEMPROF_EVENT_MASK.fetch_or(2, Ordering::Relaxed);
    // SAFETY: Allocating `Some(202)` block.
    let some = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: 1-word block.
    unsafe { write_block_words_unchecked(some, &[tag_int(202).cast_unsigned()]) };
    some.raw().cast_signed()
}

/// `Memprof` `promote` callback returning `Some (Val_int 303)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_minor_payload` - Previously returned `'minor` payload.
///
/// # Returns
/// `Some 303`.
pub(super) extern "C" fn memprof_promote_cb(_ds: *mut CamlDomainState, _minor_payload: i64) -> i64 {
    let _ = MEMPROF_EVENT_MASK.fetch_or(4, Ordering::Relaxed);
    // SAFETY: Allocating `Some(303)` block.
    let some = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: 1-word block.
    unsafe { write_block_words_unchecked(some, &[tag_int(303).cast_unsigned()]) };
    some.raw().cast_signed()
}

/// `Memprof` `dealloc_minor` callback recording bit `8`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_minor_payload` - `'minor` payload.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn memprof_dealloc_minor_cb(
    _ds: *mut CamlDomainState,
    _minor_payload: i64,
) -> i64 {
    let _ = MEMPROF_EVENT_MASK.fetch_or(8, Ordering::Relaxed);
    tag_int(0)
}

/// `Memprof` `dealloc_major` callback recording bit `16`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_major_payload` - `'major` payload.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn memprof_dealloc_major_cb(
    _ds: *mut CamlDomainState,
    _major_payload: i64,
) -> i64 {
    let _ = MEMPROF_EVENT_MASK.fetch_or(16, Ordering::Relaxed);
    tag_int(0)
}

/// `Memprof` `alloc` callback returning `None` (`Val_int(0)`).
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_alloc` - Allocation record.
///
/// # Returns
/// `None` (`Val_int(0)`).
pub(super) const extern "C" fn memprof_none_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
    tag_int(0)
}

/// Signal handler closure recording receipt of an asynchronous signal.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_sig` - Tagged OCaml signal number.
///
/// # Returns
/// `Val_unit`.
pub(super) extern "C" fn async_signal_ocaml_cb(_ds: *mut CamlDomainState, _sig: i64) -> i64 {
    let prev = SIGNAL_CALLBACK_COUNT.fetch_add(1, Ordering::Relaxed);
    if prev == 0 {
        // Re-entrant `caml_process_pending_signals` with `SIGNAL_ACTION_PENDING = true` inside `IN_SIGNAL_HANDLER`:
        // SAFETY: Setting action pending and polling inside signal callback.
        unsafe {
            caml_set_action_pending();
            let _ = caml_process_pending_signals();
        }
    }
    tag_int(0)
}

/// Raising signal handler closure verifying uncaught exception propagation out of safepoint delivery.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `sig` - Tagged OCaml signal number.
///
/// # Returns
/// Never returns normally.
pub(super) extern "C" fn raising_signal_ocaml_cb(_ds: *mut CamlDomainState, sig: i64) -> i64 {
    // Build a 2-element backtrace array `[Val_int(0x1111), "non_int"]` so `%raise_with_backtrace` exercises both valid and non-int slots:
    // SAFETY: Allocating 2-word `raw_backtrace` array block.
    let bt_blk = from_c_val(unsafe { caml_alloc_shr(2, 0) });
    let str_elem = mk_str("skip").cast_unsigned();
    // SAFETY: Initializing 2 array elements.
    unsafe { write_block_words_unchecked(bt_blk, &[tag_int(0x1111).cast_unsigned(), str_elem]) };
    let _ = call_prim("%raise_with_backtrace", &[sig, bt_blk.raw().cast_signed()]);
    tag_int(0)
}

/// Custom `caml_scan_roots_hook` implementation exercising custom root scanning during minor/major GC.
///
/// # Arguments
/// * `action` - GC root visitor callback.
/// * `_flags` - `SCANNING_ONLY_YOUNG_VALUES` or `0`.
/// * `closure` - Opaque GC scan context (`NULL`).
/// * `_dom` - Active `*mut CamlDomainState`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn custom_scan_roots_hook_fn(
    action: CamlScanningAction,
    _flags: i32,
    closure: *mut c_void,
    _dom: *mut CamlDomainState,
) {
    let _ = HOOK_SCANNED_COUNT.fetch_add(1, Ordering::Relaxed);
    let slot_ptr = HOOK_STATIC_ROOT_SLOT.as_ptr();
    let cur_val = HOOK_STATIC_ROOT_SLOT.load(Ordering::Relaxed);
    // SAFETY: Exercising null-guard branches and valid static `CamlValue` slot on `scanning_action`.
    unsafe {
        action(ptr::null_mut(), 0, slot_ptr);
        action(closure, 0, ptr::null_mut());
        action(closure, cur_val, slot_ptr);
    }
}

/// Effect body capturing a callstack on the active fiber stack, performing effect `42`, and returning `(resumed + 10)`.
///
/// # Arguments
/// * `ds` - Domain state pointer.
/// * `_arg` - Initial unit argument.
///
/// # Returns
/// Tagged `resumed + 10`.
pub(super) extern "C" fn cross_domain_fiber_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _ = call_prim("caml_get_current_callstack", &[tag_int(8)]);
    let self_fid = SELF_FIBER_ID_SLOT.swap(0, Ordering::Relaxed);
    if self_fid != 0 {
        let _ = catch_caml_exception(|| {
            let _ = call_prim("%resume", &[self_fid, tag_int(0), tag_int(0), tag_int(0)]);
            RuntimeValue::UNIT
        });
    }
    // SAFETY: Performing algebraic effect `Val_int(42)` on an active `runstack` fiber.
    let resumed = unsafe { olang_rt_perform(ds.cast::<c_void>(), tag_int(42)) };
    let v = resumed >> 1;
    tag_int(v.saturating_add(10))
}

/// Value handler returning its argument unchanged.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `v` - Returned value.
///
/// # Returns
/// `v`.
pub(super) const extern "C" fn fiber_hv_id(_ds: *mut CamlDomainState, v: i64) -> i64 {
    v
}

/// Exception handler encoding `900 + exn` so `discontinue` across domains can be verified.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `exn` - Raised exception value.
///
/// # Returns
/// Tagged `999`.
pub(super) const extern "C" fn fiber_hx_999(_ds: *mut CamlDomainState, exn: i64) -> i64 {
    let _ = exn;
    tag_int(999)
}

/// Binary effect handler `(eff, k)` returning the suspended `Cont_tag` continuation `k` directly!
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_eff` - Performed effect value.
/// * `k` - Suspended `Cont_tag` continuation block.
///
/// # Returns
/// `k` (`Cont_tag` continuation).
pub(super) const extern "C" fn fiber_hf_return_cont(
    _ds: *mut CamlDomainState,
    _eff: i64,
    k: i64,
) -> i64 {
    k
}

/// Non-returning stub used to initialize synthetic `HostFiberArchPort` contexts.
///
/// # Arguments
/// * `_arg` - Bootstrap argument.
pub(super) extern "C" fn arch_export_import_stub(_arg: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Verifies multi-domain STW Major GC with a peer thread in `BlockingSection`, active domain count
/// restoration on thread exit (`caml_modify` fast path), `Gc.major_slice`, `Gc.set`/`get`/`counters`/`stat`,
/// `Obj.reachable_words`/`truncate`/`add_offset`, leak-free finalisers, and non-shading `Ephemeron.check_key`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn multidomain_major_gc_finalisers_ephemerons_and_obj_primitives() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    exercise_blocking_peer_and_domain_teardown()?;
    exercise_gc_control_counters_and_major_slices()?;
    exercise_finalisers_and_nonshading_ephemeron()?;
    exercise_obj_reachable_words_truncate_and_offset()
}

/// Spawns a registered foreign C thread parked in `BlockingSection`, runs multi-domain `Gc.full_major`
/// and `Gc.major_slice` without blocking, then joins the thread and verifies `caml_modify` fast-path recovery.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_blocking_peer_and_domain_teardown() -> OlangResult<()> {
    let entered_blocking = Arc::new(AtomicBool::new(false));
    let allow_exit = Arc::new(AtomicBool::new(false));
    let eb_clone = Arc::clone(&entered_blocking);
    let ae_clone = Arc::clone(&allow_exit);

    let peer = std::thread::spawn(move || -> OlangResult<()> {
        // SAFETY: First exercise unattached `poll_current_domain_stw_if_attached`, then register C thread
        // (twice to cover idempotent re-register!), allocate young scannable + non-scannable + infix-closure
        // blocks pointing to `MajorHeap`, release runtime back to `BlockingSection`, and unregister.
        unsafe {
            caml_register_custom_operations(&raw const TEST_MIN_CUSTOM_OPS);
            let _ = caml_c_thread_register();
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let maj_target = caml_alloc_shr(1, 0);
            let y_tuple = from_c_val(caml_alloc_small(2, 0));
            write_block_words_unchecked(
                y_tuple,
                &[maj_target.cast_unsigned(), tag_int(3).cast_unsigned()],
            );
            let _y_noscan = caml_alloc_small(1, u32::from(BlockTag::String.to_byte()));
            let y_cl = from_c_val(caml_alloc_small(5, u32::from(BlockTag::Closure.to_byte())));
            let inf_hdr =
                GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
            write_block_words_unchecked(y_cl, &[0x1000, 3, inf_hdr, 0x2000, 3]);
            check(y_tuple.raw() != 0, "peer young alloc")?;
            caml_release_runtime_system();
            eb_clone.store(true, Ordering::Release);
            while !ae_clone.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let _ = caml_c_thread_unregister();
        }
        Ok(())
    });

    while !entered_blocking.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    // While `peer` is attached (`active_thread_domain_count() == 2`), verify `caml_modify` promotes
    // major<-young writes and leaves young<-young / major<-immediate writes fast:
    // SAFETY: Valid major and young block field slots on the main mutator domain.
    unsafe {
        let maj_box = from_c_val(caml_alloc_shr(1, 0));
        let yng_box = from_c_val(caml_alloc_small(1, 0));
        let yng_child = caml_alloc_small(1, 0);
        caml_modify(yng_box.as_block_ptr()?.cast::<i64>(), yng_child);
        caml_modify(maj_box.as_block_ptr()?.cast::<i64>(), tag_int(7));
        caml_modify(maj_box.as_block_ptr()?.cast::<i64>(), yng_child);
    }
    let _ = call_prim("caml_gc_major_slice", &[tag_int(64)]);
    let _ = call_prim("caml_gc_full_major", &[]);
    allow_exit.store(true, Ordering::Release);
    // SAFETY: Release STW participation while joining OS worker thread.
    unsafe { caml_release_runtime_system() };
    let peer_res = peer.join();
    unsafe { caml_acquire_runtime_system() };
    peer_res.map_err(|_| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("peer thread panicked"),
    })??;

    // After peer exits, `caml_modify` must take the fast single-domain remembered-set path without forcing minor GC:
    // SAFETY: Allocating major container + young child and mutating via `caml_modify`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let maj = from_c_val(caml_alloc_shr(1, 0));
        let yng = caml_alloc_small(1, 0);
        let ptr_before = (*ds).young_ptr;
        caml_modify(maj.as_block_ptr()?.cast::<i64>(), yng);
        check(
            (*ds).young_ptr == ptr_before,
            "caml_modify stays in fast remembered-set mode after secondary thread exit",
        )
    }
}

/// Exercises `Gc.get`, `Gc.set`, `Gc.counters`, `Gc.minor_words`, `Gc.stat`, `Gc.quick_stat`,
/// `caml_runtime_parameters`, and lossless `u64 <-> f64` helpers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_gc_control_counters_and_major_slices() -> OlangResult<()> {
    record_retired_domain_minor_stats(12, 4, 1);
    let (r_min, r_prom, r_col) = retired_domain_minor_totals();
    check(r_min >= 12 && r_prom >= 4 && r_col >= 1, "retired stats")?;

    // Exercise >53-bit `u64_to_f64` round-to-nearest-even and `f64_nonneg_trunc_to_u64` branches:
    let big_tie_odd = (1_u64 << 54) | 0b110;
    let big_sticky = (1_u64 << 55) | 0b101;
    check(
        u64_to_f64(0).to_bits() == 0.0_f64.to_bits()
            && (u64_to_f64(42) - 42.0).abs() < f64::EPSILON
            && u64_to_f64(big_tie_odd) > 0.0
            && u64_to_f64(big_sticky) > 0.0
            && f64_nonneg_trunc_to_u64(-5.0) == 0
            && f64_nonneg_trunc_to_u64(f64::NAN) == 0
            && f64_nonneg_trunc_to_u64(0.25) == 0
            && f64_nonneg_trunc_to_u64(12.75) == 12
            && f64_nonneg_trunc_to_u64(1.0e17) > 0
            && f64_nonneg_trunc_to_u64(1.0e30) == u64::MAX,
        "u64_to_f64 and f64_nonneg_trunc_to_u64 edge cases",
    )?;

    let gc_params = call_prim("caml_gc_get", &[]);
    let _ = call_prim("caml_gc_set", &[gc_params]);
    let bad_set = catch_caml_exception(|| {
        let _ = call_prim("caml_gc_set", &[tag_int(0)]);
        RuntimeValue::UNIT
    });
    check(matches!(bad_set, ArchCatchOutcome::Raised(_)), "gc_set imm")?;

    // Allocate young blocks (some dead, one promoted) so `minor_words > promoted_words`:
    // SAFETY: Young allocations and minor GC.
    unsafe {
        let _ = caml_alloc_small(8, 0);
        let _ = caml_alloc_small(8, 0);
    }
    let _ = call_prim("caml_gc_minor", &[]);
    let counters_tuple = RuntimeValue::from_raw(call_prim("caml_gc_counters", &[]).cast_unsigned());
    // SAFETY: `counters_tuple` is a 3-field tuple `(minor_words, promoted_words, major_words)` of `Double_tag`.
    unsafe {
        let min_w = counters_tuple.read_field(0)?.read_double()?;
        let prom_w = counters_tuple.read_field(1)?.read_double()?;
        let maj_w = counters_tuple.read_field(2)?.read_double()?;
        check(
            min_w >= prom_w && min_w > 0.0 && maj_w > 0.0,
            "Gc.counters minor_words >= promoted_words > 0",
        )?;
    }
    let _ = call_prim("caml_gc_minor_words", &[]);
    let _ = call_prim("caml_gc_stat", &[]);
    let _ = call_prim("caml_gc_quick_stat", &[]);
    let _ = call_prim("caml_runtime_parameters", &[]);
    let _ = call_prim("caml_gc_major_slice", &[tag_int(0)]);
    let _ = call_prim("caml_gc_major_slice", &[tag_int(32)]);
    let _ = call_prim("caml_gc_major", &[]);
    Ok(())
}

/// Allocates unrooted finaliser targets and ephemeron key/data in a separate non-inlined stack frame
/// so unoptimized debug temporaries lie strictly below caller `SP` when `Gc.major_slice` runs.
///
/// # Arguments
/// * `eph_root` - Rooted ephemeron handle.
/// * `cb_ok` - Normal finaliser callback closure.
/// * `cb_raise` - Exception-raising finaliser callback closure.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[inline(never)]
pub(super) fn setup_unrooted_finalisers_and_ephemeron(
    eph_root: CamlValue,
    cb_ok: CamlValue,
    cb_raise: CamlValue,
) -> OlangResult<()> {
    // SAFETY: Allocating dead blocks for finalisers and ephemeron key/data in transient stack frame.
    let t1 = unsafe { caml_alloc_shr(2, 0) };
    let t2 = unsafe { caml_alloc_shr(2, 0) };
    let t3 = unsafe { caml_alloc_shr(2, 0) };
    let ekey = unsafe { caml_alloc_shr(2, 0) };
    let edata = unsafe { caml_alloc_shr(2, 0) };
    let _ = call_prim("caml_final_register", &[cb_raise, t1]);
    let _ = call_prim("caml_final_register", &[cb_ok, t2]);
    let _ = call_prim("caml_final_register_called_without_value", &[cb_ok, t3]);
    let _ = call_prim("caml_ephemeron_set_key", &[eph_root, tag_int(0), ekey]);
    let _ = call_prim("caml_ephemeron_set_data", &[eph_root, edata]);
    check(
        call_prim("caml_ephemeron_check_key", &[eph_root, tag_int(0)]) == tag_int(1)
            && call_prim("caml_ephemeron_check_data", &[eph_root]) == tag_int(1),
        "ephemeron key & data present before Major GC",
    )
}

/// Zeroes transient stack memory and caller-saved argument/return registers below caller `SP` so
/// unoptimized debug-mode conservative C-stack GC scanning never observes stale pointers vacated by
/// [`setup_unrooted_finalisers_and_ephemeron`].
///
/// # Arguments
/// * `a0` - Zeroed register-clobber argument 0.
/// * `a1` - Zeroed register-clobber argument 1.
/// * `a2` - Zeroed register-clobber argument 2.
/// * `a3` - Zeroed register-clobber argument 3.
/// * `a4` - Zeroed register-clobber argument 4.
/// * `a5` - Zeroed register-clobber argument 5.
///
/// # Returns
/// `0` after overwriting a `4 KiB` stack frame buffer through `black_box`.
#[inline(never)]
pub(super) fn scrub_dead_transient_stack_slots(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> u64 {
    let mut zeros = [0_u64; 512];
    for slot in &mut zeros {
        *slot = std::hint::black_box(0_u64);
    }
    let _ = std::hint::black_box(&zeros);
    std::hint::black_box(a0 | a1 | a2 | a3 | a4 | a5)
}

/// Exercises leak-free `Gc.finalise`, `Gc.finalise_last`, exception-isolated finalisers,
/// `caml_final_release`, and non-shading `caml_ephemeron_check_key` / `caml_ephemeron_check_data`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_finalisers_and_nonshading_ephemeron() -> OlangResult<()> {
    FINALISER_RUN_COUNT.store(0, Ordering::Relaxed);
    let cb_ok = mk_closure(fn_u64_1(finaliser_ok_cb), 1);
    let cb_raise = mk_closure(fn_u64_1(finaliser_raising_cb), 1);

    let mut eph_root: CamlValue = call_prim("caml_ephemeron_create", &[tag_int(1)]);
    unsafe { caml_register_global_root(&raw mut eph_root) };

    setup_unrooted_finalisers_and_ephemeron(eph_root, cb_ok, cb_raise)?;
    let _ = std::hint::black_box(scrub_dead_transient_stack_slots(0, 0, 0, 0, 0, 0));

    // Start an incremental slice, check key mid-cycle (must NOT shade/darken dead `ekey`!), then finish Major GC:
    let _ = call_prim("caml_gc_major_slice", &[tag_int(1)]);
    let _ = call_prim("caml_ephemeron_check_key", &[eph_root, tag_int(0)]);
    let _ = call_prim("caml_ephemeron_check_data", &[eph_root]);
    let _ = call_prim("caml_gc_full_major", &[]);
    let _ = call_prim("caml_final_release", &[]);

    let key_after = call_prim("caml_ephemeron_check_key", &[eph_root, tag_int(0)]);
    let data_after = call_prim("caml_ephemeron_check_data", &[eph_root]);
    // SAFETY: Unregistering `eph_root`.
    unsafe { caml_remove_global_root(&raw mut eph_root) };

    check(
        FINALISER_RUN_COUNT.load(Ordering::Relaxed) >= 12
            && key_after == tag_int(0)
            && data_after == tag_int(0),
        "all finalisers ran (isolating raised exn) and check_key did not shade dead ephemeron key",
    )
}

/// Exercises `caml_obj_reachable_words`, `caml_obj_truncate`, and `caml_obj_add_offset`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_obj_reachable_words_truncate_and_offset() -> OlangResult<()> {
    check(
        call_prim("caml_obj_reachable_words", &[tag_int(5)]) == tag_int(0),
        "immediate reachable_words == 0",
    )?;
    // SAFETY: Constructing a cyclic graph containing tuple, string, double, closure, and multi-closure with infix.
    unsafe {
        let s = mk_str("hello");
        let d = caml_copy_double(3.5);
        let i64b = caml_copy_int64(99);
        let cl = mk_closure(fn_u64_1(fiber_hv_id), 1);

        let packed_info = (((5_u64 << 32) | 1_u64) << 1) | 1_u64;
        let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        let multi_cl = from_c_val(caml_alloc_shr(6, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(
            multi_cl,
            &[
                fn_u64_1(fiber_hv_id),
                packed_info,
                infix_hdr,
                fn_u64_1(fiber_hv_id),
                packed_info,
                s.cast_unsigned(),
            ],
        );
        let infix_rv = RuntimeValue::from_block_ptr(multi_cl.as_block_ptr()?.add(3))?;

        let cyc = from_c_val(caml_alloc_shr(6, 0));
        write_block_words_unchecked(
            cyc,
            &[
                s.cast_unsigned(),
                d.cast_unsigned(),
                i64b.cast_unsigned(),
                cl.cast_unsigned(),
                infix_rv.raw(),
                cyc.raw(),
            ],
        );
        let rw = RuntimeValue::from_raw(
            call_prim("caml_obj_reachable_words", &[cyc.raw().cast_signed()]).cast_unsigned(),
        )
        .to_int63()?
        .raw();
        check(rw >= 18, "graph-traversing Obj.reachable_words")?;

        let off_rv = call_prim(
            "caml_obj_add_offset",
            &[multi_cl.raw().cast_signed(), tag_int(24)],
        );
        check(
            off_rv == infix_rv.raw().cast_signed()
                && call_prim(
                    "caml_obj_add_offset",
                    &[multi_cl.raw().cast_signed(), tag_int(0)],
                ) == multi_cl.raw().cast_signed(),
            "caml_obj_add_offset interior Infix_tag resolution",
        )?;
        for bad_off in [
            [tag_int(0), tag_int(8)],
            [multi_cl.raw().cast_signed(), tag_int(-8)],
            [multi_cl.raw().cast_signed(), tag_int(3)],
            [multi_cl.raw().cast_signed(), tag_int(999)],
        ] {
            let r = catch_caml_exception(|| {
                let _ = call_prim("caml_obj_add_offset", &bad_off);
                RuntimeValue::UNIT
            });
            check(matches!(r, ArchCatchOutcome::Raised(_)), "add_offset trap")?;
        }

        let tr_blk = from_c_val(caml_alloc_shr(4, 0));
        let _ = call_prim(
            "caml_obj_truncate",
            &[tr_blk.raw().cast_signed(), tag_int(2)],
        );
        check(
            tr_blk.read_header()?.wosize_words == 2,
            "Obj.truncate shrunk wosize",
        )?;
        for bad_tr in [
            [tag_int(1), tag_int(1)],
            [tr_blk.raw().cast_signed(), tag_int(0)],
            [tr_blk.raw().cast_signed(), tag_int(5)],
            [s, tag_int(1)],
        ] {
            let r = catch_caml_exception(|| {
                let _ = call_prim("caml_obj_truncate", &bad_tr);
                RuntimeValue::UNIT
            });
            check(matches!(r, ArchCatchOutcome::Raised(_)), "truncate trap")?;
        }
    }
    Ok(())
}

/// Builds a 5-field `Gc.Memprof.tracker` record `{ alloc_minor; alloc_major; promote; dealloc_minor; dealloc_major }`.
///
/// # Arguments
/// * `use_none` - When `true`, binds `alloc_minor` and `alloc_major` to `None`-returning callbacks.
///
/// # Returns
/// Raw `i64` tracker block value.
pub(super) fn build_memprof_tracker(use_none: bool) -> i64 {
    let alloc_minor_fn = if use_none {
        mk_closure(fn_u64_1(memprof_none_cb), 1)
    } else {
        mk_closure(fn_u64_1(memprof_alloc_minor_cb), 1)
    };
    let alloc_major_fn = if use_none {
        mk_closure(fn_u64_1(memprof_none_cb), 1)
    } else {
        mk_closure(fn_u64_1(memprof_alloc_major_cb), 1)
    };
    let promote_fn = mk_closure(fn_u64_1(memprof_promote_cb), 1);
    let dead_minor_fn = mk_closure(fn_u64_1(memprof_dealloc_minor_cb), 1);
    let dead_major_fn = mk_closure(fn_u64_1(memprof_dealloc_major_cb), 1);
    // SAFETY: Allocating 5-word tag-0 `tracker` record.
    let trk = from_c_val(unsafe { caml_alloc_shr(5, 0) });
    // SAFETY: Initializing 5 fields.
    unsafe {
        write_block_words_unchecked(
            trk,
            &[
                alloc_minor_fn.cast_unsigned(),
                alloc_major_fn.cast_unsigned(),
                promote_fn.cast_unsigned(),
                dead_minor_fn.cast_unsigned(),
                dead_major_fn.cast_unsigned(),
            ],
        );
    }
    trk.raw().cast_signed()
}

/// Allocates one unrooted young block, one unrooted major block, and one `Marshal` roundtrip
/// inside a transient non-inlined stack frame so those blocks lie strictly below caller `SP` when GC runs.
#[inline(never)]
pub(super) fn alloc_unrooted_memprof_samples() {
    // SAFETY: Unrooted young, major, and Marshal allocations that become unreachable once this frame returns.
    unsafe {
        let _dead_young = caml_alloc_small(3, 0);
        let _dead_major = caml_alloc_shr(4, 0);
        let m_bytes = caml_output_value_to_bytes(mk_str("memprof_marshal"), tag_int(0));
        let _ = caml_input_value_from_bytes(m_bytes, tag_int(0));
    }
}

/// Allocates and registers a global-rooted young block in a transient stack frame so it promotes on minor GC
/// and later dies on major GC once `caml_remove_global_root` is called.
///
/// # Arguments
/// * `root_slot` - Caller-owned global-root slot.
#[inline(never)]
pub(super) fn alloc_rooted_young_for_memprof(root_slot: *mut CamlValue) {
    // SAFETY: Writing freshly allocated young block into `root_slot` and registering as a global root.
    unsafe {
        root_slot.write(caml_alloc_small(3, 0));
        caml_register_global_root(root_slot);
    }
}
