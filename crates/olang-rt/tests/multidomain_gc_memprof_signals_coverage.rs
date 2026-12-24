// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for multi-domain Major GC, `Gc.Memprof`, finalisers, cross-domain fibers,
//! async POSIX signals, backtraces, `caml_stat_*`, and `caml_scan_roots_hook`.

use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{
    ArchCatchOutcome, HostFiberArchPort, MIN_FIBER_STACK_BYTES, extract_machine_context_fp,
    extract_machine_context_sp,
};
use olang_rt::compare::CustomOperations;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::backtrace::{
    BacktraceDebugEntry, ensure_nonempty_callstack_pcs, register_backtrace_debug_entry,
    walk_fp_chain_within_ranges,
};
use olang_rt::ffi::memprof::{
    f64_nonneg_trunc_to_u64, record_retired_domain_minor_stats, retired_domain_minor_totals,
    u64_to_f64,
};
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::{
    caml_input_value_from_bytes, caml_output_value_to_bytes, olang_rt_call_gc, olang_rt_perform,
};
use olang_rt::ffi::signals::{
    caml_process_pending_signals, caml_record_signal, caml_set_action_pending,
    convert_ocaml_signal_number, record_os_signal_from_trampoline, rev_convert_signal_number,
};
use olang_rt::ffi::{
    CamlScanningAction, CamlValue, ScanRootsHookCell, caml_acquire_runtime_system,
    caml_alloc_custom, caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_small,
    caml_c_thread_register, caml_c_thread_unregister, caml_copy_double, caml_copy_int32,
    caml_copy_int64, caml_domain_state_ptr, caml_modify, caml_register_custom_operations,
    caml_register_global_root, caml_release_runtime_system, caml_remove_global_root,
    caml_scan_roots_hook, caml_stat_alloc, caml_stat_alloc_noexc, caml_stat_free, caml_stat_resize,
    caml_stat_resize_noexc, caml_stat_strdup, catch_caml_exception, from_c_val,
    write_block_words_unchecked,
};
use olang_rt::gc_major::{EphemeronId, MajorHeap};
use olang_rt::gc_minor::{FrametableDescriptor, FrametableRegistry};
use olang_rt::ports::{FiberArchPort, HostMemoryPort, OsMemoryPort, StackContextId};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

/// Counter incremented by custom finaliser callbacks.
static FINALISER_RUN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by `Gc.Memprof` allocation/promotion/deallocation tracker callbacks.
static MEMPROF_EVENT_MASK: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented when the asynchronous OCaml signal callback fires.
static SIGNAL_CALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global slot scanned via `caml_scan_roots_hook`.
static HOOK_SCANNED_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Static root cell whose pointer is passed to `scanning_action` by [`custom_scan_roots_hook_fn`].
static HOOK_STATIC_ROOT_SLOT: AtomicI64 = AtomicI64::new(15);

/// Active child fiber ID passed once to [`cross_domain_fiber_body`] to test self-resume rejection.
static SELF_FIBER_ID_SLOT: AtomicI64 = AtomicI64::new(0);

/// Session ID passed to [`memprof_self_discard_cb`] so the callback stops & discards its own session mid-sample.
static SELF_DISCARD_SID_SLOT: AtomicI64 = AtomicI64::new(0);

/// Minimal `CustomOperations` table used to exercise unattached `with_global_inner` and `MemprofAllocSource::Custom`.
static TEST_MIN_CUSTOM_OPS: CustomOperations = CustomOperations {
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
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Converts a unary OCaml C closure function pointer to `u64` without `as` casts.
///
/// # Arguments
/// * `func` - Unary closure function pointer.
///
/// # Returns
/// 64-bit code address.
fn fn_u64_1(func: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> u64 {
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
fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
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
fn mk_str(text: &str) -> i64 {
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
fn call_prim(prim: &str, params: &[i64]) -> i64 {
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
fn mk_closure(code_u64: u64, arity: u64) -> i64 {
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
extern "C" fn finaliser_ok_cb(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
extern "C" fn finaliser_raising_cb(_ds: *mut CamlDomainState, arg: i64) -> i64 {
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
extern "C" fn memprof_alloc_minor_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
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
extern "C" fn memprof_alloc_major_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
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
extern "C" fn memprof_promote_cb(_ds: *mut CamlDomainState, _minor_payload: i64) -> i64 {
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
extern "C" fn memprof_dealloc_minor_cb(_ds: *mut CamlDomainState, _minor_payload: i64) -> i64 {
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
extern "C" fn memprof_dealloc_major_cb(_ds: *mut CamlDomainState, _major_payload: i64) -> i64 {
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
const extern "C" fn memprof_none_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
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
extern "C" fn async_signal_ocaml_cb(_ds: *mut CamlDomainState, _sig: i64) -> i64 {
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
extern "C" fn raising_signal_ocaml_cb(_ds: *mut CamlDomainState, sig: i64) -> i64 {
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
unsafe extern "C" fn custom_scan_roots_hook_fn(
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
extern "C" fn cross_domain_fiber_body(ds: *mut CamlDomainState, _arg: i64) -> i64 {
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
const extern "C" fn fiber_hv_id(_ds: *mut CamlDomainState, v: i64) -> i64 {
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
const extern "C" fn fiber_hx_999(_ds: *mut CamlDomainState, exn: i64) -> i64 {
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
const extern "C" fn fiber_hf_return_cont(_ds: *mut CamlDomainState, _eff: i64, k: i64) -> i64 {
    k
}

/// Non-returning stub used to initialize synthetic `HostFiberArchPort` contexts.
///
/// # Arguments
/// * `_arg` - Bootstrap argument.
extern "C" fn arch_export_import_stub(_arg: usize) -> ! {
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
fn multidomain_major_gc_finalisers_ephemerons_and_obj_primitives() -> OlangResult<()> {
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
fn exercise_blocking_peer_and_domain_teardown() -> OlangResult<()> {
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
fn exercise_gc_control_counters_and_major_slices() -> OlangResult<()> {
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
fn setup_unrooted_finalisers_and_ephemeron(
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
fn scrub_dead_transient_stack_slots(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> u64 {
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
fn exercise_finalisers_and_nonshading_ephemeron() -> OlangResult<()> {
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
fn exercise_obj_reachable_words_truncate_and_offset() -> OlangResult<()> {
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
fn build_memprof_tracker(use_none: bool) -> i64 {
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
fn alloc_unrooted_memprof_samples() {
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
fn alloc_rooted_young_for_memprof(root_slot: *mut CamlValue) {
    // SAFETY: Writing freshly allocated young block into `root_slot` and registering as a global root.
    unsafe {
        root_slot.write(caml_alloc_small(3, 0));
        caml_register_global_root(root_slot);
    }
}

/// Covers statistical `Gc.Memprof` (`start`, `stop`, `discard`) across minor promotion, minor death,
/// major sweep, `Marshal` allocations, `None` trackers, and invalid-argument traps.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn memprof_statistical_sampling_lifecycle_and_faults() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    MEMPROF_EVENT_MASK.store(0, Ordering::Relaxed);
    let tracker = build_memprof_tracker(false);
    // SAFETY: Boxing sampling rates (`1.0`, `-0.5`, `2.0`).
    let (rate_one, rate_neg, rate_two, rate_low) = unsafe {
        (
            caml_copy_double(1.0),
            caml_copy_double(-0.5),
            caml_copy_double(2.0),
            caml_copy_double(0.1),
        )
    };

    for bad_args in [
        [rate_neg, tag_int(4), tracker],
        [rate_two, tag_int(4), tracker],
        [rate_one, tag_int(-1), tracker],
        [rate_one, tag_int(4), tag_int(0)],
    ] {
        let r = catch_caml_exception(|| {
            let _ = call_prim("caml_memprof_start", &bad_args);
            RuntimeValue::UNIT
        });
        check(
            matches!(r, ArchCatchOutcome::Raised(_)),
            "memprof bad start",
        )?;
    }

    // Low-rate session accumulating fractional words `< 1.0`, plus `None` tracker return:
    let none_trk = build_memprof_tracker(true);
    let s0 = call_prim("caml_memprof_start", &[rate_low, tag_int(4), none_trk]);
    // SAFETY: Small allocations triggering `< 1.0` fractional accumulation and `None` return.
    unsafe {
        let _ = caml_alloc_small(1, 0);
        let _ = caml_alloc_shr(12, 0);
    }
    // Double-start while running must raise `Failure`, and discard while running must raise `Failure`:
    check(
        matches!(
            catch_caml_exception(|| {
                let _ = call_prim("caml_memprof_start", &[rate_one, tag_int(4), none_trk]);
                RuntimeValue::UNIT
            }),
            ArchCatchOutcome::Raised(_)
        ) && matches!(
            catch_caml_exception(|| {
                let _ = call_prim("caml_memprof_discard", &[s0]);
                RuntimeValue::UNIT
            }),
            ArchCatchOutcome::Raised(_)
        ),
        "double start & discard-while-running traps",
    )?;
    let _ = call_prim("caml_memprof_stop", &[]);
    let _ = call_prim("caml_memprof_discard", &[s0]);
    let _ = call_prim("caml_memprof_discard", &[]);

    // Full lifecycle at `sampling_rate = 1.0`:
    let sess = call_prim("caml_memprof_start", &[rate_one, tag_int(8), tracker]);
    let mut promoted_root: CamlValue = 1;
    alloc_rooted_young_for_memprof(&raw mut promoted_root);
    alloc_unrooted_memprof_samples();
    let _ = call_prim("caml_gc_minor", &[]);
    // SAFETY: Unregistering and scrubbing `promoted_root` so it dies on the upcoming `caml_gc_full_major`.
    unsafe {
        caml_remove_global_root(&raw mut promoted_root);
        ptr::write_volatile(&raw mut promoted_root, 1);
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    let _ = call_prim("caml_memprof_stop", &[]);
    let _ = call_prim("caml_memprof_discard", &[sess]);

    let mask = MEMPROF_EVENT_MASK.load(Ordering::Relaxed);
    check(
        (mask & 1) != 0
            && (mask & 2) != 0
            && (mask & 4) != 0
            && (mask & 8) != 0
            && (mask & 16) != 0,
        &format!("Memprof mask={mask:#07b} expected 0b11111"),
    )
}

/// Exercises cross-domain continuation migration (suspend on Domain A, resume & discontinue on Domain B),
/// `caml_get_continuation_callstack`, and `HostFiberArchPort::{export_and_remove_context, import_context}`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn cross_domain_continuation_migration_and_arch_context_portability() -> OlangResult<()> {
    let arch = HostFiberArchPort::new();
    check(
        arch.export_and_remove_context(StackContextId(777)).is_err(),
        "export missing ctx",
    )?;
    let stk = HostMemoryPort.allocate_arena(MIN_FIBER_STACK_BYTES, 16)?;
    let cid =
        arch.init_stack_context(stk.base_ptr(), stk.byte_len(), arch_export_import_stub, 0)?;
    let exported = arch.export_and_remove_context(cid)?;
    check(
        extract_machine_context_sp(&exported) != 0 && extract_machine_context_fp(&exported) == 0,
        "extract sp/fp from exported MachineContext",
    )?;
    let arch2 = HostFiberArchPort::new();
    let imported_id = arch2.import_context(exported);
    arch2.destroy_context(imported_id)?;
    // SAFETY: Context destroyed before releasing stack arena.
    unsafe { HostMemoryPort.release_arena(stk)? };

    let _ = unsafe { caml_domain_state_ptr() };
    let body_cl = mk_closure(fn_u64_1(cross_domain_fiber_body), 1);
    let hv = mk_closure(fn_u64_1(fiber_hv_id), 1);
    let hx = mk_closure(fn_u64_1(fiber_hx_999), 1);
    let hf = mk_closure(fn_u64_2(fiber_hf_return_cont), 2);

    // Suspend two continuations `k_resume` and `k_disc` on Domain 0 via `caml_alloc_stack` + `%resume`:
    let s1 = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f1 = call_prim("caml_continuation_use", &[s1]);
    SELF_FIBER_ID_SLOT.store(f1, Ordering::Relaxed);
    let mut k_resume = call_prim("%resume", &[f1, body_cl, tag_int(0), tag_int(0)]);
    let s2 = call_prim("caml_alloc_stack", &[hv, hx, hf]);
    let f2 = call_prim("caml_continuation_use", &[s2]);
    let mut k_disc = call_prim("%resume", &[f2, body_cl, tag_int(0), tag_int(0)]);
    // Inspect continuation callstack before consumption:
    let cs_live = call_prim("caml_get_continuation_callstack", &[k_resume, tag_int(16)]);
    check(cs_live != 0, "live continuation callstack")?;

    // Pin both continuations as global roots while migrating them to a secondary OS thread / domain!
    // SAFETY: Registering stack slots until worker thread joins.
    unsafe {
        caml_register_global_root(&raw mut k_resume);
        caml_register_global_root(&raw mut k_disc);
    }
    let resume_cont_word = k_resume;
    let abort_cont_word = k_disc;
    let id_fn = hv;
    let migrator = std::thread::spawn(move || -> OlangResult<(i64, i64, i64)> {
        // SAFETY: Attaching secondary thread domain and resuming/discontinuing migrated continuations.
        unsafe {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let raw_f1 = call_prim("caml_continuation_use", &[resume_cont_word]);
            let res1 = call_prim("%resume", &[raw_f1, id_fn, tag_int(32), tag_int(0)]);
            let raw_f2 = call_prim("caml_continuation_use", &[abort_cont_word]);
            let raiser = mk_closure(fn_u64_1(finaliser_raising_cb), 1);
            let res2 = call_prim("%resume", &[raw_f2, raiser, tag_int(7), tag_int(0)]);
            let cs_dead = call_prim(
                "caml_get_continuation_callstack",
                &[resume_cont_word, tag_int(8)],
            );
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
            Ok((res1, res2, cs_dead))
        }
    });
    // SAFETY: Release STW mutator participation while blocked joining secondary OS domain thread.
    unsafe { caml_release_runtime_system() };
    let join_res = migrator.join();
    unsafe { caml_acquire_runtime_system() };
    let (r1, r2, cs_dead) = join_res.map_err(|_| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("migrator thread panicked"),
    })??;
    // SAFETY: Unregistering global roots.
    unsafe {
        caml_remove_global_root(&raw mut k_resume);
        caml_remove_global_root(&raw mut k_disc);
    }
    check(
        r1 == tag_int(42) && r2 == tag_int(999) && cs_dead != 0,
        "cross-domain continuation resume (32 + 10 = 42) and discontinue (999) succeeded",
    )
}

/// Covers `signals.rs`, `backtrace.rs`, `caml_stat_*`, and `caml_scan_roots_hook`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn async_posix_signals_backtraces_stat_alloc_and_scan_roots_hook() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    exercise_signals_and_safepoint_delivery()?;
    exercise_backtraces_and_fp_walker()?;
    exercise_stat_alloc_and_scan_roots_hook()
}

/// Exercises all virtual/OS signal conversions, `caml_install_signal_handler`, real POSIX `SIGUSR1`
/// trampoline delivery, `caml_record_signal`, `caml_set_action_pending`, and raising signal handlers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_signals_and_safepoint_delivery() -> OlangResult<()> {
    for virt in -28_i64..=-1_i64 {
        let os_s = convert_ocaml_signal_number(virt).ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("unmapped virtual signal {virt}"),
        })?;
        check(rev_convert_signal_number(os_s) <= -1, "rev_convert virtual")?;
    }
    check(
        convert_ocaml_signal_number(0).is_none()
            && convert_ocaml_signal_number(199).is_none()
            && convert_ocaml_signal_number(-99).is_none()
            && convert_ocaml_signal_number(31) == Some(31)
            && rev_convert_signal_number(62) == 62,
        "signal conversion boundary cases",
    )?;

    SIGNAL_CALLBACK_COUNT.store(0, Ordering::Relaxed);
    let h_cb = mk_closure(fn_u64_1(async_signal_ocaml_cb), 1);
    // `Signal_handle cb` is `Block(0, [cb])`:
    // SAFETY: Allocating 1-word `Signal_handle` variant block.
    let sig_handle_blk = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Writing `h_cb` into field 0.
    unsafe { write_block_words_unchecked(sig_handle_blk, &[h_cb.cast_unsigned()]) };

    // Install `Signal_ignore` (`Val_int(1)`), then `Signal_handle`, then replace with `Signal_handle` (returns `Block(0, [old])`):
    let prev0 = call_prim("caml_install_signal_handler", &[tag_int(-12), tag_int(1)]);
    let prev1 = call_prim(
        "caml_install_signal_handler",
        &[tag_int(-12), sig_handle_blk.raw().cast_signed()],
    );
    let prev2 = call_prim(
        "caml_install_signal_handler",
        &[tag_int(-12), sig_handle_blk.raw().cast_signed()],
    );
    check(
        prev0 == tag_int(0)
            && prev1 == tag_int(1)
            && !RuntimeValue::from_raw(prev2.cast_unsigned()).is_immediate(),
        "caml_install_signal_handler previous behavior return values",
    )?;

    // Deliver real POSIX `SIGUSR1` (`-12`) via `libc::raise(libc::SIGUSR1)` -> `posix_async_signal_trampoline`:
    #[cfg(unix)]
    {
        // SAFETY: `SIGUSR1` is currently handled by `posix_async_signal_trampoline`.
        let _ = unsafe { libc::raise(libc::SIGUSR1) };
    }
    // SAFETY: Polling safepoint via `olang_rt_call_gc` and `caml_process_pending_signals`.
    unsafe {
        caml_set_action_pending();
        olang_rt_call_gc(ptr::null_mut(), 8);
        caml_record_signal(-12);
        let _ = caml_process_pending_signals();
    }
    check(
        SIGNAL_CALLBACK_COUNT.load(Ordering::Relaxed) >= 2,
        "POSIX SIGUSR1 trampoline + caml_record_signal delivered at safepoint",
    )?;

    // Test raising signal handler propagation across `catch_caml_exception`:
    let r_cb = mk_closure(fn_u64_1(raising_signal_ocaml_cb), 1);
    // SAFETY: Allocating `Signal_handle(r_cb)`.
    let r_blk = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Writing `r_cb`.
    unsafe { write_block_words_unchecked(r_blk, &[r_cb.cast_unsigned()]) };
    let _ = call_prim(
        "caml_install_signal_handler",
        &[tag_int(-13), r_blk.raw().cast_signed()],
    );
    let raised_sig = catch_caml_exception(|| {
        // SAFETY: Enqueueing `-13` (`SIGUSR2`) and processing pending signals.
        unsafe {
            caml_record_signal(-13);
            let _ = caml_process_pending_signals();
        }
        RuntimeValue::UNIT
    });
    check(
        matches!(raised_sig, ArchCatchOutcome::Raised(_)),
        "exception raised in signal handler propagates cleanly",
    )?;

    // Restore `Signal_default` (`Val_int(0)`) on `-12` and `-13`, and verify invalid signal/action traps:
    let _ = call_prim("caml_install_signal_handler", &[tag_int(-12), tag_int(0)]);
    let _ = call_prim("caml_install_signal_handler", &[tag_int(-13), tag_int(0)]);
    for bad in [
        [tag_int(0), tag_int(0)],
        [tag_int(-12), tag_int(9)],
        [tag_int(-7), tag_int(1)], // SIGKILL cannot be ignored!
    ] {
        let r = catch_caml_exception(|| {
            let _ = call_prim("caml_install_signal_handler", &bad);
            RuntimeValue::UNIT
        });
        check(
            matches!(r, ArchCatchOutcome::Raised(_)),
            "invalid signal trap",
        )?;
    }
    Ok(())
}

/// Exercises `caml_record_backtrace`, `caml_backtrace_status`, `caml_get_exception_raw_backtrace`,
/// `caml_get_current_callstack`, `register_backtrace_debug_entry`, `caml_resolve_raw_backtrace_slot`,
/// and all `walk_fp_chain_within_ranges` boundary conditions.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_backtraces_and_fp_walker() -> OlangResult<()> {
    let _ = call_prim("caml_record_backtrace", &[tag_int(1)]);
    check(
        call_prim("caml_backtrace_status", &[]) == tag_int(1),
        "backtrace enabled",
    )?;
    let _ = catch_caml_exception(|| {
        let _ = call_prim("%raise", &[tag_int(55)]);
        RuntimeValue::UNIT
    });
    let exn_bt =
        RuntimeValue::from_raw(call_prim("caml_get_exception_raw_backtrace", &[]).cast_unsigned());
    let cur_bt = RuntimeValue::from_raw(
        call_prim("caml_get_current_callstack", &[tag_int(16)]).cast_unsigned(),
    );
    let zero_bt = RuntimeValue::from_raw(
        call_prim("caml_get_current_callstack", &[tag_int(0)]).cast_unsigned(),
    );
    // SAFETY: `exn_bt`, `cur_bt`, and `zero_bt` are valid `raw_backtrace` arrays (`Atom(0)` when empty).
    unsafe {
        check(
            exn_bt.read_header()?.wosize_words >= 1
                && cur_bt.read_header()?.wosize_words >= 1
                && zero_bt.read_header()?.wosize_words == 0,
            "captured non-empty exception & current callstack PCs",
        )?;
    }

    register_backtrace_debug_entry(
        0x1234_5000,
        0,
        BacktraceDebugEntry {
            is_raise: true,
            is_inline: false,
            filename: String::from("test.ml"),
            line: 42,
            start_char: 4,
            end_char: 19,
            defname: String::from("Test.run"),
        },
    );
    let hit = call_prim(
        "caml_resolve_raw_backtrace_slot",
        &[tag_int(0x1234_5000), tag_int(0)],
    );
    let miss = call_prim(
        "caml_resolve_raw_backtrace_slot",
        &[tag_int(0x9999), tag_int(0)],
    );
    check(
        !RuntimeValue::from_raw(hit.cast_unsigned()).is_immediate() && miss == tag_int(0),
        "caml_resolve_raw_backtrace_slot Some vs None",
    )?;

    // Synthetic frame-pointer chain exercising empty, misaligned, out-of-range, zero-PC, and multi-hop frames:
    let chain = [0_usize, 0, 0, 0, 0xCAFE_1000, 0];
    let base = chain.as_ptr().addr();
    let mut frames = [0_usize; 6];
    let f_base = frames.as_ptr().addr();
    let [f0, f1, f2, f3, ..] = &mut frames;
    *f0 = f_base.saturating_add(16);
    *f1 = 0; // zero return PC skipped!
    *f2 = f_base; // cycle/non-ascending terminates loop!
    *f3 = 0xABCD_2000;
    let walked = walk_fp_chain_within_ranges(f_base, &[(f_base, f_base.saturating_add(48))], 8);
    check(
        walk_fp_chain_within_ranges(0, &[(base, base.saturating_add(48))], 4).is_empty()
            && walk_fp_chain_within_ranges(base, &[(base, base.saturating_add(48))], 0).is_empty()
            && walk_fp_chain_within_ranges(base | 1, &[(base, base.saturating_add(48))], 4)
                .is_empty()
            && walk_fp_chain_within_ranges(usize::MAX - 4, &[(0, usize::MAX)], 4).is_empty()
            && walk_fp_chain_within_ranges(base, &[(0, 8)], 4).is_empty()
            && walked == vec![0xABCD_2000],
        "walk_fp_chain_within_ranges all branches",
    )?;
    let _ = call_prim("caml_record_backtrace", &[tag_int(0)]);
    Ok(())
}

/// Exercises `caml_stat_alloc*`, `caml_stat_resize*`, `caml_stat_strdup`, `caml_stat_free`,
/// and `caml_scan_roots_hook` across minor and major GC cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_stat_alloc_and_scan_roots_hook() -> OlangResult<()> {
    // SAFETY: Testing `<caml/memory.h>` `caml_stat_*` off-heap allocator and `<caml/roots.h>` hook.
    unsafe {
        let p0 = caml_stat_alloc(0);
        let p1 = caml_stat_alloc(32);
        check(!p0.is_null() && !p1.is_null(), "caml_stat_alloc")?;
        let p1_grown = caml_stat_resize(p1, 64);
        let p2 = caml_stat_resize_noexc(ptr::null_mut(), 24);
        check(!p1_grown.is_null() && !p2.is_null(), "caml_stat_resize")?;
        caml_stat_free(p0);
        caml_stat_free(p1_grown);
        caml_stat_free(p2);
        caml_stat_free(ptr::null_mut());

        let dup_ok = caml_stat_strdup(c"olang_stat".as_ptr());
        let dup_null = caml_stat_strdup(ptr::null::<c_char>());
        check(!dup_ok.is_null() && !dup_null.is_null(), "caml_stat_strdup")?;
        caml_stat_free(dup_ok.cast::<c_void>());
        caml_stat_free(dup_null.cast::<c_void>());
        let _ = caml_stat_alloc_noexc(16);
        let p_tmp = caml_stat_alloc_noexc(8);
        caml_stat_free(p_tmp);

        HOOK_SCANNED_COUNT.store(0, Ordering::Relaxed);
        let _ = caml_scan_roots_hook.store_hook(Some(custom_scan_roots_hook_fn));
        let _ = caml_alloc_small(2, 0);
        let _ = call_prim("caml_gc_minor", &[]);
        let _ = call_prim("caml_gc_full_major", &[]);
        let _ = caml_scan_roots_hook.store_hook(None);
        check(
            HOOK_SCANNED_COUNT.load(Ordering::Relaxed) >= 2,
            "caml_scan_roots_hook invoked during minor and major GC",
        )?;
        let cell = ScanRootsHookCell::default();
        check(cell.load_addr() == 0, "ScanRootsHookCell::default")?;
        check(
            caml_stat_alloc_noexc(u64::MAX).is_null()
                && caml_stat_resize_noexc(ptr::null_mut(), u64::MAX).is_null(),
            "caml_stat_*_noexc reject > isize::MAX",
        )?;
        check(
            matches!(
                catch_caml_exception(|| {
                    let _ = caml_stat_alloc(u64::MAX);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ) && matches!(
                catch_caml_exception(|| {
                    let _ = caml_stat_resize(ptr::null_mut(), u64::MAX);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "caml_stat_alloc and caml_stat_resize raise Out_of_memory on overflow",
        )
    }
}

/// Exercises remaining boundary branches across `gc_major.rs`, `gc_minor.rs`, `concurrency_and_gc.rs`,
/// `memprof.rs`, `fiber_engine.rs`, `signals.rs`, `backtrace.rs`, and `runtime_ops.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_remaining_gc_memprof_signal_and_backtrace_edges() -> OlangResult<()> {
    // 1. `MajorHeap::ephemeron_check_key` & `ephemeron_check_data` fault paths + `FrametableRegistry::register_frametable_with_slide`:
    let mut heap = MajorHeap::new(HostMemoryPort);
    let (eid, _) = heap.ephemeron_create(1)?;
    check(
        heap.ephemeron_check_key(EphemeronId(999), 0).is_err()
            && heap.ephemeron_check_key(eid, 5).is_err()
            && heap.ephemeron_check_data(EphemeronId(999)).is_err(),
        "MajorHeap ephemeron_check_key/data fault branches",
    )?;
    let mut ft = FrametableRegistry::new();
    ft.register_frametable_with_slide(
        FrametableDescriptor {
            return_pc: 16,
            frame_size_bytes: 16,
            live_root_byte_offsets: Vec::new(),
        },
        -1000,
    );

    // 2. `Obj`, `Gc.set`, `final_register`, `caml_unix_gettimeofday`, and immediate `Marshal.from_bytes`:
    check(
        f64_nonneg_trunc_to_u64(f64::INFINITY) == u64::MAX,
        "inf trunc",
    )?;
    let _ = call_prim("caml_unix_gettimeofday", &[]);
    let atom0 = RuntimeValue::atom(BlockTag::Structured(0))
        .raw()
        .cast_signed();
    let _ = call_prim("caml_obj_reachable_words", &[atom0]);
    // SAFETY: Testing malformed standalone `Infix_tag` + off-heap stack block on `Obj.reachable_words`,
    // boxed `Int32` offset, `Obj.truncate` equal/Infix/Forward, and `Atom(0)` rejected by `MajorHeap::register_finalise`.
    unsafe {
        let orphan_infix = caml_alloc_shr(1, u32::from(BlockTag::Infix.to_byte()));
        let _ = call_prim("caml_obj_reachable_words", &[orphan_infix]);
        let mut stack_fake = [
            GcHeaderWord::encode(Wosize::new(1)?, GcColor::Zero, BlockTag::Structured(0)).raw(),
            tag_int(0).cast_unsigned(),
        ];
        let stack_rv = RuntimeValue::from_block_ptr(stack_fake.as_mut_ptr().add(1))?;
        let _ = call_prim("caml_obj_reachable_words", &[stack_rv.raw().cast_signed()]);
        let tup = from_c_val(caml_alloc_shr(4, 0));
        let i32_ofs = caml_copy_int32(0);
        let _ = call_prim("caml_obj_add_offset", &[tup.raw().cast_signed(), i32_ofs]);
        let _ = call_prim("caml_obj_truncate", &[tup.raw().cast_signed(), tag_int(4)]);
        let fwd_blk = from_c_val(caml_alloc_shr(1, u32::from(BlockTag::Forward.to_byte())));
        let mcl = from_c_val(caml_alloc_shr(5, u32::from(BlockTag::Closure.to_byte())));
        let inf_h = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        write_block_words_unchecked(mcl, &[0x1000, 3, inf_h, 0x2000, 3]);
        let inf_ptr = RuntimeValue::from_block_ptr(mcl.as_block_ptr()?.add(3))?;
        for (prim, a0, a1) in [
            ("caml_obj_add_offset", tup.raw().cast_signed(), tag_int(64)),
            ("caml_obj_truncate", inf_ptr.raw().cast_signed(), tag_int(1)),
            ("caml_obj_truncate", fwd_blk.raw().cast_signed(), tag_int(1)),
            ("caml_gc_set", tup.raw().cast_signed(), tag_int(0)),
            (
                "caml_final_register",
                mk_closure(fn_u64_1(finaliser_ok_cb), 1),
                atom0,
            ),
        ] {
            let r = catch_caml_exception(|| {
                let _ = call_prim(prim, &[a0, a1]);
                RuntimeValue::UNIT
            });
            check(matches!(r, ArchCatchOutcome::Raised(_)), prim)?;
        }
        let imm_bytes = caml_output_value_to_bytes(tag_int(77), tag_int(0));
        check(
            caml_input_value_from_bytes(imm_bytes, tag_int(0)) == tag_int(77),
            "imm unmarshal",
        )?;
    }
    exercise_memprof_and_signal_backtrace_edges()
}

/// Exercises multi-session `Memprof` discard/survival/raising-callback/cross-domain minor paths,
/// self-resume fiber guard, `SIGSTOP`/multi-bit signal traps, and backtrace edge cases.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_memprof_and_signal_backtrace_edges() -> OlangResult<()> {
    // SAFETY: Multi-session Memprof, cross-domain minor entry, live major survival, Custom alloc, raising tracker!
    unsafe {
        let rate_one = caml_copy_double(1.0);
        let rate_nan = caml_copy_double(f64::NAN);
        let short_trk = caml_alloc_shr(2, 0);
        let trk = build_memprof_tracker(false);
        for bad in [
            vec![rate_one],
            vec![rate_nan, tag_int(4), trk],
            vec![rate_one, tag_int(4), short_trk],
        ] {
            let r = catch_caml_exception(|| {
                let _ = call_prim("caml_memprof_start", &bad);
                RuntimeValue::UNIT
            });
            check(
                matches!(r, ArchCatchOutcome::Raised(_)),
                "memprof start edge",
            )?;
        }
        // Raising tracker callback + `MemprofAllocSource::Custom` + immediate unmarshal (`size_words == 0`) + live major survival:
        let raiser = mk_closure(fn_u64_1(finaliser_raising_cb), 1);
        let raising_trk = from_c_val(caml_alloc_shr(5, 0));
        let r_u = raiser.cast_unsigned();
        write_block_words_unchecked(raising_trk, &[r_u, r_u, r_u, r_u, r_u]);
        let sr = call_prim(
            "caml_memprof_start",
            &[rate_one, tag_int(2), raising_trk.raw().cast_signed()],
        );
        let _ = caml_alloc_custom(&raw const TEST_MIN_CUSTOM_OPS, 8, 0, 1);
        let imm_b = caml_output_value_to_bytes(tag_int(3), tag_int(0));
        let _ = caml_input_value_from_bytes(imm_b, tag_int(0));
        let _ = call_prim("caml_memprof_stop", &[]);
        let _ = call_prim("caml_memprof_discard", &[sr]);
        exercise_memprof_self_discard_and_none_promote(rate_one);

        // Two stopped sessions `sa` and `sb` holding tracked minor + major entries, plus peer-domain minor alloc & surviving major root:
        let sa = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
        let mut live_maj = caml_alloc_shr(3, 0);
        caml_register_global_root(&raw mut live_maj);
        let _ = caml_alloc_small(2, 0);
        let _ = call_prim("caml_gc_full_major", &[]); // `live_maj` survives sweep (`is_live_major == true`)!
        caml_remove_global_root(&raw mut live_maj);
        let _ = caml_alloc_small(2, 0);
        let _ = call_prim("caml_memprof_stop", &[]);

        let sb = call_prim("caml_memprof_start", &[rate_one, tag_int(2), trk]);
        let _ = caml_alloc_small(2, 0);
        let _ = caml_alloc_shr(2, 0);
        caml_release_runtime_system();
        let _ = std::thread::spawn(|| {
            let _ = caml_c_thread_register();
            caml_acquire_runtime_system();
            let _ = caml_alloc_small(2, 0);
            caml_release_runtime_system();
            let _ = caml_c_thread_unregister();
        })
        .join();
        caml_acquire_runtime_system();
        let _ = call_prim("caml_memprof_stop", &[]);
        let _ = call_prim("caml_memprof_discard", &[tag_int(999_999)]);
        let _ = call_prim("caml_memprof_discard", &[sa]);
        let _ = call_prim("caml_memprof_discard", &[sb]);
    }
    exercise_signal_fiber_and_backtrace_edges()
}

/// Exercises fiber self-resume rejection, `SIGSTOP`/0-arg/multi-bit signal traps, and backtrace fallback edges.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_signal_fiber_and_backtrace_edges() -> OlangResult<()> {
    // Fiber self-resume guard, shallower-SP thread callstack, & immediate continuation callstack:
    let _ = call_prim("caml_get_continuation_callstack", &[tag_int(0), tag_int(4)]);
    // SAFETY: Releasing runtime while spawning short helper thread testing shallower-SP `active_stack_bounds_for_backtrace`.
    unsafe {
        caml_release_runtime_system();
        let _ = std::thread::spawn(run_shallower_sp_callstack_probe).join();
        caml_acquire_runtime_system();
    }
    let self_res = catch_caml_exception(|| {
        let _ = call_prim("%resume", &[tag_int(1), tag_int(0), tag_int(0), tag_int(0)]);
        RuntimeValue::UNIT
    });
    check(
        matches!(self_res, ArchCatchOutcome::Raised(_)),
        "self resume trap",
    )?;

    // Signals & backtrace remaining edge branches:
    record_os_signal_from_trampoline(-1);
    record_os_signal_from_trampoline(0);
    record_os_signal_from_trampoline(199);
    // SAFETY: Testing invalid `caml_record_signal`, empty pending poll, unhandled signal bit, multi-bit raising restore, and SIGSTOP/0-arg traps.
    unsafe {
        caml_record_signal(0);
        caml_set_action_pending();
        let _ = caml_process_pending_signals();
        caml_record_signal(-14);
        let _ = caml_process_pending_signals();
    }
    let r_cb = mk_closure(fn_u64_1(raising_signal_ocaml_cb), 1);
    // SAFETY: Installing raising handler on `-13` (`SIGUSR2`) while also queueing `-14` (`SIGALRM` > `SIGUSR2`? Use `-12` & `-13`!).
    unsafe {
        let r_blk = from_c_val(caml_alloc_shr(1, 0));
        write_block_words_unchecked(r_blk, &[r_cb.cast_unsigned()]);
        let _ = call_prim(
            "caml_install_signal_handler",
            &[tag_int(-12), r_blk.raw().cast_signed()],
        );
        let _ = call_prim(
            "caml_install_signal_handler",
            &[tag_int(-13), r_blk.raw().cast_signed()],
        );
        let _ = catch_caml_exception(|| {
            caml_record_signal(-12);
            caml_record_signal(-13);
            let _ = caml_process_pending_signals();
            RuntimeValue::UNIT
        });
        // Drain the restored second raising signal (`-13`) under `catch_caml_exception` before restoring default dispositions:
        let _ = catch_caml_exception(|| {
            let _ = caml_process_pending_signals();
            RuntimeValue::UNIT
        });
        let _ = call_prim("caml_install_signal_handler", &[tag_int(-12), tag_int(0)]);
        let _ = call_prim("caml_install_signal_handler", &[tag_int(-13), tag_int(0)]);
        let _ = call_prim("caml_install_signal_handler", &[tag_int(-7), tag_int(0)]);
    }
    #[cfg(unix)]
    {
        let sigstop_i64 = i64::from(libc::SIGSTOP);
        check(
            matches!(
                catch_caml_exception(|| {
                    let _ = call_prim(
                        "caml_install_signal_handler",
                        &[tag_int(sigstop_i64), tag_int(1)],
                    );
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "SIGSTOP ignore rejected",
        )?;
    }
    check(
        matches!(
            catch_caml_exception(|| {
                let _ = call_prim("caml_install_signal_handler", &[]);
                RuntimeValue::UNIT
            }),
            ArchCatchOutcome::Raised(_)
        ),
        "Sys.signal 0-arg trap",
    )?;

    let mut empty_pcs = Vec::new();
    ensure_nonempty_callstack_pcs(&mut empty_pcs, 0x2000);
    ensure_nonempty_callstack_pcs(&mut empty_pcs, 0x3000);
    check(
        empty_pcs.len() == 1
            && walk_fp_chain_within_ranges(usize::MAX - 7, &[(0, usize::MAX)], 4).is_empty()
            && walk_fp_chain_within_ranges(16, &[(64, 128)], 4).is_empty()
            && call_prim("caml_resolve_raw_backtrace_slot", &[]) == tag_int(0)
            && call_prim(
                "caml_resolve_raw_backtrace_slot",
                &[mk_str("x"), tag_int(0)],
            ) == tag_int(0)
            && call_prim(
                "caml_resolve_raw_backtrace_slot",
                &[tag_int(0), mk_str("x")],
            ) == tag_int(0),
        "backtrace fallback, overflow, and slot resolution edge cases",
    )
}

/// Unified sequential test driver executing multi-domain Major GC, `Gc.Memprof`, cross-domain
/// continuation migration, async POSIX signals, backtraces, `caml_stat_*`, and `caml_scan_roots_hook`
/// on one primary root domain without `libtest` worker-thread STW contention.
///
/// # Errors
/// Returns [`OlangError`] on failure.
/// `Memprof` `alloc_minor` callback that stops and discards its own session mid-callback and returns `Some 1`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_alloc` - Allocation descriptor.
///
/// # Returns
/// `Some 1` block.
extern "C" fn memprof_self_discard_cb(_ds: *mut CamlDomainState, _alloc: i64) -> i64 {
    let sid = SELF_DISCARD_SID_SLOT.swap(0, Ordering::Relaxed);
    if sid != 0 {
        let _ = call_prim("caml_memprof_stop", &[]);
        let _ = call_prim("caml_memprof_discard", &[sid]);
    }
    // SAFETY: Allocating `Some(1)`.
    let some = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Writing `Val_int(1)`.
    unsafe { write_block_words_unchecked(some, &[tag_int(1).cast_unsigned()]) };
    some.raw().cast_signed()
}

/// Exercises `record_sampled_block` when the session was discarded mid-callback and `promote` returning `None`.
///
/// # Arguments
/// * `rate_one` - Boxed `1.0` float.
///
/// # Safety
/// Caller must hold the OCaml runtime system on an attached mutator domain.
unsafe fn exercise_memprof_self_discard_and_none_promote(rate_one: i64) {
    let sd_fn = mk_closure(fn_u64_1(memprof_self_discard_cb), 1).cast_unsigned();
    let none_fn = mk_closure(fn_u64_1(memprof_none_cb), 1).cast_unsigned();
    let min_fn = mk_closure(fn_u64_1(memprof_alloc_minor_cb), 1).cast_unsigned();
    // SAFETY: Building self-discarding tracker and `None`-promoting tracker.
    unsafe {
        let sd_trk = from_c_val(caml_alloc_shr(5, 0));
        write_block_words_unchecked(sd_trk, &[sd_fn, none_fn, none_fn, none_fn, none_fn]);
        let sid1 = call_prim(
            "caml_memprof_start",
            &[rate_one, tag_int(2), sd_trk.raw().cast_signed()],
        );
        SELF_DISCARD_SID_SLOT.store(sid1, Ordering::Relaxed);
        let _ = caml_alloc_small(2, 0);

        let np_trk = from_c_val(caml_alloc_shr(5, 0));
        write_block_words_unchecked(np_trk, &[min_fn, none_fn, none_fn, none_fn, none_fn]);
        let sid2 = call_prim(
            "caml_memprof_start",
            &[rate_one, tag_int(2), np_trk.raw().cast_signed()],
        );
        let mut p_root = caml_alloc_small(2, 0);
        caml_register_global_root(&raw mut p_root);
        let _ = call_prim("caml_gc_minor", &[]); // `promote` returns `None` (`maj_opt == None`)!
        caml_remove_global_root(&raw mut p_root);
        let _ = call_prim("caml_memprof_stop", &[]);
        let _ = call_prim("caml_memprof_discard", &[sid2]);
    }
}

/// Attaches a fresh worker thread inside a deep stack frame (`16 KiB` pad) so its caller's `fp > root_stack_top`.
#[inline(never)]
fn attach_domain_inside_deep_stack_frame() {
    let pad = core::hint::black_box([0_u8; 16_384]);
    let _ = pad.first();
    // SAFETY: Registering C thread at deep `sp` and acquiring runtime.
    unsafe {
        let _ = caml_c_thread_register();
        caml_acquire_runtime_system();
    }
}

/// Calls `caml_get_current_callstack` at a shallower `fp > root_stack_top` (`low < slot.stack_top == false`).
#[inline(never)]
fn run_shallower_sp_callstack_probe() {
    attach_domain_inside_deep_stack_frame();
    let _ = call_prim("caml_get_current_callstack", &[tag_int(4)]);
    // SAFETY: Releasing and unregistering helper thread.
    unsafe {
        caml_release_runtime_system();
        let _ = caml_c_thread_unregister();
    }
}

/// Runs the combined multi-domain Major GC, `Gc.Memprof`, fiber migration, signal, and backtrace suite.
///
/// # Errors
/// Returns [`OlangError`] if any sub-suite assertion fails.
#[test]
fn multidomain_gc_memprof_signals_and_backtrace_suite() -> OlangResult<()> {
    multidomain_major_gc_finalisers_ephemerons_and_obj_primitives()?;
    memprof_statistical_sampling_lifecycle_and_faults()?;
    cross_domain_continuation_migration_and_arch_context_portability()?;
    async_posix_signals_backtraces_stat_alloc_and_scan_roots_hook()?;
    exercise_remaining_gc_memprof_signal_and_backtrace_edges()
}
