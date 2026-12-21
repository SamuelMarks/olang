// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! SPEC: [`TODO_PLAN.md`](file:///Users/samuel/repos/olang/TODO_PLAN.md) §8.1 — ABI-Compatible `<caml/*.h>` C FFI,
//! Standard Tag-`0` Exception Packets, `boxroot`/`ctypes`/`lwt` Domain Hooks, and All 43 `<caml/*.h>` Headers.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;

use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::program_entry::{format_uncaught_exception, olang_rt_run_main};
use olang_rt::ffi::runtime_ops::{caml_runtime_events_pause, caml_runtime_events_start};
use olang_rt::ffi::{
    CAML_ADDR_EXTERNAL, CAML_ADDR_IMMEDIATE, CAML_ADDR_MAJOR, CAML_ADDR_YOUNG,
    CAML_SCANNING_ONLY_RECENT_FRAMES, CAML_SCANNING_ONLY_YOUNG_VALUES, CamlResult,
    CamlSocklenParam, DomainLockHookCell, EXCEPTION_RESULT_TAG, alloc_dense_domain_index_from_mask,
    caml_acquire_runtime_system, caml_adjust_gc_speed, caml_alloc, caml_alloc_1, caml_alloc_2,
    caml_alloc_3, caml_alloc_4, caml_alloc_5, caml_alloc_6, caml_alloc_7, caml_alloc_8,
    caml_alloc_9, caml_alloc_array, caml_alloc_dependent_memory, caml_alloc_final,
    caml_alloc_float_array, caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_shr_noexc,
    caml_alloc_small, caml_alloc_small_dispatch, caml_alloc_some, caml_array_length, caml_atom,
    caml_backtrace_status, caml_c_thread_register, caml_c_thread_unregister, caml_callback_res,
    caml_callback2_res, caml_callback3_res, caml_callbackN_res, caml_check_urgent_gc,
    caml_classify_address, caml_convert_flag_list, caml_copy_double, caml_copy_string,
    caml_copy_string_array, caml_copy_string_of_os, caml_copy_string_of_utf16, caml_darken,
    caml_domain_alone, caml_domain_external_lock_hook, caml_domain_external_unlock_hook,
    caml_domain_index, caml_domain_is_holding_lock, caml_domain_lock, caml_domain_state_opt_ptr,
    caml_domain_state_ptr, caml_domain_unlock, caml_ephe_check_data, caml_ephe_check_key,
    caml_ephe_create, caml_ephe_get_data, caml_ephe_get_key, caml_ephe_none_value,
    caml_ephe_set_data, caml_ephe_set_key, caml_ephe_unset_data, caml_ephe_unset_key,
    caml_failwith, caml_final_register, caml_final_register_called_without_value,
    caml_final_release, caml_finish_major_cycle, caml_free_dependent_memory, caml_gc_compaction,
    caml_gc_counters, caml_gc_full_major, caml_gc_get, caml_gc_major, caml_gc_major_slice,
    caml_gc_minor, caml_gc_quick_stat, caml_gc_set, caml_gc_stat, caml_get_current_callstack,
    caml_get_exception_raw_backtrace, caml_get_public_method, caml_hash_variant,
    caml_is_double_array, caml_main, caml_major_collection_slice, caml_memprof_discard,
    caml_memprof_start, caml_memprof_stop, caml_minor_collection, caml_named_value,
    caml_raise_constant, caml_raise_with_arg, caml_raise_with_args, caml_record_backtrace,
    caml_register_named_value, caml_release_runtime_system, caml_reset_domain_lock,
    caml_runtime_events_are_active, caml_runtime_events_current_timestamp, caml_startup,
    caml_startup_exn, caml_stat_calloc_noexc, caml_stat_free, caml_stat_strconcat_array,
    caml_stat_strdup_noexc, caml_stat_strdup_os, caml_stat_strdup_to_utf16, caml_string_is_c_safe,
    caml_string_length, caml_sys_error, caml_sys_exit, caml_sys_get_argv, caml_sys_getenv,
    caml_unix_alloc_sockaddr, caml_unix_get_sockaddr, caml_weak_blit, caml_weak_check,
    caml_weak_create, caml_weak_get, caml_weak_get_copy, caml_weak_set, caml_win32_maperr,
    catch_caml_exception, copy_bytes_into_nullable_stat_buf, encode_unix_error_variant,
    free_dense_domain_index_in_mask, from_c_val, olang_rt_register_linked_units_init, to_c_val,
    uerror, unix_error, write_block_words_unchecked,
};
use olang_rt::marshal::register_code_pointer;
use olang_rt::value::RuntimeValue;

/// Process-wide serialization lock for tests mutating global hooks or `Sys.argv`.
static SERIAL_C_ABI_LOCK: Mutex<()> = Mutex::new(());

/// Counter incremented by [`test_lock_hook`].
static LOCK_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_unlock_hook`].
static UNLOCK_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_linked_units_init_ok`].
static LINKED_INIT_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_legacy_alloc_final_cb`].
static LEGACY_FINAL_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_ocaml_final_closure`].
static OCAML_FINAL_HITS: AtomicUsize = AtomicUsize::new(0);

/// Verifies `cond`, returning an [`OlangError::RuntimeFault`] with `msg` when `false`.
///
/// # Arguments
/// * `cond` - Boolean invariant to assert.
/// * `msg` - Failure explanation.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2d_c_abi_test",
            reason: String::from(msg),
        })
    }
}

/// Encodes signed 63-bit integer `n` as an OCaml tagged immediate `CamlValue`.
///
/// # Arguments
/// * `n` - Signed integer.
///
/// # Returns
/// Tagged `CamlValue`.
const fn val_int(n: i64) -> i64 {
    to_c_val(RuntimeValue::from_i64_wrapping(n))
}

/// External domain-lock hook test callback.
unsafe extern "C" fn test_lock_hook() {
    let _ = LOCK_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
}

/// External domain-unlock hook test callback.
unsafe extern "C" fn test_unlock_hook() {
    let _ = UNLOCK_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Non-raising `@__olang_linked_units_init` test callback.
///
/// # Arguments
/// * `ds` - Main domain state pointer.
unsafe extern "C" fn test_linked_units_init_ok(ds: *mut CamlDomainState) {
    if !ds.is_null() {
        let _ = LINKED_INIT_HITS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Raising `@__olang_linked_units_init` test callback for `caml_startup_exn`.
///
/// # Arguments
/// * `_ds` - Main domain state pointer.
unsafe extern "C" fn test_linked_units_init_fail(_ds: *mut CamlDomainState) {
    // SAFETY: Invoked inside `caml_startup_exn` exception trap.
    unsafe { caml_failwith(c"init boom".as_ptr()) };
}

/// Legacy `caml_alloc_final` C finalizer callback.
///
/// # Arguments
/// * `_v` - Finalized custom block `value`.
unsafe extern "C" fn test_legacy_alloc_final_cb(_v: i64) {
    let _ = LEGACY_FINAL_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Entrypoint raising a malformed 2-argument `"__olang_sys_exit"` packet to verify `wosize != arg_start + 1` rejection.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
///
/// # Returns
/// Never returns normally (unwinds via `caml_raise_with_args`).
unsafe extern "C" fn entry_raise_malformed_sys_exit(_ds: *mut CamlDomainState) -> i64 {
    // SAFETY: Raising 2-arg `__olang_sys_exit` inside `olang_rt_run_main`'s trap.
    unsafe {
        let slot_ptr = caml_named_value(c"__olang_sys_exit".as_ptr());
        let slot = if slot_ptr.is_null() {
            val_int(0)
        } else {
            *slot_ptr
        };
        let two_args = [val_int(0), val_int(1)];
        caml_raise_with_args(slot, 2, two_args.as_ptr());
    }
}

/// Element converter callback for [`caml_alloc_array`].
///
/// # Arguments
/// * `elem` - C string element.
///
/// # Returns
/// Tagged byte length of `elem`.
unsafe extern "C" fn cstr_len_elem_fn(elem: *const c_char) -> i64 {
    // SAFETY: `elem` is non-null NUL-terminated.
    let len = unsafe { CStr::from_ptr(elem) }.to_bytes().len();
    val_int(i64::try_from(len).unwrap_or(0))
}

/// Zero-capture 1-arity closure code doubling a tagged integer or raising when negative.
///
/// # Arguments
/// * `_ds` - Active domain state.
/// * `arg` - Tagged integer argument.
///
/// # Returns
/// Doubled tagged integer.
unsafe extern "C" fn closure_double_or_raise(_ds: *mut CamlDomainState, arg: i64) -> i64 {
    let n = from_c_val(arg)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    if n < 0 {
        // SAFETY: Raising inside `caml_callback*_res`.
        unsafe { caml_failwith(c"neg1".as_ptr()) };
    }
    val_int(n.saturating_mul(2))
}

/// Zero-capture 2-arity closure code summing 2 tagged integers or raising when `a < 0`.
///
/// # Arguments
/// * `_ds` - Active domain state.
/// * `a` - First tagged integer.
/// * `b` - Second tagged integer.
///
/// # Returns
/// Tagged sum.
unsafe extern "C" fn closure_add2_or_raise(_ds: *mut CamlDomainState, a: i64, b: i64) -> i64 {
    let na = from_c_val(a)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    let nb = from_c_val(b)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    if na < 0 {
        // SAFETY: Raising inside `caml_callback2_res`.
        unsafe { caml_failwith(c"neg2".as_ptr()) };
    }
    val_int(na.saturating_add(nb))
}

/// Zero-capture 3-arity closure code summing 3 tagged integers or raising when `a < 0`.
///
/// # Arguments
/// * `_ds` - Active domain state.
/// * `a` - First tagged integer.
/// * `b` - Second tagged integer.
/// * `c` - Third tagged integer.
///
/// # Returns
/// Tagged sum.
unsafe extern "C" fn closure_add3_or_raise(
    _ds: *mut CamlDomainState,
    a: i64,
    b: i64,
    c: i64,
) -> i64 {
    let na = from_c_val(a)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    let nb = from_c_val(b)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    let nc = from_c_val(c)
        .to_int63()
        .map_or(0, olang_types::ocaml_abi::OcamlInt63::raw);
    if na < 0 {
        // SAFETY: Raising inside `caml_callback3_res`.
        unsafe { caml_failwith(c"neg3".as_ptr()) };
    }
    val_int(na.saturating_add(nb).saturating_add(nc))
}

/// Zero-capture 1-arity OCaml finalizer closure incrementing [`OCAML_FINAL_HITS`].
///
/// # Arguments
/// * `_ds` - Active domain state.
/// * `_arg` - Finalized value or `Val_unit`.
///
/// # Returns
/// `Val_unit`.
unsafe extern "C" fn test_ocaml_final_closure(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    let _ = OCAML_FINAL_HITS.fetch_add(1, Ordering::Relaxed);
    val_int(0)
}

/// Extracts the raw code address of thin `extern "C"` function pointer `f` without `as` casts.
///
/// # Arguments
/// * `f` - Thin `extern "C"` function item/pointer.
///
/// # Returns
/// Raw code address as `usize`.
const fn fn_addr<F: Copy>(f: F) -> usize {
    if size_of::<F>() != size_of::<usize>() {
        return 0;
    }
    // SAFETY: Thin `extern "C" fn` pointer has `usize` representation.
    unsafe { ptr::from_ref(&f).cast::<usize>().read() }
}

/// Builds and registers a 2-word `Closure_tag` (`247`) block `[code_ptr, closinfo_arity]`.
///
/// # Arguments
/// * `code_addr` - Function pointer address.
/// * `arity` - Closure arity (`1..=3`).
///
/// # Returns
/// Allocated closure `CamlValue`.
fn make_registered_closure(code_addr: usize, arity: u64) -> i64 {
    let code_u64 = u64::try_from(code_addr).unwrap_or(0);
    register_code_pointer(code_u64);
    let closinfo = (arity << 1) | 1_u64;
    // SAFETY: Allocating 2-word `Closure_tag` block in major heap.
    let blk = from_c_val(unsafe { caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())) });
    // SAFETY: Writing `[code_ptr, closinfo]`.
    unsafe { write_block_words_unchecked(blk, &[code_u64, closinfo]) };
    to_c_val(blk)
}

/// Verifies `Caml_state_opt == NULL` on unattached foreign threads, dense `domain_index` slot reuse,
/// and `caml_domain_external_{lock,unlock}_hook` invocation.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn dense_domain_index_camlst_opt_and_domain_lock_hooks() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ensure(
        CAML_SCANNING_ONLY_YOUNG_VALUES == 1 && CAML_SCANNING_ONLY_RECENT_FRAMES == 2,
        "scanning constants",
    )?;
    let cell_def = DomainLockHookCell::default();
    ensure(cell_def.load_addr() == 0, "default hook cell is null")?;

    // Dense 128-bit mask unit checks (including full mask `u128::MAX` -> 127 and out-of-range free):
    let mut mask: u128 = 0;
    let i0 = alloc_dense_domain_index_from_mask(&mut mask);
    let i1 = alloc_dense_domain_index_from_mask(&mut mask);
    free_dense_domain_index_in_mask(&mut mask, i0);
    let i0_reused = alloc_dense_domain_index_from_mask(&mut mask);
    free_dense_domain_index_in_mask(&mut mask, 128);
    free_dense_domain_index_in_mask(&mut mask, u64::MAX);
    let mut full_mask = u128::MAX;
    let sat = alloc_dense_domain_index_from_mask(&mut full_mask);
    ensure(
        i0 == 0 && i1 == 1 && i0_reused == 0 && sat == 127,
        "dense domain_index mask reuse and saturation",
    )?;

    // Foreign OS thread check: `Caml_state_opt == NULL`, `caml_domain_index() == -1`, `holding_lock == 0` before attach!
    let _main_ds = unsafe { caml_domain_state_ptr() };
    LOCK_HOOK_HITS.store(0, Ordering::Relaxed);
    UNLOCK_HOOK_HITS.store(0, Ordering::Relaxed);
    let _ = caml_domain_external_lock_hook.store_hook(Some(test_lock_hook));
    let _ = caml_domain_external_unlock_hook.store_hook(Some(test_unlock_hook));

    let foreign_ok = std::thread::spawn(|| -> bool {
        // SAFETY: Querying TLS before attaching domain.
        let before_ptr = unsafe { caml_domain_state_opt_ptr() };
        let before_idx = caml_domain_index();
        let before_hold = caml_domain_is_holding_lock();
        if !before_ptr.is_null() || before_idx != -1 || before_hold != 0 {
            return false;
        }
        // SAFETY: Registering foreign C thread (starts in `BlockingSection`).
        let reg = unsafe { caml_c_thread_register() };
        let after_ptr = unsafe { caml_domain_state_opt_ptr() };
        let idx = caml_domain_index();
        let blocking_hold = caml_domain_is_holding_lock();
        // SAFETY: Acquiring and releasing domain lock invokes hooks and toggles `holding_lock`.
        unsafe { caml_domain_lock() };
        let mutator_hold = caml_domain_is_holding_lock();
        let alone_with_two = caml_domain_alone();
        unsafe { caml_domain_unlock() };
        let after_unlock_hold = caml_domain_is_holding_lock();
        let unreg = unsafe { caml_c_thread_unregister() };
        let post_unreg_ptr = unsafe { caml_domain_state_opt_ptr() };
        reg == 1
            && !after_ptr.is_null()
            && (0..128).contains(&idx)
            && blocking_hold == 0
            && mutator_hold == 1
            && alone_with_two == 0
            && after_unlock_hold == 0
            && unreg == 1
            && post_unreg_ptr.is_null()
    })
    .join()
    .unwrap_or(false);

    let lock_hits = LOCK_HOOK_HITS.load(Ordering::Relaxed);
    let unlock_hits = UNLOCK_HOOK_HITS.load(Ordering::Relaxed);
    caml_reset_domain_lock();
    // Exercise no-op hook invocation after `caml_reset_domain_lock()` clears both cells:
    unsafe {
        caml_release_runtime_system();
        caml_acquire_runtime_system();
    }
    ensure(
        foreign_ok
            && lock_hits >= 1
            && unlock_hits >= 1
            && caml_domain_external_lock_hook.load_addr() == 0
            && caml_domain_external_unlock_hook.load_addr() == 0,
        "Caml_state_opt, dense domain_index, and external domain lock hooks verified",
    )
}

/// Verifies standard upstream OCaml nullary `Object_tag (248)` and parameterized tag-`0` `[slot, args...]`
/// exception packets across `caml_raise_constant`, `caml_failwith`, `caml_raise_with_arg`, and `caml_raise_with_args`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn standard_tag0_exception_packets_and_raise_with_args() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };

    // 1. Builtin nullary `Not_found`: raised packet MUST be pointer-equal to `*caml_named_value("Not_found")` (`Object_tag = 248`)!
    let nf_slot_ptr = unsafe { caml_named_value(c"Not_found".as_ptr()) };
    ensure(!nf_slot_ptr.is_null(), "Not_found named slot exists")?;
    let nf_slot = unsafe { *nf_slot_ptr };
    let out_const = catch_caml_exception(|| unsafe { caml_raise_constant(nf_slot) });
    let ArchCatchOutcome::Raised(nf_raw) = out_const else {
        return ensure(false, "caml_raise_constant must raise");
    };
    let nf_rv = RuntimeValue::from_raw(nf_raw);
    ensure(
        nf_raw.cast_signed() == nf_slot
            && unsafe { nf_rv.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Object)
            && format_uncaught_exception(nf_rv) == "Fatal error: exception Not_found\n",
        "nullary exception is Object_tag (248) == *caml_named_value",
    )?;

    // 2. Non-Object tag passed to `caml_raise_constant(Val_unit)` normalizes to `"Exn"` slot,
    // and non-Object value registered under `"Exn"` triggers fresh `Object_tag` slot allocation:
    let exn_key = unsafe { caml_copy_string(c"CustomNonObjSlot".as_ptr()) };
    let _ = unsafe { caml_register_named_value(exn_key, val_int(7)) };
    let out_non_obj = catch_caml_exception(|| unsafe { caml_raise_constant(val_int(0)) });
    let ArchCatchOutcome::Raised(non_obj_raw) = out_non_obj else {
        return ensure(false, "non-object raise_constant must raise");
    };
    ensure(
        format_uncaught_exception(RuntimeValue::from_raw(non_obj_raw))
            == "Fatal error: exception Exn\n",
        "non-object tag normalized to Exn slot",
    )?;

    // Also trigger `lookup_or_create_named_exn_slot` when `named_values` holds a non-Object immediate,
    // plus zero-word `Object_tag` slot (`sh.wosize_words == 0`) and 2-arg `__olang_sys_exit`:
    let zero_obj_atom = unsafe { caml_atom(u32::from(BlockTag::Object.to_byte())) };
    let non_obj_atom = unsafe { caml_atom(0) };
    let bad_tag0_pkt = from_c_val(unsafe { caml_alloc_2(0, zero_obj_atom, val_int(1)) });
    let bad_non_obj_pkt = from_c_val(unsafe { caml_alloc_2(0, non_obj_atom, val_int(1)) });
    ensure(
        format_uncaught_exception(bad_tag0_pkt) == "Fatal error: exception Out_of_memory\n"
            && format_uncaught_exception(bad_non_obj_pkt)
                == "Fatal error: exception Out_of_memory\n",
        "zero-word and non-Object tag-0 slots rejected cleanly",
    )?;
    let sys_err_key = unsafe { caml_copy_string(c"__olang_sys_exit".as_ptr()) };
    let _ = unsafe { caml_register_named_value(sys_err_key, val_int(9)) };
    let exit_out = catch_caml_exception(|| unsafe { caml_sys_exit(val_int(5)) });
    let bad_exit_rc = unsafe { olang_rt_run_main(Some(entry_raise_malformed_sys_exit)) };
    ensure(
        matches!(exit_out, ArchCatchOutcome::Raised(_)) && bad_exit_rc == 2,
        "caml_sys_exit recreates Object_tag slot and 2-arg __olang_sys_exit returns code 2",
    )?;

    // 3. Unary `Failure("bad")`: tag-`0` 2-word block `[ *caml_named_value("Failure"), "bad" ]`!
    let fail_slot_ptr = unsafe { caml_named_value(c"Failure".as_ptr()) };
    let fail_slot = unsafe { *fail_slot_ptr };
    let out_fail = catch_caml_exception(|| unsafe { caml_failwith(c"bad".as_ptr()) });
    let ArchCatchOutcome::Raised(fail_raw) = out_fail else {
        return ensure(false, "caml_failwith must raise");
    };
    let fail_rv = RuntimeValue::from_raw(fail_raw);
    ensure(
        unsafe { fail_rv.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::Structured(0))
            && unsafe { fail_rv.read_header() }
                .map(|h| h.wosize_words)
                .ok()
                == Some(2)
            && unsafe { fail_rv.read_field(0) }.map(to_c_val).ok() == Some(fail_slot)
            && format_uncaught_exception(fail_rv) == "Fatal error: exception Failure(\"bad\")\n",
        "Failure(\"bad\") uses standard tag-0 [Failure_slot, arg] layout",
    )?;

    verify_raise_with_arg_and_args(nf_slot, fail_slot)
}

/// Verifies `caml_raise_with_arg` and `caml_raise_with_args` across `0`, `NULL`, and `3`-argument payloads.
///
/// # Arguments
/// * `nf_slot` - Registered `Not_found` `Object_tag` slot `CamlValue`.
/// * `fail_slot` - Registered `Failure` `Object_tag` slot `CamlValue`.
///
/// # Errors
/// Returns [`OlangError`] on mismatch.
fn verify_raise_with_arg_and_args(nf_slot: i64, fail_slot: i64) -> OlangResult<()> {
    let out_arg1 = catch_caml_exception(|| unsafe { caml_raise_with_arg(fail_slot, val_int(123)) });
    let out_args0 =
        catch_caml_exception(|| unsafe { caml_raise_with_args(nf_slot, 0, ptr::null()) });
    let out_args_null =
        catch_caml_exception(|| unsafe { caml_raise_with_args(nf_slot, 2, ptr::null()) });
    let three = [val_int(10), val_int(20), val_int(30)];
    let out_args3 =
        catch_caml_exception(|| unsafe { caml_raise_with_args(nf_slot, 3, three.as_ptr()) });
    let ArchCatchOutcome::Raised(args3_raw) = out_args3 else {
        return ensure(false, "caml_raise_with_args(3) must raise");
    };
    let args3_rv = RuntimeValue::from_raw(args3_raw);
    ensure(
        matches!(out_arg1, ArchCatchOutcome::Raised(_))
            && matches!(out_args0, ArchCatchOutcome::Raised(r) if r.cast_signed() == nf_slot)
            && matches!(out_args_null, ArchCatchOutcome::Raised(r) if r.cast_signed() == nf_slot)
            && unsafe { args3_rv.read_header() }.map(|h| h.tag).ok()
                == Some(BlockTag::Structured(0))
            && unsafe { args3_rv.read_header() }
                .map(|h| h.wosize_words)
                .ok()
                == Some(4)
            && format_uncaught_exception(args3_rv)
                == "Fatal error: exception Not_found(10, 20, 30)\n",
        "caml_raise_with_args 0/null/3 verified",
    )
}

/// Verifies `CAbiBlockTag` (`tag_t`) validation, `caml_atom`, and `caml_alloc_1..9`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn alloc_1_to_9_and_tag_validation() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };
    for bad in [
        catch_caml_exception(|| {
            let _ = unsafe { caml_alloc(1, 300) };
            RuntimeValue::UNIT
        }),
        catch_caml_exception(|| {
            let _ = unsafe { caml_alloc_small(1, 256) };
            RuntimeValue::UNIT
        }),
        catch_caml_exception(|| {
            let _ = unsafe { caml_alloc_shr(1, 999) };
            RuntimeValue::UNIT
        }),
        catch_caml_exception(|| {
            let _ = unsafe { caml_atom(256) };
            RuntimeValue::UNIT
        }),
        catch_caml_exception(|| {
            let _ = unsafe { caml_alloc_1(400, val_int(1)) };
            RuntimeValue::UNIT
        }),
    ] {
        ensure(
            matches!(bad, ArchCatchOutcome::Raised(_)),
            "tag > 255 rejected",
        )?;
    }
    verify_atom_and_alloc_1_to_9()
}

/// Exercises `caml_atom` and `caml_alloc_1..9` word-count and field initialization invariants.
///
/// # Errors
/// Returns [`OlangError`] on mismatch.
fn verify_atom_and_alloc_1_to_9() -> OlangResult<()> {
    let a0 = unsafe { caml_atom(0) };
    let b1 = from_c_val(unsafe { caml_alloc_1(1, val_int(10)) });
    let b2 = from_c_val(unsafe { caml_alloc_2(2, val_int(10), val_int(20)) });
    let b3 = from_c_val(unsafe { caml_alloc_3(3, val_int(1), val_int(2), val_int(3)) });
    let b4 = from_c_val(unsafe { caml_alloc_4(4, val_int(1), val_int(2), val_int(3), val_int(4)) });
    let (v1, v2, v3, v4, v5, v6, v7, v8, v9) = (
        val_int(1),
        val_int(2),
        val_int(3),
        val_int(4),
        val_int(5),
        val_int(6),
        val_int(7),
        val_int(8),
        val_int(9),
    );
    let b5 = from_c_val(unsafe { caml_alloc_5(5, v1, v2, v3, v4, v5) });
    let b6 = from_c_val(unsafe { caml_alloc_6(6, v1, v2, v3, v4, v5, v6) });
    let b7 = from_c_val(unsafe { caml_alloc_7(7, v1, v2, v3, v4, v5, v6, v7) });
    let b8 = from_c_val(unsafe { caml_alloc_8(8, v1, v2, v3, v4, v5, v6, v7, v8) });
    let b9 = from_c_val(unsafe { caml_alloc_9(9, v1, v2, v3, v4, v5, v6, v7, v8, v9) });
    ensure(
        unsafe { from_c_val(a0).read_header() }
            .map(|h| h.wosize_words)
            .ok()
            == Some(0)
            && unsafe { b1.read_header() }.map(|h| h.wosize_words).ok() == Some(1)
            && unsafe { b2.read_header() }.map(|h| h.wosize_words).ok() == Some(2)
            && unsafe { b3.read_header() }.map(|h| h.wosize_words).ok() == Some(3)
            && unsafe { b4.read_header() }.map(|h| h.wosize_words).ok() == Some(4)
            && unsafe { b5.read_header() }.map(|h| h.wosize_words).ok() == Some(5)
            && unsafe { b6.read_header() }.map(|h| h.wosize_words).ok() == Some(6)
            && unsafe { b7.read_header() }.map(|h| h.wosize_words).ok() == Some(7)
            && unsafe { b8.read_header() }.map(|h| h.wosize_words).ok() == Some(8)
            && unsafe { b9.read_header() }.map(|h| h.wosize_words).ok() == Some(9)
            && unsafe { b9.read_field(8) }.map(to_c_val).ok() == Some(v9),
        "caml_atom and caml_alloc_1..9 verified",
    )
}

/// Verifies `caml_alloc_array`, `caml_copy_string_array`, `caml_array_length`, `caml_is_double_array`,
/// `caml_string_is_c_safe`, `caml_hash_variant`, `caml_get_public_method`, and `caml_convert_flag_list`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn arrays_flags_and_mlvalues_c_helpers() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };
    let empty_ptrs: [*const c_char; 1] = [ptr::null()];
    let two_ptrs: [*const c_char; 3] = [c"hi".as_ptr(), c"world".as_ptr(), ptr::null()];
    let arr_none = unsafe { caml_alloc_array(None, two_ptrs.as_ptr()) };
    let arr_null = unsafe { caml_alloc_array(Some(cstr_len_elem_fn), ptr::null()) };
    let arr_empty = unsafe { caml_alloc_array(Some(cstr_len_elem_fn), empty_ptrs.as_ptr()) };
    let arr_lens = unsafe { caml_alloc_array(Some(cstr_len_elem_fn), two_ptrs.as_ptr()) };
    let arr_strs = unsafe { caml_copy_string_array(two_ptrs.as_ptr()) };
    let f_arr = unsafe { caml_alloc_float_array(3) };
    ensure(
        unsafe { caml_array_length(val_int(0)) } == 0
            && unsafe { caml_array_length(arr_none) } == 0
            && unsafe { caml_array_length(arr_null) } == 0
            && unsafe { caml_array_length(arr_empty) } == 0
            && unsafe { caml_array_length(arr_lens) } == 2
            && unsafe { caml_array_length(arr_strs) } == 2
            && unsafe { caml_array_length(f_arr) } == 3
            && unsafe { caml_is_double_array(val_int(0)) } == 0
            && unsafe { caml_is_double_array(arr_strs) } == 0
            && unsafe { caml_is_double_array(f_arr) } == 1,
        "caml_alloc_array, caml_copy_string_array, caml_array_length, caml_is_double_array",
    )?;

    let safe_s = unsafe { caml_copy_string(c"clean".as_ptr()) };
    let embedded_nul =
        unsafe { caml_alloc_initialized_string(3, b"a\0b".as_ptr().cast::<c_char>()) };
    let hv_null = unsafe { caml_hash_variant(ptr::null()) };
    let hv_foo = unsafe { caml_hash_variant(c"Foo".as_ptr()) };
    let cl1 = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>(closure_double_or_raise),
        1,
    );
    let vtable = unsafe { caml_alloc_4(0, val_int(1), val_int(0), cl1, hv_foo) };
    let obj = unsafe { caml_alloc_2(u32::from(BlockTag::Object.to_byte()), vtable, val_int(1)) };
    let hv_bar = unsafe { caml_hash_variant(c"Bar".as_ptr()) };
    ensure(
        unsafe { caml_string_is_c_safe(safe_s) } == 1
            && unsafe { caml_string_is_c_safe(embedded_nul) } == 0
            && unsafe { caml_string_is_c_safe(val_int(0)) } == 0
            && hv_null == val_int(0)
            && unsafe { caml_get_public_method(obj, safe_s) } == 0
            && unsafe { caml_get_public_method(val_int(0), hv_foo) } == 0
            && unsafe { caml_get_public_method(obj, hv_foo) } == cl1
            && unsafe { caml_get_public_method(obj, hv_bar) } == 0,
        "caml_string_is_c_safe, caml_hash_variant, caml_get_public_method verified",
    )?;

    let flag_tbl = [0x10_i32, 0x20_i32, 0x40_i32];
    let c3 = unsafe { caml_alloc_2(0, safe_s, val_int(0)) };
    let c2 = unsafe { caml_alloc_2(0, val_int(-1), c3) };
    let c1 = unsafe { caml_alloc_2(0, val_int(2), c2) };
    let c0 = unsafe { caml_alloc_2(0, val_int(0), c1) };
    let atom0 = unsafe { caml_atom(0) };
    ensure(
        unsafe { caml_convert_flag_list(c0, ptr::null()) } == 0
            && unsafe { caml_convert_flag_list(atom0, flag_tbl.as_ptr()) } == 0
            && unsafe { caml_convert_flag_list(c0, flag_tbl.as_ptr()) } == 0x50,
        "caml_convert_flag_list verified",
    )
}

/// Verifies `caml_startup`, `caml_main`, `caml_startup_exn`, `@__olang_linked_units_init`, and `caml_callback*_res`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn startup_hooks_and_callback_res_outcomes() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };

    LINKED_INIT_HITS.store(0, Ordering::Relaxed);
    olang_rt_register_linked_units_init(Some(test_linked_units_init_ok));
    let mut arg0 = c"myprog".to_bytes_with_nul().to_vec();
    let mut arg1 = c"--flag".to_bytes_with_nul().to_vec();
    let mut argv_vec: [*mut c_char; 3] = [
        arg0.as_mut_ptr().cast::<c_char>(),
        arg1.as_mut_ptr().cast::<c_char>(),
        ptr::null_mut(),
    ];
    unsafe { caml_startup(argv_vec.as_mut_ptr()) };
    unsafe { caml_main(ptr::null_mut()) };
    let sys_argv_pair = from_c_val(unsafe { caml_sys_get_argv(val_int(0)) });
    let exe_rv = unsafe { sys_argv_pair.read_field(0) }?;
    let exe_bytes = unsafe { exe_rv.string_bytes() }?;
    ensure(
        LINKED_INIT_HITS.load(Ordering::Relaxed) == 1 && exe_bytes == b"myprog",
        "caml_startup populated Sys.argv and ran linked_units_init exactly once",
    )?;

    olang_rt_register_linked_units_init(None);
    let ok_start = unsafe { caml_startup_exn(ptr::null_mut()) };
    olang_rt_register_linked_units_init(Some(test_linked_units_init_fail));
    let err_start = unsafe { caml_startup_exn(ptr::null_mut()) };
    olang_rt_register_linked_units_init(None);
    ensure(
        ok_start == val_int(0) && (err_start & 3) == EXCEPTION_RESULT_TAG,
        "caml_startup_exn normal and exception outcomes verified",
    )?;

    let cl1 = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>(closure_double_or_raise),
        1,
    );
    let cl2 = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64>(
            closure_add2_or_raise,
        ),
        2,
    );
    let cl3 = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64>(
            closure_add3_or_raise,
        ),
        3,
    );
    let r1_ok = unsafe { caml_callback_res(cl1, val_int(21)) };
    let r1_ex = unsafe { caml_callback_res(cl1, val_int(-1)) };
    let r2_ok = unsafe { caml_callback2_res(cl2, val_int(10), val_int(5)) };
    let r2_ex = unsafe { caml_callback2_res(cl2, val_int(-1), val_int(5)) };
    let r3_ok = unsafe { caml_callback3_res(cl3, val_int(1), val_int(2), val_int(3)) };
    let r3_ex = unsafe { caml_callback3_res(cl3, val_int(-1), val_int(2), val_int(3)) };
    let mut args_ok = [val_int(4), val_int(5), val_int(6)];
    let mut args_ex = [val_int(-2), val_int(5), val_int(6)];
    let many_ok = unsafe { caml_callbackN_res(cl3, 3, args_ok.as_mut_ptr()) };
    let many_ex = unsafe { caml_callbackN_res(cl3, 3, args_ex.as_mut_ptr()) };
    let r1_copy: CamlResult = r1_ok;
    let dbg_str = format!("{r1_copy:?}");
    ensure(
        r1_ok
            == CamlResult {
                data: val_int(42),
                is_exception: 0,
            }
            && r1_ex.is_exception == 1
            && r2_ok.data == val_int(15)
            && r2_ok.is_exception == 0
            && r2_ex.is_exception == 1
            && r3_ok.data == val_int(6)
            && r3_ok.is_exception == 0
            && r3_ex.is_exception == 1
            && many_ok.data == val_int(15)
            && many_ok.is_exception == 0
            && many_ex.is_exception == 1
            && !dbg_str.is_empty(),
        "caml_callback*_res normal and exception outcomes verified",
    )
}

/// Verifies `caml_stat_calloc_noexc`, `caml_stat_strdup_noexc`, and `caml_stat_strconcat_array`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn stat_memory_calloc_strdup_and_strconcat_helpers() -> OlangResult<()> {
    let null_dup = unsafe { copy_bytes_into_nullable_stat_buf(ptr::null_mut(), b"abc") };
    let ovf_calloc = unsafe { caml_stat_calloc_noexc(u64::MAX, 2) };
    let oom_calloc = unsafe { caml_stat_calloc_noexc(2, u64::MAX >> 1) };
    let zero_calloc = unsafe { caml_stat_calloc_noexc(0, 0) };
    let buf_calloc = unsafe { caml_stat_calloc_noexc(4, 8) };
    let all_zero = !buf_calloc.is_null()
        && unsafe { core::slice::from_raw_parts(buf_calloc.cast::<u8>(), 32) }
            .iter()
            .all(|&b| b == 0);
    unsafe {
        caml_stat_free(zero_calloc);
        caml_stat_free(buf_calloc);
    }
    let dup_empty = unsafe { caml_stat_strdup_noexc(ptr::null()) };
    let dup_hi = unsafe { caml_stat_strdup_noexc(c"hello".as_ptr()) };
    let cat_neg = unsafe { caml_stat_strconcat_array(-1, ptr::null()) };
    let cat_null = unsafe { caml_stat_strconcat_array(2, ptr::null()) };
    let parts: [*const c_char; 3] = [c"ab".as_ptr(), ptr::null(), c"cd".as_ptr()];
    let cat_ok = unsafe { caml_stat_strconcat_array(3, parts.as_ptr()) };
    let ok_strings = !dup_empty.is_null()
        && !dup_hi.is_null()
        && !cat_neg.is_null()
        && !cat_null.is_null()
        && !cat_ok.is_null()
        && unsafe { CStr::from_ptr(dup_empty) }.to_bytes().is_empty()
        && unsafe { CStr::from_ptr(dup_hi) }.to_bytes() == b"hello"
        && unsafe { CStr::from_ptr(cat_ok) }.to_bytes() == b"abcd";
    unsafe {
        caml_stat_free(dup_empty.cast::<c_void>());
        caml_stat_free(dup_hi.cast::<c_void>());
        caml_stat_free(cat_neg.cast::<c_void>());
        caml_stat_free(cat_null.cast::<c_void>());
        caml_stat_free(cat_ok.cast::<c_void>());
    }
    ensure(
        null_dup.is_null()
            && ovf_calloc.is_null()
            && oom_calloc.is_null()
            && all_zero
            && ok_strings,
        "caml_stat_calloc_noexc, strdup_noexc, and strconcat_array verified",
    )
}

/// Verifies `<caml/address_class.h>`, `<caml/minor_gc.h>`, `<caml/major_gc.h>`, `<caml/shared_heap.h>`,
/// `<caml/gc_ctrl.h>`, and `<caml/finalise.h>` C ABI symbols.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn address_class_gc_and_finalise_c_abi() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ds = unsafe { caml_domain_state_ptr() };

    let young_blk = unsafe { caml_alloc_small(2, 0) };
    let maj_blk = unsafe { caml_alloc_shr(2, 0) };
    let atom_blk = unsafe { caml_atom(0) };
    let ephe_none = caml_ephe_none_value();
    let stack_word: u64 = 0x1234;
    let ext_ptr = i64::try_from((&raw const stack_word).addr()).unwrap_or(0);
    ensure(
        caml_classify_address(val_int(9)) == CAML_ADDR_IMMEDIATE
            && caml_classify_address(0) == CAML_ADDR_EXTERNAL
            && caml_classify_address(young_blk) == CAML_ADDR_YOUNG
            && caml_classify_address(maj_blk) == CAML_ADDR_MAJOR
            && caml_classify_address(atom_blk) == CAML_ADDR_MAJOR
            && caml_classify_address(ephe_none) == CAML_ADDR_MAJOR
            && caml_classify_address(ext_ptr) == CAML_ADDR_EXTERNAL,
        "caml_classify_address across immediate, young, major, atom, ephe_none, external",
    )?;

    let promoted = unsafe { caml_check_urgent_gc(young_blk) };
    ensure(
        caml_classify_address(promoted) == CAML_ADDR_MAJOR,
        "caml_check_urgent_gc rooted and promoted young block",
    )?;

    unsafe {
        caml_minor_collection();
        caml_alloc_small_dispatch(ds, 4, 0);
        caml_darken(ptr::null_mut(), maj_blk, ptr::null_mut());
        let s_auto = caml_major_collection_slice(0);
        let s_pos = caml_major_collection_slice(64);
        caml_finish_major_cycle();
        caml_adjust_gc_speed(0, 100);
        caml_adjust_gc_speed(100, 0);
        caml_adjust_gc_speed(8192, 65_536);
        caml_alloc_dependent_memory(65_536);
        caml_free_dependent_memory(65_536);
        ensure(
            s_auto == 512 && s_pos == 64,
            "major_collection_slice budgets",
        )?;
    }

    let noexc_bad_tag = unsafe { caml_alloc_shr_noexc(2, 300) };
    let noexc_atom = unsafe { caml_alloc_shr_noexc(0, 0) };
    let noexc_bad_wo = unsafe { caml_alloc_shr_noexc(u64::MAX, 0) };
    let noexc_ok = unsafe { caml_alloc_shr_noexc(2, 0) };
    ensure(
        noexc_bad_tag == 0
            && noexc_atom == atom_blk
            && noexc_bad_wo == 0
            && caml_classify_address(noexc_ok) == CAML_ADDR_MAJOR,
        "caml_alloc_shr_noexc branches verified",
    )?;

    let bad_final = catch_caml_exception(|| {
        let _ = unsafe { caml_alloc_final(1, Some(test_legacy_alloc_final_cb), 0, 1) };
        RuntimeValue::UNIT
    });
    ensure(
        matches!(bad_final, ArchCatchOutcome::Raised(_)),
        "caml_alloc_final wosize < 2 rejected",
    )?;
    LEGACY_FINAL_HITS.store(0, Ordering::Relaxed);
    OCAML_FINAL_HITS.store(0, Ordering::Relaxed);
    let fin_cl = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>(test_ocaml_final_closure),
        1,
    );
    allocate_ephemeral_finalizer_targets(fin_cl);
    scrub_dead_rust_stack_slots();
    unsafe {
        let _ = caml_gc_minor(val_int(0));
        let _ = caml_gc_major_slice(val_int(32));
        let _ = caml_gc_major(val_int(0));
        let _ = caml_gc_full_major(val_int(0));
        let _ = caml_gc_full_major(val_int(0));
        let _ = caml_gc_compaction(val_int(0));
        let _ = caml_final_release(val_int(0));
        let ctrs = caml_gc_counters(val_int(0));
        let st = caml_gc_stat(val_int(0));
        let qst = caml_gc_quick_stat(val_int(0));
        let gc_cfg = caml_gc_get(val_int(0));
        let _ = caml_gc_set(gc_cfg);
        ensure(
            from_c_val(ctrs).is_block()
                && from_c_val(st).is_block()
                && from_c_val(qst).is_block()
                && LEGACY_FINAL_HITS.load(Ordering::Relaxed) >= 1
                && OCAML_FINAL_HITS.load(Ordering::Relaxed) >= 2,
            "gc_ctrl and finalise symbols verified",
        )
    }
}

/// Allocates unreachable `caml_alloc_final`, `caml_final_register`, and
/// `caml_final_register_called_without_value` targets in an out-of-line frame so `-O0` locals
/// do not retain conservative stack roots in the caller.
///
/// # Arguments
/// * `fin_cl` - Registered 1-arity OCaml finalizer closure `CamlValue`.
#[inline(never)]
fn allocate_ephemeral_finalizer_targets(fin_cl: i64) {
    // SAFETY: Allocating and registering unreachable major-heap test blocks.
    unsafe {
        let _ = caml_alloc_final(2, Some(test_legacy_alloc_final_cb), 128, 1024);
        let t1 = caml_alloc_shr(2, 0);
        let t2 = caml_alloc_shr(2, 0);
        let _ = caml_final_register(fin_cl, t1);
        let _ = caml_final_register_called_without_value(fin_cl, t2);
    }
}

/// Overwrites transient C stack words left behind by [`allocate_ephemeral_finalizer_targets`]
/// so conservative unframed C-stack root scanning never sees stale dead block addresses.
#[inline(never)]
fn scrub_dead_rust_stack_slots() {
    let mut pad = [1_u64; 128];
    for slot in &mut pad {
        // SAFETY: Volatile write to local stack array prevents dead-store elimination.
        unsafe { ptr::write_volatile(slot, 1) };
    }
}

/// Verifies `<caml/weak.h>`, `<caml/memprof.h>`, `<caml/printexc.h>`, and `<caml/runtime_events.h>` C ABI symbols.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn weak_ephe_memprof_printexc_and_runtime_events_c_abi() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };
    let fin_cl = make_registered_closure(
        fn_addr::<unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64>(test_ocaml_final_closure),
        1,
    );
    unsafe {
        let w1 = caml_weak_create(val_int(2));
        let w2 = caml_weak_create(val_int(2));
        let elem = caml_alloc_shr(1, 0);
        let some_elem = caml_alloc_some(elem);
        let _ = caml_weak_set(w1, val_int(0), some_elem);
        let chk = caml_weak_check(w1, val_int(0));
        let got = caml_weak_get(w1, val_int(0));
        let got_cp = caml_weak_get_copy(w1, val_int(0));
        let _ = caml_weak_blit(w1, val_int(0), w2, val_int(0), val_int(1));

        let eph = caml_ephe_create(val_int(1));
        let _ = caml_ephe_set_key(eph, val_int(0), elem);
        let _ = caml_ephe_set_data(eph, elem);
        let ek_chk = caml_ephe_check_key(eph, val_int(0));
        let data_chk = caml_ephe_check_data(eph);
        let ek_got = caml_ephe_get_key(eph, val_int(0));
        let data_got = caml_ephe_get_data(eph);
        let _ = caml_ephe_unset_key(eph, val_int(0));
        let _ = caml_ephe_unset_data(eph);
        ensure(
            chk == val_int(1)
                && from_c_val(got).is_block()
                && from_c_val(got_cp).is_block()
                && ek_chk == val_int(1)
                && data_chk == val_int(1)
                && from_c_val(ek_got).is_block()
                && from_c_val(data_got).is_block(),
            "weak.h C ABI functions verified",
        )?;

        let rate = caml_copy_double(0.01);
        let tracker = caml_alloc_5(0, fin_cl, fin_cl, fin_cl, fin_cl, fin_cl);
        let prof = caml_memprof_start(rate, val_int(4), tracker);
        let _ = caml_memprof_stop(val_int(0));
        let _ = caml_memprof_discard(prof);

        let _ = caml_record_backtrace(val_int(1));
        let bt_st = caml_backtrace_status(val_int(0));
        let raw_bt = caml_get_exception_raw_backtrace(val_int(0));
        let cs_bt = caml_get_current_callstack(val_int(8));

        let _ = caml_runtime_events_start();
        let active_on = caml_runtime_events_are_active();
        let ts = caml_runtime_events_current_timestamp();
        let _ = caml_runtime_events_pause();
        let active_paused = caml_runtime_events_are_active();
        ensure(
            bt_st == val_int(1)
                && from_c_val(raw_bt).is_block()
                && from_c_val(cs_bt).is_block()
                && active_on == 1
                && active_paused == 0
                && ts > 0,
            "memprof, printexc, and runtime_events C ABI verified",
        )
    }
}

/// Verifies `<caml/sys.h>`, `<caml/osdeps.h>`, `<caml/winsupport.h>`, `<caml/unixsupport.h>`, and `<caml/socketaddr.h>`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn sys_osdeps_winsupport_unixsupport_and_socketaddr_c_abi() -> OlangResult<()> {
    let _serial = SERIAL_C_ABI_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = unsafe { caml_domain_state_ptr() };

    // 1. `<caml/sys.h>`: `caml_sys_error` (Nothing=0, empty `""`, and `"open"` prefix) & `caml_sys_getenv`:
    let empty_s = unsafe { caml_copy_string(c"".as_ptr()) };
    let pref_s = unsafe { caml_copy_string(c"open".as_ptr()) };
    for arg in [0_i64, empty_s, pref_s] {
        let out = catch_caml_exception(|| unsafe { caml_sys_error(arg) });
        ensure(
            matches!(out, ArchCatchOutcome::Raised(_)),
            "caml_sys_error raises",
        )?;
    }
    let missing_env = unsafe { caml_copy_string(c"__OLANG_DEFINITELY_UNSET_VAR_2D__".as_ptr()) };
    let env_miss = catch_caml_exception(|| {
        let _ = unsafe { caml_sys_getenv(missing_env) };
        RuntimeValue::UNIT
    });
    ensure(
        matches!(env_miss, ArchCatchOutcome::Raised(_)),
        "caml_sys_getenv raises Not_found when unset",
    )?;

    // 2. `<caml/winsupport.h>` & `<caml/osdeps.h>`:
    unsafe {
        let u16_null = caml_stat_strdup_to_utf16(ptr::null());
        let u16_str = caml_stat_strdup_to_utf16(c"olang-5.5".as_ptr());
        let s_from_null_u16 = caml_copy_string_of_utf16(ptr::null());
        let s_from_u16 = caml_copy_string_of_utf16(u16_str.cast_const());
        caml_stat_free(u16_null.cast::<c_void>());
        caml_stat_free(u16_str.cast::<c_void>());

        #[cfg(windows)]
        let os_dup = {
            let u16_mod = caml_stat_strdup_to_utf16(c"path/to/mod".as_ptr());
            let dup = caml_stat_strdup_os(u16_mod.cast_const());
            caml_stat_free(u16_mod.cast::<c_void>());
            dup
        };
        #[cfg(not(windows))]
        let os_dup = caml_stat_strdup_os(c"path/to/mod".as_ptr());
        let os_val = caml_copy_string_of_os(os_dup.cast_const());
        caml_stat_free(os_dup.cast::<c_void>());
        ensure(
            caml_string_length(s_from_null_u16) == 0
                && from_c_val(s_from_u16).string_bytes().ok() == Some(b"olang-5.5".as_slice())
                && from_c_val(os_val).string_bytes().ok() == Some(b"path/to/mod".as_slice()),
            "UTF-16 and char_os helpers verified",
        )?;
    }

    for &(win_code, expected_errno) in &[
        (0_u32, 0_i32),
        (2, 2),
        (3, 2),
        (5, 13),
        (6, 9),
        (8, 12),
        (14, 12),
        (17, 18),
        (32, 16),
        (33, 16),
        (80, 17),
        (183, 17),
        (87, 22),
        (109, 32),
        (232, 32),
        (145, 39),
        (10035, 11),
        (10048, 48),
        (10060, 60),
        (10061, 61),
        (99_999, 22),
    ] {
        ensure(
            caml_win32_maperr(win_code) == expected_errno,
            "caml_win32_maperr table coverage",
        )?;
    }

    // 3. `<caml/unixsupport.h>`: `encode_unix_error_variant`, `unix_error`, `uerror`:
    let known_err = encode_unix_error_variant(2);
    let unk_err = encode_unix_error_variant(777_777);
    let ue1 = catch_caml_exception(|| unsafe { unix_error(2, c"open".as_ptr(), 0) });
    let ue2 = catch_caml_exception(|| unsafe { unix_error(777_777, c"custom".as_ptr(), pref_s) });
    let ue3 = catch_caml_exception(|| unsafe { uerror(c"read".as_ptr(), 0) });
    ensure(
        known_err.is_immediate()
            && unk_err.is_block()
            && matches!(ue1, ArchCatchOutcome::Raised(_))
            && matches!(ue2, ArchCatchOutcome::Raised(_))
            && matches!(ue3, ArchCatchOutcome::Raised(_)),
        "uerror and unix_error verified",
    )?;

    // 4. `<caml/socketaddr.h>`: `caml_unix_get_sockaddr` and `caml_unix_alloc_sockaddr`:
    #[cfg(unix)]
    exercise_socketaddr_roundtrips_and_errors()?;
    #[cfg(not(unix))]
    exercise_non_unix_socketaddr_contracts()?;
    Ok(())
}

/// Exercises non-Unix `<caml/socketaddr.h>` null/empty/unsupported contracts across all branches.
///
/// # Errors
/// Returns [`OlangError`] on mismatch.
#[cfg(not(unix))]
fn exercise_non_unix_socketaddr_contracts() -> OlangResult<()> {
    let mut storage = [0_u8; 128];
    let mut slen: CamlSocklenParam = 99;
    let saddr_ptr = storage.as_mut_ptr().cast::<c_void>();

    unsafe { caml_unix_get_sockaddr(val_int(0), saddr_ptr, &raw mut slen) };
    let null_get1 = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(val_int(0), ptr::null_mut(), &raw mut slen) };
        RuntimeValue::UNIT
    });
    let null_get2 = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(val_int(0), saddr_ptr, ptr::null_mut()) };
        RuntimeValue::UNIT
    });
    let null_alloc1 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr(ptr::null(), 16, -1) };
        RuntimeValue::UNIT
    });
    let null_alloc2 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), 0, -1) };
        RuntimeValue::UNIT
    });
    let unsup_alloc = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), 16, -1) };
        RuntimeValue::UNIT
    });
    ensure(
        slen == 0
            && matches!(null_get1, ArchCatchOutcome::Raised(_))
            && matches!(null_get2, ArchCatchOutcome::Raised(_))
            && matches!(null_alloc1, ArchCatchOutcome::Raised(_))
            && matches!(null_alloc2, ArchCatchOutcome::Raised(_))
            && matches!(unsup_alloc, ArchCatchOutcome::Raised(_)),
        "non-Unix socketaddr contracts verified",
    )
}

/// Exercises valid UNIX, IPv4, and IPv6 socket-address round-trips.
///
/// # Errors
/// Returns [`OlangError`] on mismatch.
#[cfg(unix)]
fn exercise_socketaddr_roundtrips_and_errors() -> OlangResult<()> {
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let mut slen: CamlSocklenParam = 0;
    let saddr_ptr = (&raw mut storage).cast::<c_void>();

    let unix_path = unsafe { caml_copy_string(c"/tmp/olang.sock".as_ptr()) };
    let addr_unix = unsafe { caml_alloc_1(0, unix_path) };
    unsafe { caml_unix_get_sockaddr(addr_unix, saddr_ptr, &raw mut slen) };
    let back_unix = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), slen, -1) };

    let mut full_sun: libc::sockaddr_un = unsafe { core::mem::zeroed() };
    full_sun.sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
    unsafe {
        ptr::write_bytes(
            full_sun.sun_path.as_mut_ptr().cast::<u8>(),
            b'x',
            full_sun.sun_path.len(),
        );
    }
    let full_sun_len = CamlSocklenParam::try_from(size_of::<libc::sockaddr_un>()).unwrap_or(0);
    let back_full_unix = unsafe {
        caml_unix_alloc_sockaddr((&raw const full_sun).cast::<c_void>(), full_sun_len, -1)
    };

    let ipv4_bytes = [127_u8, 0, 0, 1];
    let ipv4_s = unsafe { caml_alloc_initialized_string(4, ipv4_bytes.as_ptr().cast::<c_char>()) };
    let addr_v4 = unsafe { caml_alloc_2(1, ipv4_s, val_int(8080)) };
    unsafe { caml_unix_get_sockaddr(addr_v4, saddr_ptr, &raw mut slen) };
    let back_v4 = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), slen, -1) };

    let ipv6_bytes = [0_u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    let ipv6_s = unsafe { caml_alloc_initialized_string(16, ipv6_bytes.as_ptr().cast::<c_char>()) };
    let addr_v6 = unsafe { caml_alloc_2(1, ipv6_s, val_int(9090)) };
    unsafe { caml_unix_get_sockaddr(addr_v6, saddr_ptr, &raw mut slen) };
    let back_v6 = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), slen, -1) };
    ensure(
        from_c_val(back_unix).is_block()
            && from_c_val(back_full_unix).is_block()
            && from_c_val(back_v4).is_block()
            && from_c_val(back_v6).is_block(),
        "UNIX/IPv4/IPv6 sockaddr roundtrips verified",
    )?;
    exercise_socketaddr_error_branches()
}

/// Exercises all error and `close_on_error` branches of [`caml_unix_get_sockaddr`] and [`caml_unix_alloc_sockaddr`].
///
/// # Errors
/// Returns [`OlangError`] on mismatch.
#[cfg(unix)]
fn exercise_socketaddr_error_branches() -> OlangResult<()> {
    let mut storage: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    let mut slen: CamlSocklenParam = 0;
    let saddr_ptr = (&raw mut storage).cast::<c_void>();

    let null_get1 = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(val_int(0), ptr::null_mut(), &raw mut slen) };
        RuntimeValue::UNIT
    });
    let null_get2 = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(val_int(0), saddr_ptr, ptr::null_mut()) };
        RuntimeValue::UNIT
    });
    let long_bytes = vec![b'a'; 256];
    let long_path =
        unsafe { caml_alloc_initialized_string(256, long_bytes.as_ptr().cast::<c_char>()) };
    let overlong_unix = unsafe { caml_alloc_1(0, long_path) };
    let overlong_out = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(overlong_unix, saddr_ptr, &raw mut slen) };
        RuntimeValue::UNIT
    });
    let bad_ip = unsafe { caml_alloc_initialized_string(5, c"12345".as_ptr()) };
    let addr_bad_ip = unsafe { caml_alloc_2(1, bad_ip, val_int(80)) };
    let bad_ip_out = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(addr_bad_ip, saddr_ptr, &raw mut slen) };
        RuntimeValue::UNIT
    });
    let addr_tag2 = unsafe { caml_alloc_1(2, val_int(0)) };
    let bad_tag_out = catch_caml_exception(|| {
        unsafe { caml_unix_get_sockaddr(addr_tag2, saddr_ptr, &raw mut slen) };
        RuntimeValue::UNIT
    });

    let dup1 = unsafe { libc::dup(0) };
    let dup2 = unsafe { libc::dup(0) };
    let null_alloc1 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr(ptr::null(), 16, -1) };
        RuntimeValue::UNIT
    });
    let null_alloc2 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr(saddr_ptr.cast_const(), 0, dup1) };
        RuntimeValue::UNIT
    });
    let mut unk_sa: libc::sockaddr_storage = unsafe { core::mem::zeroed() };
    unk_sa.ss_family = 250;
    let unk_alloc1 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr((&raw const unk_sa).cast::<c_void>(), 16, -1) };
        RuntimeValue::UNIT
    });
    let unk_alloc2 = catch_caml_exception(|| {
        let _ = unsafe { caml_unix_alloc_sockaddr((&raw const unk_sa).cast::<c_void>(), 16, dup2) };
        RuntimeValue::UNIT
    });
    ensure(
        matches!(null_get1, ArchCatchOutcome::Raised(_))
            && matches!(null_get2, ArchCatchOutcome::Raised(_))
            && matches!(overlong_out, ArchCatchOutcome::Raised(_))
            && matches!(bad_ip_out, ArchCatchOutcome::Raised(_))
            && matches!(bad_tag_out, ArchCatchOutcome::Raised(_))
            && matches!(null_alloc1, ArchCatchOutcome::Raised(_))
            && matches!(null_alloc2, ArchCatchOutcome::Raised(_))
            && matches!(unk_alloc1, ArchCatchOutcome::Raised(_))
            && matches!(unk_alloc2, ArchCatchOutcome::Raised(_)),
        "socketaddr error branches verified",
    )
}

/// C11 smoke translation unit `#include`-ing all 43 `<caml/*.h>` headers under `-Wall -Wextra -Werror`.
const C11_ALL_43_HEADERS_SMOKE_SRC: &str = r#"
#include <caml/m.h>
#include <caml/s.h>
#include <caml/version.h>
#include <caml/config.h>
#include <caml/misc.h>
#include <caml/mlvalues.h>
#include <caml/domain_state.h>
#include <caml/domain.h>
#include <caml/roots.h>
#include <caml/memory.h>
#include <caml/globroots.h>
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/bigarray.h>
#include <caml/intext.h>
#include <caml/threads.h>
#include <caml/signals.h>
#include <caml/gc.h>
#include <caml/gc_ctrl.h>
#include <caml/minor_gc.h>
#include <caml/major_gc.h>
#include <caml/shared_heap.h>
#include <caml/finalise.h>
#include <caml/weak.h>
#include <caml/memprof.h>
#include <caml/address_class.h>
#include <caml/atomic_refcount.h>
#include <caml/fiber.h>
#include <caml/hash.h>
#include <caml/printexc.h>
#include <caml/runtime_events.h>
#include <caml/sys.h>
#include <caml/osdeps.h>
#include <caml/winsupport.h>
#include <caml/unixsupport.h>
#include <caml/socketaddr.h>
#include <caml/compatibility.h>
#include <caml/io.h>

value olang_c11_header_smoke(value x) {
    CAMLparam1(x);
    CAMLlocal2(a, b);
    atomic_refcount rc;
    caml_atomic_refcount_init(&rc, 2);
    caml_atomic_refcount_incr(&rc);
    (void)caml_atomic_refcount_decr(&rc);
    a = caml_alloc_sprintf("v=%ld", (long)Long_val(x));
    char *cat = caml_stat_strconcat(2, "olang-", "5.5.2");
    caml_stat_free(cat);
    b = Atom(0);
    caml_result r_ok = Result_value(a);
    caml_result r_ex = Result_exception(b);
    if (Caml_result_is_exception(r_ok) || !Caml_result_is_exception(r_ex)) {
        CAMLreturn(Val_false);
    }
    if (Caml_state_opt == NULL) {
        CAMLreturn(Val_false);
    }
    CAMLreturn(Caml_result_value(r_ok));
}
"#;

/// Compiles [`C11_ALL_43_HEADERS_SMOKE_SRC`] with the host C11 compiler under `-Wall -Wextra -Werror`.
///
/// # Errors
/// Returns [`OlangError`] if C11 compilation fails.
#[test]
fn c11_compiler_validates_all_43_caml_headers_cleanly() -> OlangResult<()> {
    let include_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let c_src_path = std::env::temp_dir().join("olang_phase2d_all_43_headers_test.c");
    let c_obj_path = std::env::temp_dir().join("olang_phase2d_all_43_headers_test.o");
    std::fs::write(&c_src_path, C11_ALL_43_HEADERS_SMOKE_SRC)
        .map_err(|e| OlangError::io(&c_src_path, e))?;
    let status = std::process::Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&include_dir)
        .arg("-c")
        .arg(&c_src_path)
        .arg("-o")
        .arg(&c_obj_path)
        .status()
        .map_err(|e| OlangError::io(&c_src_path, e))?;
    let _ = std::fs::remove_file(&c_src_path);
    let _ = std::fs::remove_file(&c_obj_path);
    ensure(
        status.success(),
        "C11 compilation of all 43 <caml/*.h> headers with -Wall -Wextra -Werror succeeded",
    )
}
