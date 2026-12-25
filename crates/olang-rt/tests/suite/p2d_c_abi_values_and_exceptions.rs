// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! SPEC: [`TODO_PLAN.md`](file:///Users/samuel/repos/olang/TODO_PLAN.md) §8.1 — Dense domain indices, domain lock hooks, Tag-`0` exception packets, and `caml_alloc_1..9`.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::program_entry::{format_uncaught_exception, olang_rt_run_main};
use olang_rt::ffi::{
    CAML_SCANNING_ONLY_RECENT_FRAMES, CAML_SCANNING_ONLY_YOUNG_VALUES, DomainLockHookCell,
    alloc_dense_domain_index_from_mask, caml_acquire_runtime_system, caml_alloc, caml_alloc_1,
    caml_alloc_2, caml_alloc_3, caml_alloc_4, caml_alloc_5, caml_alloc_6, caml_alloc_7,
    caml_alloc_8, caml_alloc_9, caml_alloc_array, caml_alloc_float_array,
    caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_small, caml_array_length, caml_atom,
    caml_c_thread_register, caml_c_thread_unregister, caml_convert_flag_list, caml_copy_string,
    caml_copy_string_array, caml_domain_alone, caml_domain_external_lock_hook,
    caml_domain_external_unlock_hook, caml_domain_index, caml_domain_is_holding_lock,
    caml_domain_lock, caml_domain_state_opt_ptr, caml_domain_state_ptr, caml_domain_unlock,
    caml_failwith, caml_get_public_method, caml_hash_variant, caml_is_double_array,
    caml_named_value, caml_raise_constant, caml_raise_with_arg, caml_raise_with_args,
    caml_register_named_value, caml_release_runtime_system, caml_reset_domain_lock,
    caml_string_is_c_safe, caml_sys_exit, catch_caml_exception, free_dense_domain_index_in_mask,
    from_c_val, to_c_val, write_block_words_unchecked,
};
use olang_rt::marshal::register_code_pointer;
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::BlockTag;
use std::ffi::{CStr, c_char};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Process-wide serialization lock for tests mutating global hooks or `Sys.argv`.
pub(super) static SERIAL_C_ABI_LOCK: Mutex<()> = Mutex::new(());

/// Counter incremented by [`test_lock_hook`].
pub(super) static LOCK_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_unlock_hook`].
pub(super) static UNLOCK_HOOK_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_linked_units_init_ok`].
pub(super) static LINKED_INIT_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_legacy_alloc_final_cb`].
pub(super) static LEGACY_FINAL_HITS: AtomicUsize = AtomicUsize::new(0);

/// Counter incremented by [`test_ocaml_final_closure`].
pub(super) static OCAML_FINAL_HITS: AtomicUsize = AtomicUsize::new(0);

/// Verifies `cond`, returning an [`OlangError::RuntimeFault`] with `msg` when `false`.
///
/// # Arguments
/// * `cond` - Boolean invariant to assert.
/// * `msg` - Failure explanation.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) const fn val_int(n: i64) -> i64 {
    to_c_val(RuntimeValue::from_i64_wrapping(n))
}

/// External domain-lock hook test callback.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_lock_hook() {
    let _ = LOCK_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
}

/// External domain-unlock hook test callback.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_unlock_hook() {
    let _ = UNLOCK_HOOK_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Non-raising `@__olang_linked_units_init` test callback.
///
/// # Arguments
/// * `ds` - Main domain state pointer.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_linked_units_init_ok(ds: *mut CamlDomainState) {
    if !ds.is_null() {
        let _ = LINKED_INIT_HITS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Raising `@__olang_linked_units_init` test callback for `caml_startup_exn`.
///
/// # Arguments
/// * `_ds` - Main domain state pointer.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_linked_units_init_fail(_ds: *mut CamlDomainState) {
    // SAFETY: Invoked inside `caml_startup_exn` exception trap.
    unsafe { caml_failwith(c"init boom".as_ptr()) };
}

/// Legacy `caml_alloc_final` C finalizer callback.
///
/// # Arguments
/// * `_v` - Finalized custom block `value`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_legacy_alloc_final_cb(_v: i64) {
    let _ = LEGACY_FINAL_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Entrypoint raising a malformed 2-argument `"__olang_sys_exit"` packet to verify `wosize != arg_start + 1` rejection.
///
/// # Arguments
/// * `_ds` - Active `*mut CamlDomainState`.
///
/// # Returns
/// Never returns normally (unwinds via `caml_raise_with_args`).
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn entry_raise_malformed_sys_exit(_ds: *mut CamlDomainState) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn cstr_len_elem_fn(elem: *const c_char) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn closure_double_or_raise(
    _ds: *mut CamlDomainState,
    arg: i64,
) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn closure_add2_or_raise(
    _ds: *mut CamlDomainState,
    a: i64,
    b: i64,
) -> i64 {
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn closure_add3_or_raise(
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
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn test_ocaml_final_closure(
    _ds: *mut CamlDomainState,
    _arg: i64,
) -> i64 {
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
pub(super) const fn fn_addr<F: Copy>(f: F) -> usize {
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
pub(super) fn make_registered_closure(code_addr: usize, arity: u64) -> i64 {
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
pub(super) fn dense_domain_index_camlst_opt_and_domain_lock_hooks() -> OlangResult<()> {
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
pub(super) fn standard_tag0_exception_packets_and_raise_with_args() -> OlangResult<()> {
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
pub(super) fn verify_raise_with_arg_and_args(nf_slot: i64, fail_slot: i64) -> OlangResult<()> {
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
pub(super) fn alloc_1_to_9_and_tag_validation() -> OlangResult<()> {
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
pub(super) fn verify_atom_and_alloc_1_to_9() -> OlangResult<()> {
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
pub(super) fn arrays_flags_and_mlvalues_c_helpers() -> OlangResult<()> {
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

/// Executes all `p2d_c_abi_values_and_exceptions` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_p2d_c_abi_values_and_exceptions_suite() -> OlangResult<()> {
    dense_domain_index_camlst_opt_and_domain_lock_hooks()?;
    standard_tag0_exception_packets_and_raise_with_args()?;
    alloc_1_to_9_and_tag_validation()?;
    arrays_flags_and_mlvalues_c_helpers()
}
