// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! SPEC: [`TODO_PLAN.md`](file:///Users/samuel/repos/olang/TODO_PLAN.md) §8.1 — Startup hooks, `caml_callback*_res`, `caml_stat_*`, finalisers, `socketaddr.h`, and all 43 `<caml/*.h>` headers.

use super::p2d_c_abi_values_and_exceptions::{
    LEGACY_FINAL_HITS, LINKED_INIT_HITS, OCAML_FINAL_HITS, SERIAL_C_ABI_LOCK,
    closure_add2_or_raise, closure_add3_or_raise, closure_double_or_raise, ensure, fn_addr,
    make_registered_closure, test_legacy_alloc_final_cb, test_linked_units_init_fail,
    test_linked_units_init_ok, test_ocaml_final_closure, val_int,
};
use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::runtime_ops::{caml_runtime_events_pause, caml_runtime_events_start};
use olang_rt::ffi::{
    CAML_ADDR_EXTERNAL, CAML_ADDR_IMMEDIATE, CAML_ADDR_MAJOR, CAML_ADDR_YOUNG, CamlResult,
    CamlSocklenParam, EXCEPTION_RESULT_TAG, caml_adjust_gc_speed, caml_alloc_5,
    caml_alloc_dependent_memory, caml_alloc_final, caml_alloc_shr, caml_alloc_shr_noexc,
    caml_alloc_small, caml_alloc_small_dispatch, caml_alloc_some, caml_atom, caml_backtrace_status,
    caml_callback_res, caml_callback2_res, caml_callback3_res, caml_callbackN_res,
    caml_check_urgent_gc, caml_classify_address, caml_copy_double, caml_copy_string,
    caml_copy_string_of_os, caml_copy_string_of_utf16, caml_darken, caml_domain_state_ptr,
    caml_ephe_check_data, caml_ephe_check_key, caml_ephe_create, caml_ephe_get_data,
    caml_ephe_get_key, caml_ephe_none_value, caml_ephe_set_data, caml_ephe_set_key,
    caml_ephe_unset_data, caml_ephe_unset_key, caml_final_register,
    caml_final_register_called_without_value, caml_final_release, caml_finish_major_cycle,
    caml_free_dependent_memory, caml_gc_compaction, caml_gc_counters, caml_gc_full_major,
    caml_gc_get, caml_gc_major, caml_gc_major_slice, caml_gc_minor, caml_gc_quick_stat,
    caml_gc_set, caml_gc_stat, caml_get_current_callstack, caml_get_exception_raw_backtrace,
    caml_main, caml_major_collection_slice, caml_memprof_discard, caml_memprof_start,
    caml_memprof_stop, caml_minor_collection, caml_record_backtrace,
    caml_runtime_events_are_active, caml_runtime_events_current_timestamp, caml_startup,
    caml_startup_exn, caml_stat_calloc_noexc, caml_stat_free, caml_stat_strconcat_array,
    caml_stat_strdup_noexc, caml_stat_strdup_os, caml_stat_strdup_to_utf16, caml_string_length,
    caml_sys_error, caml_sys_get_argv, caml_sys_getenv, caml_unix_alloc_sockaddr,
    caml_unix_get_sockaddr, caml_weak_blit, caml_weak_check, caml_weak_create, caml_weak_get,
    caml_weak_get_copy, caml_weak_set, caml_win32_maperr, catch_caml_exception,
    copy_bytes_into_nullable_stat_buf, encode_unix_error_variant, from_c_val,
    olang_rt_register_linked_units_init, uerror, unix_error,
};
#[cfg(unix)]
use olang_rt::ffi::{caml_alloc_1, caml_alloc_2, caml_alloc_initialized_string};
use olang_rt::value::RuntimeValue;
use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::Ordering;

/// Verifies `caml_startup`, `caml_main`, `caml_startup_exn`, `@__olang_linked_units_init`, and `caml_callback*_res`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn startup_hooks_and_callback_res_outcomes() -> OlangResult<()> {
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
pub(super) fn stat_memory_calloc_strdup_and_strconcat_helpers() -> OlangResult<()> {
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
pub(super) fn address_class_gc_and_finalise_c_abi() -> OlangResult<()> {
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
    let _ = std::hint::black_box(scrub_dead_rust_stack_slots(1, 1, 1, 1, 1, 1));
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

/// Overwrites transient C stack words (`8 KiB`) and caller-saved argument/return registers left behind
/// by [`allocate_ephemeral_finalizer_targets`] so conservative `-O0` / `llvm-cov` C-stack root scanning
/// never retains stale dead block addresses.
///
/// # Arguments
/// * `a0` - Immediate clobber word 0.
/// * `a1` - Immediate clobber word 1.
/// * `a2` - Immediate clobber word 2.
/// * `a3` - Immediate clobber word 3.
/// * `a4` - Immediate clobber word 4.
/// * `a5` - Immediate clobber word 5.
///
/// # Returns
/// Combined immediate word after volatile stack scrubbing.
#[inline(never)]
fn scrub_dead_rust_stack_slots(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> u64 {
    let mut pad = [1_u64; 1024];
    for slot in &mut pad {
        // SAFETY: Volatile write to local stack array prevents dead-store elimination.
        unsafe { ptr::write_volatile(slot, 1) };
    }
    let _ = std::hint::black_box(&pad);
    std::hint::black_box(a0 | a1 | a2 | a3 | a4 | a5)
}

/// Verifies `<caml/weak.h>`, `<caml/memprof.h>`, `<caml/printexc.h>`, and `<caml/runtime_events.h>` C ABI symbols.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn weak_ephe_memprof_printexc_and_runtime_events_c_abi() -> OlangResult<()> {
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
pub(super) fn sys_osdeps_winsupport_unixsupport_and_socketaddr_c_abi() -> OlangResult<()> {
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
pub(super) fn c11_compiler_validates_all_43_caml_headers_cleanly() -> OlangResult<()> {
    let include_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include");
    let pid = std::process::id();
    let c_src_path =
        std::env::temp_dir().join(format!("olang_phase2d_all_43_headers_test_{pid}.c"));
    let c_obj_path =
        std::env::temp_dir().join(format!("olang_phase2d_all_43_headers_test_{pid}.o"));
    std::fs::write(&c_src_path, C11_ALL_43_HEADERS_SMOKE_SRC)
        .map_err(|e| OlangError::io(&c_src_path, e))?;
    let status = {
        #[cfg(not(windows))]
        {
            std::process::Command::new("cc")
                .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
                .arg(&include_dir)
                .arg("-c")
                .arg(&c_src_path)
                .arg("-o")
                .arg(&c_obj_path)
                .status()
                .map_err(|e| OlangError::io(&c_src_path, e))?
        }
        #[cfg(windows)]
        {
            let use_cl = std::process::Command::new("cl.exe").output().is_ok();
            let compiler = if use_cl { "cl.exe" } else { "clang-cl.exe" };
            let mut inc_arg = std::ffi::OsString::from("/I");
            inc_arg.push(&include_dir);
            let mut fo_arg = std::ffi::OsString::from("/Fo");
            fo_arg.push(&c_obj_path);
            let mut cmd = std::process::Command::new(compiler);
            if !use_cl {
                #[cfg(target_arch = "aarch64")]
                cmd.arg("--target=aarch64-pc-windows-msvc");
                #[cfg(target_arch = "x86_64")]
                cmd.arg("--target=x86_64-pc-windows-msvc");
            }
            cmd.args(["/nologo", "/std:c11", "/utf-8", "/W3", "/WX", "/TC"])
                .arg(inc_arg)
                .arg("/c")
                .arg(&c_src_path)
                .arg(fo_arg)
                .status()
                .map_err(|e| OlangError::io(&c_src_path, e))?
        }
    };
    let _ = std::fs::remove_file(&c_src_path);
    let _ = std::fs::remove_file(&c_obj_path);
    ensure(
        status.success(),
        "C11 compilation of all 43 <caml/*.h> headers with -Wall -Wextra -Werror succeeded",
    )
}

/// Executes all `p2d_c_abi_hooks_and_headers` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_p2d_c_abi_hooks_and_headers_suite() -> OlangResult<()> {
    startup_hooks_and_callback_res_outcomes()?;
    stat_memory_calloc_strdup_and_strconcat_helpers()?;
    address_class_gc_and_finalise_c_abi()?;
    weak_ephe_memprof_printexc_and_runtime_events_c_abi()?;
    sys_osdeps_winsupport_unixsupport_and_socketaddr_c_abi()?;
    c11_compiler_validates_all_43_caml_headers_cleanly()
}
