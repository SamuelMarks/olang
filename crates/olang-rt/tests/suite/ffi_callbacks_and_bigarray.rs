// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `<caml/*.h>` C FFI allocation, callbacks, `Bigarray`, fibers (`resume`/`discontinue`/`reperform`), and vtables.

use super::services_hash_marshal_events::{TEST_CUSTOM_OPS_A, TEST_CUSTOM_OPS_NULL_ID, ensure};
use olang_error::OlangResult;
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::bigarray::{
    BIGARRAY_CUSTOM_OPS, CAML_BA_EXTERNAL, CAML_BA_MAX_NUM_DIMS, CamlBaArray, CamlBaProxy,
    alloc_bigarray_buffer, caml_ba_alloc, caml_ba_alloc_dims_slice, caml_ba_byte_size,
    checked_bigarray_bytes, element_byte_width,
};
use olang_rt::ffi::runtime_ops::{
    caml_compare, caml_equal, caml_greaterequal, caml_greaterthan, caml_hash,
    caml_input_value_from_bytes, caml_input_value_from_string, caml_lessequal, caml_lessthan,
    caml_marshal_data_size, caml_notequal, caml_output_value_to_buffer, caml_output_value_to_bytes,
    caml_output_value_to_string, caml_runtime_events_advance_cursor,
    caml_runtime_events_create_cursor, caml_runtime_events_free_cursor, caml_runtime_events_pause,
    caml_runtime_events_resume, caml_runtime_events_snapshot_rings, caml_runtime_events_start,
    caml_runtime_events_user_write, olang_rt_alloc_double_array, olang_rt_alloc_shr,
    olang_rt_alloc_stack, olang_rt_c_call_gc, olang_rt_call_gc, olang_rt_discontinue,
    olang_rt_domain_join, olang_rt_domain_spawn, olang_rt_lookup_method, olang_rt_perform,
    olang_rt_pop_exn_trap, olang_rt_push_exn_trap, olang_rt_raise, olang_rt_reperform,
    olang_rt_resume, olang_rt_runstack,
};
use olang_rt::ffi::{
    EXCEPTION_RESULT_TAG, caml_acquire_runtime_system, caml_alloc, caml_alloc_custom,
    caml_alloc_custom_mem, caml_alloc_float_array, caml_alloc_initialized_string, caml_alloc_shr,
    caml_alloc_small, caml_alloc_some, caml_alloc_string, caml_alloc_tuple, caml_array_bound_error,
    caml_c_thread_register, caml_c_thread_unregister, caml_callback, caml_callback_exn,
    caml_callback2, caml_callback2_exn, caml_callback3, caml_callback3_exn, caml_callbackN,
    caml_callbackN_exn, caml_copy_double, caml_copy_int32, caml_copy_int64, caml_copy_nativeint,
    caml_copy_string, caml_domain_state_ptr, caml_enter_blocking_section, caml_failwith,
    caml_initialize, caml_invalid_argument, caml_leave_blocking_section, caml_local_roots_ptr,
    caml_main, caml_modify, caml_modify_generational_global_root, caml_named_value, caml_raise,
    caml_raise_constant, caml_raise_end_of_file, caml_raise_not_found, caml_raise_out_of_memory,
    caml_raise_stack_overflow, caml_raise_sys_error, caml_raise_with_arg, caml_raise_with_string,
    caml_raise_zero_divide, caml_register_custom_operations,
    caml_register_generational_global_root, caml_register_global_root, caml_register_named_value,
    caml_release_runtime_system, caml_remove_generational_global_root, caml_remove_global_root,
    caml_startup, caml_string_length, catch_caml_exception, from_c_val,
    promote_current_domain_minor, to_c_val,
};
use olang_rt::runtime_events::CursorId;
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};
use std::ffi::c_void;
use std::ptr;

/// Converts a pointer-sized function item/pointer to `usize` without `as` casts or `transmute`.
///
/// # Arguments
/// * `func` - Function pointer value (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Raw code address.
pub(super) const fn fn_ptr_addr<F: Copy>(func: F) -> usize {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: `F` is a function pointer with `size_of::<F>() == size_of::<usize>()`.
    unsafe { ptr::from_ref(&func).cast::<usize>().read() }
}

/// Converts a pointer-sized C function pointer to `*const c_void` without `as` casts or `transmute`.
///
/// # Arguments
/// * `func` - C function pointer (`size_of::<F>() == size_of::<*const c_void>()`).
///
/// # Returns
/// Untyped code pointer.
pub(super) const fn fn_ptr_void<F: Copy>(func: F) -> *const c_void {
    const { assert!(size_of::<F>() == size_of::<*const c_void>()) };
    // SAFETY: `F` is a function pointer with pointer-width representation on POSIX/Darwin/ELF.
    unsafe { ptr::from_ref(&func).cast::<*const c_void>().read() }
}

/// Reinterprets a non-null `dlsym` `*mut c_void` symbol address as C function pointer `F`.
///
/// # Arguments
/// * `sym` - Non-null symbol pointer returned by `libc::dlsym`.
///
/// # Returns
/// Typed C function pointer `F`.
///
/// # Safety
/// Caller must ensure `sym` points to a valid function matching signature `F`.
pub(super) const unsafe fn void_ptr_to_fn<F: Copy>(sym: *mut c_void) -> F {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    // SAFETY: Caller guarantees `sym` is a valid C symbol matching function pointer `F`.
    unsafe { ptr::from_ref(&sym).cast::<F>().read() }
}

/// Converts a 1-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
pub(super) fn cl1_addr(f: extern "C" fn(*mut CamlDomainState, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Converts a 2-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
pub(super) fn cl2_addr(f: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Converts a 3-arg closure code pointer to `usize`.
///
/// # Arguments
/// * `f` - Closure function pointer.
///
/// # Returns
/// Raw code address.
pub(super) fn cl3_addr(f: extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64) -> usize {
    fn_ptr_addr(f)
}

/// Sample 1-word OCaml closure `(ds, x) -> x + 1` (tagged).
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged `x + 1`.
pub(super) extern "C" fn sample_cl_inc(_ds: *mut CamlDomainState, x: i64) -> i64 {
    let v = RuntimeValue::from_raw(x.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(v.saturating_add(1))
        .raw()
        .cast_signed()
}

/// Sample 3-word OCaml closure `(ds, cap, a1, a2) -> cap + a1 + a2`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `cap` - Captured integer.
/// * `a1` - First explicit argument.
/// * `a2` - Second explicit argument.
///
/// # Returns
/// Tagged sum.
pub(super) extern "C" fn sample_cl_sum3(
    _ds: *mut CamlDomainState,
    cap: i64,
    a1: i64,
    a2: i64,
) -> i64 {
    let c = RuntimeValue::from_raw(cap.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let x = RuntimeValue::from_raw(a1.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let y = RuntimeValue::from_raw(a2.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(c.saturating_add(x).saturating_add(y))
        .raw()
        .cast_signed()
}

/// Inner 2-word closure `(ds, captured_a, b) -> captured_a + b`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `a` - Captured integer.
/// * `b` - Explicit argument.
///
/// # Returns
/// Tagged sum.
pub(super) extern "C" fn sample_cl_add2(_ds: *mut CamlDomainState, a: i64, b: i64) -> i64 {
    let va = RuntimeValue::from_raw(a.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let vb = RuntimeValue::from_raw(b.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(va.saturating_add(vb))
        .raw()
        .cast_signed()
}

/// Sample 1-arg closure returning another 1-arg closure (exercising over-application).
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `a` - Outer argument.
///
/// # Returns
/// Newly allocated inner closure.
pub(super) extern "C" fn sample_cl_make_adder(_ds: *mut CamlDomainState, a: i64) -> i64 {
    // SAFETY: Allocating 3-word closure `[sample_cl_add2, Val_long(arity=1), env0=a]`.
    unsafe {
        let cl = from_c_val(caml_alloc_shr(3, u32::from(BlockTag::Closure.to_byte())));
        if let Ok(p) = cl.as_block_ptr() {
            p.write(u64::try_from(cl2_addr(sample_cl_add2)).unwrap_or(0));
            p.add(1).write(3);
            p.add(2).write(a.cast_unsigned());
        }
        cl.raw().cast_signed()
    }
}

/// Sample closure triggering minor GC promotion mid-callback (for `ffi_alloc.c`).
///
/// # Arguments
/// * `ds` - Domain state pointer.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged `2 * x`.
pub(super) extern "C" fn sample_cl_gc_mul2(ds: *mut CamlDomainState, x: i64) -> i64 {
    // SAFETY: Triggering minor GC while `ffi_alloc.c` holds `CAMLparam2`/`CAMLlocal3`.
    unsafe { olang_rt_call_gc(ds, 64) };
    let vx = RuntimeValue::from_raw(x.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    RuntimeValue::from_i64_wrapping(vx.saturating_mul(2))
        .raw()
        .cast_signed()
}

/// Sample closure raising `Not_found`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Unused argument.
///
/// # Returns
/// Never returns normally (unwinds via `caml_raise_not_found`).
pub(super) extern "C" fn sample_cl_raise_not_found(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    // SAFETY: Executed inside `catch_caml_exception` / `caml_callback_exn`.
    unsafe { caml_raise_not_found() }
}

/// Builds an arity-`arity` `Closure_tag` block with `code_addr` and `caps`.
///
/// # Arguments
/// * `code_addr` - Function address.
/// * `arity` - Closure arity.
/// * `caps` - Captured environment slice.
///
/// # Returns
/// Allocated closure `value`.
///
/// # Safety
/// Safe on an attached domain.
pub(super) unsafe fn build_test_closure(
    code_addr: usize,
    arity: u64,
    caps: &[RuntimeValue],
) -> i64 {
    let wosize = u64::try_from(caps.len().saturating_add(2)).unwrap_or(2);
    // SAFETY: Allocating in shared major heap.
    let cl = unsafe { caml_alloc_shr(wosize, u32::from(BlockTag::Closure.to_byte())) };
    let p =
        ptr::with_exposed_provenance_mut::<u64>(usize::try_from(cl.cast_unsigned()).unwrap_or(0));
    if !p.is_null() {
        // SAFETY: `cl` has `caps.len() + 2` words.
        unsafe {
            p.write(u64::try_from(code_addr).unwrap_or(0));
            p.add(1).write((arity << 1) | 1);
            let mut idx = 0_usize;
            while let Some(c) = caps.get(idx) {
                p.add(idx.saturating_add(2)).write(c.raw());
                idx = idx.saturating_add(1);
            }
        }
    }
    cl
}

/// RAII guard detaching a `libtest` worker thread from `StwCoordinator` upon test completion so
/// reused or idle `libtest` pool threads never stall concurrent STW minor/major handshakes.
pub(super) struct DetachTestThreadOnDrop;

impl Drop for DetachTestThreadOnDrop {
    fn drop(&mut self) {
        // SAFETY: Test body has completed and holds no live unrooted young nursery pointers.
        unsafe {
            let _ = caml_c_thread_unregister();
        }
    }
}

/// Exercises `<caml/{alloc,memory,custom,threads,fail}.h>` C FFI entrypoints and exception unwinding.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any allocation, root registration, thread hook, or exception unwind fails.
pub(super) fn ffi_alloc_memory_threads_and_exceptions() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising `<caml/*.h>` C ABI entrypoints within controlled test traps.
    unsafe {
        caml_startup(ptr::null_mut());
        caml_main(ptr::null_mut());
        let ds = caml_domain_state_ptr();
        ensure(
            !ds.is_null() && !caml_local_roots_ptr().is_null(),
            "ds & roots",
        )?;

        let mut g_root: i64 = to_c_val(RuntimeValue::from_i64_wrapping(7));
        let mut gen_root: i64 = to_c_val(RuntimeValue::from_i64_wrapping(9));
        caml_register_global_root(&raw mut g_root);
        caml_register_generational_global_root(&raw mut gen_root);
        caml_modify_generational_global_root(&raw mut gen_root, g_root);
        caml_modify_generational_global_root(ptr::null_mut(), 0);
        caml_modify(ptr::null_mut(), 0);

        let tup = caml_alloc_tuple(2);
        let young_pair = caml_alloc_small(1, 0);
        let shr_blk = caml_alloc_shr(2, 0);
        caml_initialize(from_c_val(tup).as_block_ptr()?.cast::<i64>(), young_pair);
        caml_modify(
            from_c_val(shr_blk).as_block_ptr()?.cast::<i64>(),
            young_pair,
        );
        let _ = caml_alloc(0, 0);
        let _ = caml_alloc(300, 0);
        let _ = caml_alloc_some(g_root);
        for _ in 0..1100 {
            let _ = caml_alloc(256, 0);
        }
        promote_current_domain_minor()?;
        caml_remove_global_root(&raw mut g_root);
        caml_remove_generational_global_root(&raw mut gen_root);

        let s0 = caml_alloc_string(5);
        let s1 = caml_copy_string(c"hello".as_ptr());
        let _ = caml_copy_string(ptr::null());
        let _ = caml_alloc_initialized_string(0, ptr::null());
        ensure(
            caml_string_length(s0) == 5 && caml_string_length(s1) == 5,
            "str len",
        )?;
        let _ = (
            caml_copy_double(6.5),
            caml_copy_int32(-12),
            caml_copy_int64(123_456),
            caml_copy_nativeint(-99),
            caml_alloc_float_array(0),
            caml_alloc_float_array(3),
        );

        caml_register_custom_operations(ptr::null());
        caml_register_custom_operations(&raw const TEST_CUSTOM_OPS_NULL_ID);
        caml_register_custom_operations(&raw const TEST_CUSTOM_OPS_A);
        let _ = caml_alloc_custom(&raw const TEST_CUSTOM_OPS_A, 8, 128, 1024);
        let _ = caml_alloc_custom_mem(&raw const TEST_CUSTOM_OPS_A, 16, 100_000);

        caml_enter_blocking_section();
        caml_leave_blocking_section();
        caml_release_runtime_system();
        let thr_ok = std::thread::spawn(|| {
            let r1 = caml_c_thread_register();
            caml_release_runtime_system();
            caml_acquire_runtime_system();
            let u1 = caml_c_thread_unregister();
            let u2 = caml_c_thread_unregister();
            r1 == 1 && u1 == 1 && u2 == 0
        })
        .join()
        .unwrap_or(false);
        caml_acquire_runtime_system();
        ensure(thr_ok, "foreign thread")?;

        ensure(caml_named_value(ptr::null()).is_null(), "null named_value")?;
        let key_s = caml_copy_string(c"slot_k".as_ptr());
        let _ = caml_register_named_value(key_s, g_root);
        let _ = caml_register_named_value(key_s, to_c_val(RuntimeValue::from_i64_wrapping(88)));
        ensure(!caml_named_value(c"slot_k".as_ptr()).is_null(), "slot_k")?;
        verify_c_fail_h_raisers()
    }
}

/// Exercises all 13 `<caml/fail.h>` raise entrypoints inside [`catch_caml_exception`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any raise entrypoint fails to unwind cleanly.
///
/// # Safety
/// Caller must hold the active OCaml runtime on an attached domain.
pub(super) unsafe fn verify_c_fail_h_raisers() -> OlangResult<()> {
    // SAFETY: Raising and catching each `<caml/fail.h>` helper on the active domain.
    unsafe {
        let raisers: [fn(); 13] = [
            || caml_raise(caml_alloc_shr(1, 0)),
            || caml_raise_constant(to_c_val(RuntimeValue::UNIT)),
            || caml_raise_with_arg(to_c_val(RuntimeValue::UNIT), to_c_val(RuntimeValue::TRUE)),
            || caml_raise_with_string(*caml_named_value(c"Failure".as_ptr()), c"b".as_ptr()),
            || caml_failwith(c"f".as_ptr()),
            || caml_invalid_argument(c"i".as_ptr()),
            || caml_raise_out_of_memory(),
            || caml_raise_stack_overflow(),
            || caml_raise_sys_error(caml_copy_string(c"e".as_ptr())),
            || caml_raise_end_of_file(),
            || caml_raise_zero_divide(),
            || caml_raise_not_found(),
            || caml_array_bound_error(),
        ];
        for r in raisers {
            ensure(
                matches!(
                    catch_caml_exception(|| {
                        r();
                        RuntimeValue::UNIT
                    }),
                    ArchCatchOutcome::Raised(_)
                ),
                "fail.h unwind",
            )?;
        }
    }
    Ok(())
}

/// 0-arg C external fixture.
///
/// # Returns
/// Constant `10`.
pub(super) const extern "C" fn c_ext0() -> i64 {
    10
}
/// 2-arg C external fixture.
///
/// # Arguments
/// * `arg0` - First arg.
/// * `arg1` - Second arg.
///
/// # Returns
/// Sum.
pub(super) const extern "C" fn c_ext2(arg0: i64, arg1: i64) -> i64 {
    arg0.saturating_add(arg1)
}
/// 8-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
/// * `arg6` - Arg 6.
/// * `arg7` - Arg 7.
///
/// # Returns
/// Sum of 8 arguments.
pub(super) const extern "C" fn c_ext8(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
    arg6: i64,
    arg7: i64,
) -> i64 {
    arg0.saturating_add(arg1)
        .saturating_add(arg2)
        .saturating_add(arg3)
        .saturating_add(arg4)
        .saturating_add(arg5)
        .saturating_add(arg6)
        .saturating_add(arg7)
}

/// Exercises `<caml/callback.h>` and `<caml/bigarray.h>` C FFI entrypoints and proxy finalization.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any callback or Bigarray assertion fails.
pub(super) fn ffi_callbacks_and_bigarray() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising callbacks and Bigarray C ABI calls.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_sum3 = build_test_closure(
            cl3_addr(sample_cl_sum3),
            2,
            &[RuntimeValue::from_i64_wrapping(100)],
        );
        let cl_over = build_test_closure(cl1_addr(sample_cl_make_adder), 1, &[]);
        let cl_raise = build_test_closure(cl1_addr(sample_cl_raise_not_found), 1, &[]);

        let v5 = to_c_val(RuntimeValue::from_i64_wrapping(5));
        let v7 = to_c_val(RuntimeValue::from_i64_wrapping(7));
        let partial = caml_callback(cl_sum3, v5);
        let mut args2 = [v5, v7];
        ensure(
            from_c_val(caml_callback(partial, v7)).to_int63()?.raw() == 112
                && from_c_val(caml_callback2(cl_over, v5, v7))
                    .to_int63()?
                    .raw()
                    == 12
                && (caml_callback_exn(cl_raise, v5) & 3) == EXCEPTION_RESULT_TAG
                && from_c_val(caml_callback_exn(cl_inc, v5)).to_int63()?.raw() == 6
                && from_c_val(caml_callback2_exn(cl_sum3, v5, v7))
                    .to_int63()?
                    .raw()
                    == 112
                && from_c_val(caml_callbackN_exn(cl_sum3, 2, args2.as_mut_ptr()))
                    .to_int63()?
                    .raw()
                    == 112
                && (caml_callback3_exn(cl_inc, v5, v5, v5) & 3) == EXCEPTION_RESULT_TAG,
            "callbacks",
        )?;

        for k in 0x00..=0x0D {
            ensure(element_byte_width(k)? >= 1, "ba kind")?;
        }
        ensure(
            element_byte_width(0x55).is_err()
                && checked_bigarray_bytes(0, &[0_i64; CAML_BA_MAX_NUM_DIMS.saturating_add(1)])
                    .is_err()
                && checked_bigarray_bytes(0, &[-1]).is_err()
                && checked_bigarray_bytes(0x0B, &[i64::MAX, 2]).is_err(),
            "ba bounds",
        )?;
        let mut ext_buf = [0_u64; 4];
        let ba_ext = caml_ba_alloc_dims_slice(
            0x01 | CAML_BA_EXTERNAL,
            (&raw mut ext_buf).cast::<c_void>(),
            &[4],
        )?;
        let dims2 = [3_i64, 4_i64];
        let ba_mgd = caml_ba_alloc(0x00, 2, ptr::null_mut(), dims2.as_ptr());
        let _ = caml_ba_alloc(0x02, 0, ptr::null_mut(), ptr::null());
        let desc_ptr = from_c_val(ba_mgd)
            .as_block_ptr()?
            .add(1)
            .cast::<CamlBaArray>();
        ensure(caml_ba_byte_size(desc_ptr) == 48, "ba byte_size")?;
        if let Some(fin) = BIGARRAY_CUSTOM_OPS.finalize {
            fin(to_c_val(ba_ext));
            fin(ba_mgd);
            let (proxy_buf, proxy_cap) = alloc_bigarray_buffer(16)?;
            (*desc_ptr).proxy = Box::into_raw(Box::new(CamlBaProxy {
                refcount: std::sync::atomic::AtomicUsize::new(2),
                data: proxy_buf,
                size: u64::try_from(proxy_cap).unwrap_or(16),
                origin: olang_rt::ffi::bigarray::BaBufferOrigin::RustAligned {
                    alloc_bytes: proxy_cap,
                },
            }));
            fin(ba_mgd);
            fin(ba_mgd);
            (*desc_ptr).proxy = Box::into_raw(Box::new(CamlBaProxy {
                refcount: std::sync::atomic::AtomicUsize::new(1),
                data: ptr::null_mut(),
                size: 0,
                origin: olang_rt::ffi::bigarray::BaBufferOrigin::Borrowed,
            }));
            fin(ba_mgd);
            fin(ba_mgd);
        }
    }
    Ok(())
}

/// Exercises `@olang_rt_*` runtime calls, polymorphic comparison/hash, `Marshal`, and `Runtime_events` FFI.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any runtime op or FFI primitive fails.
pub(super) fn ffi_runtime_ops_compare_marshal_and_events() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising `@olang_rt_*` and stdlib C FFI primitives on attached thread domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_sum3 = build_test_closure(
            cl3_addr(sample_cl_sum3),
            2,
            &[RuntimeValue::from_i64_wrapping(100)],
        );
        let cl_raise = build_test_closure(cl1_addr(sample_cl_raise_not_found), 1, &[]);

        olang_rt_call_gc(ptr::null_mut(), 16);
        let hdr_raw =
            GcHeaderWord::encode(Wosize::new(2)?, GcColor::Zero, BlockTag::Structured(1)).raw();
        let _ = olang_rt_alloc_shr(ds, hdr_raw.cast_signed());
        let _ = olang_rt_alloc_double_array(ds, 2);

        let vtbl = from_c_val(caml_alloc_shr(6, 0));
        let vp = vtbl.as_block_ptr()?;
        vp.write(RuntimeValue::from_i64_wrapping(2).raw());
        vp.add(1).write(RuntimeValue::UNIT.raw());
        vp.add(2).write(from_c_val(cl_inc).raw());
        vp.add(3).write(RuntimeValue::from_i64_wrapping(10).raw());
        vp.add(4).write(from_c_val(cl_sum3).raw());
        vp.add(5).write(RuntimeValue::from_i64_wrapping(20).raw());
        let obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        obj.as_block_ptr()?.write(vtbl.raw());
        obj.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(1).raw());
        let m1 = olang_rt_lookup_method(obj.raw().cast_signed(), 20, 42);
        let mut all_match = true;
        for _ in 0..64 {
            all_match &= m1 == olang_rt_lookup_method(obj.raw().cast_signed(), 20, 42);
        }
        ensure(all_match, "method cache")?;

        let a8 = [1_i64, 2, 3, 4, 5, 6, 7, 8];
        let f0: extern "C" fn() -> i64 = c_ext0;
        let f2: extern "C" fn(i64, i64) -> i64 = c_ext2;
        let f8: extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 = c_ext8;
        let p0 = fn_ptr_void(f0);
        let p2 = fn_ptr_void(f2);
        let p8 = fn_ptr_void(f8);
        ensure(
            olang_rt_c_call_gc(ds, p0, 0, ptr::null()) == 10
                && olang_rt_c_call_gc(ds, p2, 2, a8.as_ptr()) == 3
                && olang_rt_c_call_gc(ds, p8, 8, a8.as_ptr()) == 36,
            "c_call_gc",
        )?;

        let tok = olang_rt_push_exn_trap(ds);
        olang_rt_pop_exn_trap(ds, tok);
        let dom_ok = olang_rt_domain_spawn(from_c_val(cl_inc).raw().cast_signed());
        let _ = olang_rt_domain_join(dom_ok);
        let dom_exn = olang_rt_domain_spawn(from_c_val(cl_raise).raw().cast_signed());
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_domain_join(dom_exn);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ) && matches!(
                catch_caml_exception(|| olang_rt_raise(ds, RuntimeValue::UNIT.raw().cast_signed())),
                ArchCatchOutcome::Raised(_)
            ),
            "domain & raise",
        )?;

        let f_ptr = olang_rt_alloc_stack(1, 1, 1);
        let _ = olang_rt_runstack(
            f_ptr,
            from_c_val(cl_inc).raw().cast_signed(),
            RuntimeValue::from_i64_wrapping(9).raw().cast_signed(),
        );
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_perform(ptr::null_mut(), 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "unhandled perform",
        )
    }
}

/// Exercises polymorphic comparison, `caml_hash`, `Marshal`, and `Runtime_events` C FFI entrypoints.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any comparison, marshal, or runtime-events FFI call fails.
pub(super) fn ffi_compare_marshal_and_runtime_events() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising stdlib C FFI primitives on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let s1 = caml_copy_string(c"hello".as_ptr());
        let t1 = to_c_val(RuntimeValue::from_i64_wrapping(3));
        let t2 = to_c_val(RuntimeValue::from_i64_wrapping(8));
        let _ = caml_compare(t1, t2);
        let _ = caml_equal(t1, t1);
        let _ = caml_notequal(t1, t2);
        let _ = caml_lessthan(t1, t2);
        let _ = caml_lessequal(t1, t1);
        let _ = caml_greaterthan(t2, t1);
        let _ = caml_greaterequal(t2, t2);
        let _ = caml_hash(t2, t2, t1, s1);

        let nil_f = to_c_val(RuntimeValue::UNIT);
        let mb = caml_output_value_to_bytes(s1, nil_f);
        let ms = caml_output_value_to_string(s1, nil_f);
        let _ = caml_marshal_data_size(mb, nil_f);
        let _ = caml_input_value_from_bytes(mb, nil_f);
        let _ = caml_input_value_from_string(ms, nil_f);
        let ob = caml_alloc_string(128);
        let _ = caml_output_value_to_buffer(
            ob,
            nil_f,
            to_c_val(RuntimeValue::from_i64_wrapping(128)),
            s1,
            nil_f,
        );

        let cur_pre = caml_runtime_events_create_cursor(nil_f);
        let _ = caml_runtime_events_snapshot_rings(cur_pre);
        let _ = caml_runtime_events_free_cursor(cur_pre);
        let _ = caml_runtime_events_start();
        let cur = caml_runtime_events_create_cursor(nil_f);
        let _ =
            caml_runtime_events_user_write(t1, s1, to_c_val(RuntimeValue::from_i64_wrapping(5)));
        let _ = caml_runtime_events_snapshot_rings(cur);
        let _ = caml_runtime_events_advance_cursor(cur, nil_f, caml_copy_int64(2));
        let _ = caml_runtime_events_pause();
        let _ = caml_runtime_events_resume();
        let _ = caml_runtime_events_free_cursor(cur);
        let _ = CursorId(1);
        ensure(
            caml_equal(t1, t1) == to_c_val(RuntimeValue::TRUE),
            "caml_equal",
        )
    }
}

/// 4-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn sample_cl4(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3);
    arg0
}

/// 5-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
/// * `arg4` - Word 4.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn sample_cl5(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4);
    arg0
}

/// 6-word closure fixture.
///
/// # Arguments
/// * `_ds` - Domain state.
/// * `arg0` - Word 0.
/// * `arg1` - Word 1.
/// * `arg2` - Word 2.
/// * `arg3` - Word 3.
/// * `arg4` - Word 4.
/// * `arg5` - Word 5.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn sample_cl6(
    _ds: *mut CamlDomainState,
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5);
    arg0
}

/// 1-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext1(arg0: i64) -> i64 {
    arg0
}
/// 3-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext3(arg0: i64, arg1: i64, arg2: i64) -> i64 {
    let _ = (arg1, arg2);
    arg0
}
/// 4-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext4(arg0: i64, arg1: i64, arg2: i64, arg3: i64) -> i64 {
    let _ = (arg1, arg2, arg3);
    arg0
}
/// 5-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext5(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4);
    arg0
}
/// 6-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext6(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5);
    arg0
}
/// 7-arg C external fixture.
///
/// # Arguments
/// * `arg0` - Arg 0.
/// * `arg1` - Arg 1.
/// * `arg2` - Arg 2.
/// * `arg3` - Arg 3.
/// * `arg4` - Arg 4.
/// * `arg5` - Arg 5.
/// * `arg6` - Arg 6.
///
/// # Returns
/// `arg0`.
pub(super) const extern "C" fn c_ext7(
    arg0: i64,
    arg1: i64,
    arg2: i64,
    arg3: i64,
    arg4: i64,
    arg5: i64,
    arg6: i64,
) -> i64 {
    let _ = (arg1, arg2, arg3, arg4, arg5, arg6);
    arg0
}

/// Fiber body closure performing `eff` on the active fiber.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect descriptor word.
///
/// # Returns
/// Resumption value word.
pub(super) extern "C" fn perform_body(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Performing `eff` on active fiber.
    unsafe { olang_rt_perform(ptr::null_mut(), eff) }
}

/// Shared continuation word forwarded by [`inner_reperf`].
pub(super) static REPERF_K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Inner fiber body invoking `olang_rt_reperform` to walk up to the enclosing fiber.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff2` - Effect descriptor word.
///
/// # Returns
/// Resumption value word.
pub(super) extern "C" fn inner_reperf(_ds: *mut CamlDomainState, eff2: i64) -> i64 {
    let kp2 =
        ptr::without_provenance_mut::<c_void>(REPERF_K.load(std::sync::atomic::Ordering::SeqCst));
    // SAFETY: Forwarding `kp2` from `f_mid` up to `f_reperf_outer`.
    unsafe { olang_rt_reperform(kp2, eff2) }
}

/// Outer fiber body entering an inner fiber that forwards an intercepted effect via `olang_rt_reperform`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `eff` - Effect descriptor word.
///
/// # Returns
/// Intercepted continuation word.
pub(super) extern "C" fn reperf_body(_ds: *mut CamlDomainState, eff: i64) -> i64 {
    // SAFETY: Entering `f_mid` inside `f_reperf_outer` so `reperform` intercepts at `f_reperf_outer`.
    unsafe {
        let f_mid = olang_rt_alloc_stack(1, 1, 1);
        let cl_ir = build_test_closure(cl1_addr(inner_reperf), 1, &[]);
        olang_rt_runstack(f_mid, from_c_val(cl_ir).raw().cast_signed(), eff)
    }
}

/// Exercises `@olang_rt_resume`, `@olang_rt_discontinue`, and `@olang_rt_reperform` FFI entrypoints.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any fiber FFI transition fails.
pub(super) fn ffi_fiber_resume_discontinue_and_reperform() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising fiber FFI entrypoints on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let cl_perf = build_test_closure(cl1_addr(perform_body), 1, &[]);
        let f_outer = olang_rt_alloc_stack(1, 1, 1);
        let k1_word = olang_rt_runstack(f_outer, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k1_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k1_word).unwrap_or(0));
        let res_ok = olang_rt_resume(
            k1_ptr,
            from_c_val(cl_inc).raw().cast_signed(),
            RuntimeValue::from_i64_wrapping(4).raw().cast_signed(),
        );
        ensure(
            RuntimeValue::from_raw(res_ok.cast_unsigned())
                .to_int63()?
                .raw()
                == 5,
            "olang_rt_resume",
        )?;
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_resume(k1_ptr, from_c_val(cl_inc).raw().cast_signed(), 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "double olang_rt_resume raises Continuation_already_resumed",
        )?;

        let f_out2 = olang_rt_alloc_stack(1, 1, 1);
        let k2_word = olang_rt_runstack(f_out2, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k2_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k2_word).unwrap_or(0));
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_reperform(k2_ptr, 1);
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "reperform at root raises Unhandled",
        )?;
        let f_inner = olang_rt_alloc_stack(1, 1, 1);
        let k3_word = olang_rt_runstack(f_inner, from_c_val(cl_perf).raw().cast_signed(), 1);
        let k3_ptr = ptr::without_provenance_mut::<c_void>(usize::try_from(k3_word).unwrap_or(0));
        ensure(
            matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_discontinue(k3_ptr, RuntimeValue::UNIT.raw().cast_signed());
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ) && matches!(
                catch_caml_exception(|| {
                    let _ = olang_rt_discontinue(k3_ptr, RuntimeValue::UNIT.raw().cast_signed());
                    RuntimeValue::UNIT
                }),
                ArchCatchOutcome::Raised(_)
            ),
            "discontinue + double discontinue",
        )?;

        let f_reperf_outer = olang_rt_alloc_stack(1, 1, 1);
        let f_reperf_inner = olang_rt_alloc_stack(1, 1, 1);
        let mut r_outer = i64::try_from(f_reperf_outer.expose_provenance()).unwrap_or(1);
        let mut r_inner = i64::try_from(f_reperf_inner.expose_provenance()).unwrap_or(1);
        let mut r_k = 1_i64;
        caml_register_global_root(&raw mut r_outer);
        caml_register_global_root(&raw mut r_inner);
        caml_register_global_root(&raw mut r_k);
        let k_inner_word =
            olang_rt_runstack(f_reperf_inner, from_c_val(cl_perf).raw().cast_signed(), 1);
        r_k = k_inner_word;
        REPERF_K.store(
            usize::try_from(k_inner_word).unwrap_or(0),
            std::sync::atomic::Ordering::SeqCst,
        );
        let cl_reperf = build_test_closure(cl1_addr(reperf_body), 1, &[]);
        let k_fwd = olang_rt_runstack(f_reperf_outer, from_c_val(cl_reperf).raw().cast_signed(), 1);
        caml_remove_global_root(&raw mut r_k);
        caml_remove_global_root(&raw mut r_inner);
        caml_remove_global_root(&raw mut r_outer);
        ensure(k_fwd > 0, "intercepted olang_rt_reperform")
    }
}

/// Exercises 4..6-arg closures, `c_call_gc` arities 1..7, vtable binary search, and GC fallback paths.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any closure arity, method lookup, or C call fails.
pub(super) fn ffi_multi_arity_closures_vtable_and_c_call_gc() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Exercising closure arities, method vtables, and `c_call_gc` on attached thread domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let v1 = to_c_val(RuntimeValue::from_i64_wrapping(1));
        let s1 = caml_copy_string(c"abc".as_ptr());

        let fp4: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64 = sample_cl4;
        let fp5: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64 = sample_cl5;
        let fp6: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64 =
            sample_cl6;
        let cl4 = build_test_closure(fn_ptr_addr(fp4), 3, &[RuntimeValue::UNIT]);
        let cl5 = build_test_closure(
            fn_ptr_addr(fp5),
            3,
            &[RuntimeValue::UNIT, RuntimeValue::UNIT],
        );
        let cl6 = build_test_closure(
            fn_ptr_addr(fp6),
            3,
            &[RuntimeValue::UNIT, RuntimeValue::UNIT, RuntimeValue::UNIT],
        );
        let _ = caml_callback3(cl4, v1, v1, v1);
        let _ = caml_callback3(cl5, v1, v1, v1);
        let mut a3 = [v1, v1, v1];
        let _ = caml_callbackN(cl6, 3, a3.as_mut_ptr());

        let direct_obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        direct_obj.as_block_ptr()?.write(from_c_val(cl_inc).raw());
        ensure(
            olang_rt_lookup_method(direct_obj.raw().cast_signed(), 99, 99)
                == from_c_val(cl_inc).raw().cast_signed(),
            "direct Closure_tag vtable",
        )?;

        let args8 = [7_i64; 8];
        let e1: extern "C" fn(i64) -> i64 = c_ext1;
        let e3: extern "C" fn(i64, i64, i64) -> i64 = c_ext3;
        let e4: extern "C" fn(i64, i64, i64, i64) -> i64 = c_ext4;
        let e5: extern "C" fn(i64, i64, i64, i64, i64) -> i64 = c_ext5;
        let e6: extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64 = c_ext6;
        let e7: extern "C" fn(i64, i64, i64, i64, i64, i64, i64) -> i64 = c_ext7;
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e1), 1, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e3), 3, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e4), 4, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e5), 5, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e6), 6, args8.as_ptr());
        let _ = olang_rt_c_call_gc(ds, fn_ptr_void(e7), 7, args8.as_ptr());
        olang_rt_pop_exn_trap(ds, 999_999);

        let cons_ok = caml_alloc_shr(2, 0);
        from_c_val(cons_ok)
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(0).raw());
        from_c_val(cons_ok)
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::UNIT.raw());
        let _ = caml_output_value_to_bytes(s1, cons_ok);

        let _ = caml_alloc(300, 0);
        (*ds).signal_interrupt();
        let _ = caml_alloc_small(2, 0);
        (*ds).clear_interrupt();

        let zero_dims = [0_i64];
        let ext_null_ba = caml_ba_alloc(0x0200, 1, ptr::null_mut(), zero_dims.as_ptr());
        let proxy_null = Box::into_raw(Box::new(CamlBaProxy {
            refcount: std::sync::atomic::AtomicUsize::new(1),
            data: ptr::null_mut(),
            size: 0,
            origin: olang_rt::ffi::bigarray::BaBufferOrigin::Borrowed,
        }));
        (*from_c_val(ext_null_ba)
            .as_block_ptr()?
            .add(1)
            .cast::<CamlBaArray>())
        .proxy = proxy_null;
        olang_rt_call_gc(ds, 8);
    }
    Ok(())
}

/// Executes all `ffi_callbacks_and_bigarray` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any sub-test fails.
pub(super) fn run_ffi_callbacks_and_bigarray_suite() -> OlangResult<()> {
    ffi_alloc_memory_threads_and_exceptions()?;
    ffi_callbacks_and_bigarray()?;
    ffi_runtime_ops_compare_marshal_and_events()?;
    ffi_compare_marshal_and_runtime_events()?;
    ffi_fiber_resume_discontinue_and_reperform()?;
    ffi_multi_arity_closures_vtable_and_c_call_gc()
}
