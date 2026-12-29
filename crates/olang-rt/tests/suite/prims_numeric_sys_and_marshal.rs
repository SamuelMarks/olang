// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! IEEE numeric intrinsics, 64-bit channel/filesystem primitives, `Bigarray` provenance, `Marshal`, and `compare`.

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::compare::{CustomOperations, FloatNanPolicy, StructuralOrdering, compare_values};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::bigarray::{
    BaBufferOrigin, CAML_BA_MANAGED, caml_ba_alloc_dims_slice, release_ba_buffer_by_origin,
};
use olang_rt::ffi::numeric_prims::{
    eval_erf, eval_erfc, eval_frexp, eval_nextafter, f16_bits_to_f64, f32_bits_to_f64,
    f64_to_f16_bits, f64_to_f32_bits, f64_trunc_to_i32, f64_trunc_to_i64, i64_to_f64,
};
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::{
    caml_input_value, caml_marshal_string_data_size, caml_output_value, caml_output_value_to_bytes,
};
use olang_rt::ffi::{
    caml_alloc_custom, caml_alloc_shr, caml_copy_double, caml_copy_int32, caml_copy_int64,
    caml_copy_nativeint, caml_copy_string, caml_domain_state_ptr, caml_register_custom_operations,
    catch_caml_exception, from_c_val, write_block_words_unchecked,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::marshal::{
    MARSHAL_MAGIC_SMALL, MarshalClosureMode, MarshalCompatMode, MarshalOptions, MarshalSharingMode,
    caml_deserialize_block_1, caml_deserialize_block_2, caml_deserialize_block_4,
    caml_deserialize_block_8, caml_deserialize_block_float_8, caml_deserialize_error,
    caml_deserialize_float_4, caml_deserialize_float_8, caml_deserialize_sint_1,
    caml_deserialize_sint_2, caml_deserialize_sint_4, caml_deserialize_sint_8,
    caml_deserialize_uint_1, caml_deserialize_uint_2, caml_deserialize_uint_4,
    caml_deserialize_uint_8, caml_fresh_oo_id, caml_serialize_block_1, caml_serialize_block_2,
    caml_serialize_block_4, caml_serialize_block_8, caml_serialize_block_float_8,
    caml_serialize_float_4, caml_serialize_float_8, caml_serialize_int_1, caml_serialize_int_2,
    caml_serialize_int_4, caml_serialize_int_8, caml_set_oo_id, clear_code_ranges,
    is_registered_code_pointer, marshal_to_vec, register_code_pointer, register_code_range,
    register_custom_operations_table, unmarshal_from_slice, unregister_code_pointer,
    unregister_custom_operations_by_id,
};
use olang_rt::ports::HostMemoryPort;
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::ffi::{CString, c_void};
use std::ptr;

///
/// # Arguments
/// * `cond` - Expected boolean condition.
/// * `msg` - Diagnostic message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "prims_marshal_stackmap_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `n` into a tagged OCaml `int` `i64`.
///
/// # Arguments
/// * `n` - Signed scalar.
///
/// # Returns
/// Tagged immediate word.
pub(super) const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Allocates a `String_tag` block containing `s`.
///
/// # Arguments
/// * `s` - UTF-8 string.
///
/// # Returns
/// Raw `i64` `String_tag` block word.
pub(super) fn mk_str(s: &str) -> i64 {
    let cs = CString::new(s).unwrap_or_default();
    // SAFETY: Valid NUL-terminated C string.
    unsafe { caml_copy_string(cs.as_ptr()) }
}

/// Dispatches `prim` with `params` through `olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` argument slice.
///
/// # Returns
/// Raw `i64` result word.
pub(super) fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name = mk_str(prim);
    let n = i64::try_from(params.len()).unwrap_or(0);
    let p = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name` is a live `String_tag` block and `params` has `n` elements.
    unsafe { olang_rt_stdlib_prim(name, n, p) }
}

/// Verifies that `f` raises an OCaml exception across `catch_caml_exception`.
///
/// # Arguments
/// * `label` - Diagnostic label.
/// * `f` - Closure expected to raise.
///
/// # Errors
/// Returns [`OlangError`] if `f` does not raise.
pub(super) fn expect_raise<F: FnOnce()>(label: &str, f: F) -> OlangResult<()> {
    let mut opt = Some(f);
    let out = catch_caml_exception(|| {
        if let Some(cb) = opt.take() {
            cb();
        }
        RuntimeValue::UNIT
    });
    check(matches!(out, ArchCatchOutcome::Raised(_)), label)
}

/// Converts a binary OCaml C closure function pointer to `u64` without `as` casts.
///
/// # Arguments
/// * `func` - Binary closure function pointer.
///
/// # Returns
/// 64-bit code address.
pub(super) fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
    // SAFETY: Thin `extern "C" fn` pointer matches `usize`.
    let raw = unsafe { ptr::from_ref(&func).cast::<usize>().read() };
    u64::try_from(raw).unwrap_or(0)
}

/// Sample compiled closure entry used in `Infix_tag` and `Marshal.Closures` tests.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `cap` - Captured environment word.
/// * `arg` - Explicit argument word.
///
/// # Returns
/// `arg`.
pub(super) const extern "C" fn sample_infix_code(
    _ds: *mut CamlDomainState,
    cap: i64,
    arg: i64,
) -> i64 {
    let _ = cap;
    arg
}

/// Inline payload of our rich `<caml/intext.h>` custom test block (`"_olang_vec"`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RichCustomPayload {
    /// Signed 8-bit field.
    pub(super) b1: i8,
    /// Unsigned 8-bit field.
    pub(super) u1: u8,
    /// Signed 16-bit field.
    pub(super) s2: i16,
    /// Unsigned 16-bit field.
    pub(super) u2: u16,
    /// Signed 32-bit field.
    pub(super) s4: i32,
    /// Unsigned 32-bit field.
    pub(super) u4: u32,
    /// Signed 64-bit field.
    pub(super) s8: i64,
    /// Unsigned 64-bit field.
    pub(super) u8_val: u64,
    /// 32-bit float field.
    pub(super) f4: f32,
    /// 64-bit double field.
    pub(super) f8: f64,
    /// Block-1 byte array.
    pub(super) arr1: [u8; 2],
    /// Block-2 u16 array.
    pub(super) arr2: [u16; 2],
    /// Block-4 u32 array.
    pub(super) arr4: [u32; 2],
    /// Block-8 u64 array.
    pub(super) arr8: [u64; 2],
    /// Block-float-8 f64 array.
    pub(super) arr_f8: [f64; 2],
}

/// Custom `serialize` callback exercising ALL 11 `caml_serialize_*` `<caml/intext.h>` entrypoints.
///
/// # Arguments
/// * `v` - Raw `Custom_tag` OCaml `value`.
/// * `bsize_32` - Out-parameter receiving 32-bit in-memory payload size.
/// * `bsize_64` - Out-parameter receiving 64-bit in-memory payload size.
///
/// # Safety
/// Caller passes a live `Custom_tag` block holding [`RichCustomPayload`] at `Field(v, 1)`.
pub(super) unsafe extern "C" fn rich_custom_serialize(
    v: i64,
    bsize_32: *mut u64,
    bsize_64: *mut u64,
) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v).unwrap_or(0));
    // SAFETY: `Field(v, 1)` holds `RichCustomPayload`.
    let p = unsafe { &*base.add(1).cast::<RichCustomPayload>() };
    caml_serialize_int_1(i32::from(p.b1));
    caml_serialize_int_1(i32::from(p.u1));
    caml_serialize_int_2(i32::from(p.s2));
    caml_serialize_int_2(i32::from(p.u2));
    caml_serialize_int_4(p.s4);
    caml_serialize_int_4(p.u4.cast_signed());
    caml_serialize_int_8(p.s8);
    caml_serialize_int_8(p.u8_val.cast_signed());
    caml_serialize_float_4(p.f4);
    caml_serialize_float_8(p.f8);
    // SAFETY: Passing valid array pointers and element counts (plus 0/null no-op checks).
    unsafe {
        caml_serialize_block_1(ptr::null(), 0);
        caml_serialize_block_1(p.arr1.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_2(p.arr2.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_4(p.arr4.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_8(p.arr8.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_float_8(p.arr_f8.as_ptr().cast::<c_void>(), 2);
    }
    let sz = u64::try_from(size_of::<RichCustomPayload>()).unwrap_or(0);
    // SAFETY: Writing output byte sizes.
    unsafe {
        *bsize_32 = sz;
        *bsize_64 = sz;
    }
}

/// Custom `deserialize` callback exercising ALL 15 `caml_deserialize_*` `<caml/intext.h>` readers.
///
/// # Arguments
/// * `dst` - Destination `Data_custom_val` pointer.
///
/// # Returns
/// Byte size of [`RichCustomPayload`].
///
/// # Safety
/// Caller pre-allocated `size_of::<RichCustomPayload>()` writable bytes at `dst`.
pub(super) unsafe extern "C" fn rich_custom_deserialize(dst: *mut c_void) -> u64 {
    let b1 = i8::try_from(caml_deserialize_sint_1()).unwrap_or(0);
    let u1 = u8::try_from(caml_deserialize_uint_1()).unwrap_or(0);
    let s2 = i16::try_from(caml_deserialize_sint_2()).unwrap_or(0);
    let u2 = u16::try_from(caml_deserialize_uint_2()).unwrap_or(0);
    let s4 = caml_deserialize_sint_4();
    let u4 = caml_deserialize_uint_4();
    let s8 = caml_deserialize_sint_8();
    let u8_val = caml_deserialize_uint_8();
    let f4 = caml_deserialize_float_4();
    let f8 = caml_deserialize_float_8();
    let mut arr1 = [0_u8; 2];
    let mut arr2 = [0_u16; 2];
    let mut arr4 = [0_u32; 2];
    let mut arr8 = [0_u64; 2];
    let mut arr_f8 = [0.0_f64; 2];
    // SAFETY: Reading fixed element arrays into local stack buffers (plus null/0 no-op check).
    unsafe {
        caml_deserialize_block_1(ptr::null_mut(), 0);
        caml_deserialize_block_1(arr1.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_2(arr2.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_4(arr4.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_8(arr8.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_float_8(arr_f8.as_mut_ptr().cast::<c_void>(), 2);
        dst.cast::<RichCustomPayload>().write(RichCustomPayload {
            b1,
            u1,
            s2,
            u2,
            s4,
            u4,
            s8,
            u8_val,
            f4,
            f8,
            arr1,
            arr2,
            arr4,
            arr8,
            arr_f8,
        });
    }
    u64::try_from(size_of::<RichCustomPayload>()).unwrap_or(0)
}

/// Custom `deserialize` callback intentionally invoking `caml_deserialize_error`.
///
/// # Arguments
/// * `_dst` - Unused destination buffer.
///
/// # Returns
/// `0`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn failing_custom_deserialize(_dst: *mut c_void) -> u64 {
    // SAFETY: Calling `caml_deserialize_error` with both non-null and null messages inside active hook.
    unsafe {
        caml_deserialize_error(c"intentional custom error".as_ptr());
        caml_deserialize_error(ptr::null());
    }
    0
}

/// Static `CustomOperations` vtable for `RichCustomPayload`.
pub(super) static RICH_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_vec".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(rich_custom_serialize),
    deserialize: Some(rich_custom_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` vtable with `serialize` but `deserialize = None`.
pub(super) static SER_ONLY_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_ser_only".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(rich_custom_serialize),
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` vtable whose `deserialize` invokes `caml_deserialize_error`.
pub(super) static ERR_DESER_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_err_deser".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(rich_custom_serialize),
    deserialize: Some(failing_custom_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Covers all IEEE-754 `numeric_prims` helpers, `%int32_*` / `%nativeint_*` intrinsics, and
/// `caml_{erf,erfc,frexp,nextafter,int64,int32,nativeint}_*` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn numeric_prims_ieee_conversions_and_boxed_intrinsics_covered() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    check(
        i64_to_f64(0).to_bits() == 0.0_f64.to_bits()
            && (i64_to_f64(-42) - (-42.0)).abs() < f64::EPSILON
            && i64_to_f64(i64::MIN) < 0.0
            && i64_to_f64((1_i64 << 55) | 7) > 0.0
            && i64_to_f64(-((1_i64 << 55) | 6)) < 0.0
            && f64_trunc_to_i64(f64::NAN) == 0
            && f64_trunc_to_i64(0.0) == 0
            && f64_trunc_to_i64(0.5) == 0
            && f64_trunc_to_i64(-42.9) == -42
            && f64_trunc_to_i64(1.0e17) > 0
            && f64_trunc_to_i64(-1.0e17) < 0
            && f64_trunc_to_i64(1.0e30) == i64::MAX
            && f64_trunc_to_i64(-1.0e30) == i64::MIN
            && f64_trunc_to_i32(1.0e20) == i32::MAX
            && f64_trunc_to_i32(-1.0e20) == i32::MIN
            && f64_trunc_to_i32(-123.75) == -123,
        "i64_to_f64 and f64_trunc_to_i64/i32 all branches",
    )?;

    // `f32` and `f16` bit conversions across zero, subnormal, normal, overflow, inf, and NaN:
    for val in [
        0.0_f64,
        -0.0,
        1.5,
        -2.25,
        1.0e-42,
        1.0e-8,
        65_504.0,
        1.0e50,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let b32 = f64_to_f32_bits(val);
        let _ = f32_bits_to_f64(b32);
        let b16 = f64_to_f16_bits(val);
        let _ = f16_bits_to_f64(b16);
    }
    // Explicit subnormal f32 (`exp == 0, frac != 0`) and subnormal f16 (`exp == 0, frac != 0`):
    check(
        f32_bits_to_f64(0x0000_0005) > 0.0
            && f32_bits_to_f64(0x7FC0_0001).is_nan()
            && f16_bits_to_f64(0x0005) > 0.0
            && f16_bits_to_f64(0x7E01).is_nan()
            && f64_to_f16_bits(6.103_515_625e-5 * 0.5) != 0,
        "subnormal & NaN f32/f16 decode",
    )?;

    // `erf`, `erfc`, `frexp`, `nextafter`:
    let (m_sub, e_sub) = eval_frexp(f64::MIN_POSITIVE * 0.25);
    check(
        eval_erf(0.0).abs() < 1e-12
            && eval_erf(-1.5) < 0.0
            && (eval_erfc(0.0) - 1.0).abs() < 1e-12
            && eval_erfc(-1.5) > 1.0
            && eval_erfc(f64::NAN).is_nan()
            && eval_frexp(0.0) == (0.0, 0)
            && eval_frexp(f64::INFINITY).1 == 0
            && m_sub >= 0.5
            && e_sub < -1020
            && eval_nextafter(f64::NAN, 1.0).is_nan()
            && eval_nextafter(1.0, f64::NAN).is_nan()
            && eval_nextafter(1.0, 1.0).to_bits() == 1.0_f64.to_bits()
            && eval_nextafter(-0.0, 0.0).to_bits() == 0.0_f64.to_bits()
            && eval_nextafter(0.0, 1.0) > 0.0
            && eval_nextafter(0.0, -1.0) < 0.0
            && eval_nextafter(1.0, 2.0) > 1.0
            && eval_nextafter(1.0, 0.0) < 1.0
            && eval_nextafter(-1.0, -2.0) < -1.0
            && eval_nextafter(-1.0, 0.0) > -1.0,
        "erf, erfc, frexp, and nextafter all branches",
    )?;

    exercise_boxed_int_and_float_prim_dispatch()
}

/// Dispatches all `%int32_*`, `%nativeint_*`, and `caml_{erf,erfc,frexp,nextafter,int64,int32,nativeint}_*` primitives.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_boxed_int_and_float_prim_dispatch() -> OlangResult<()> {
    // SAFETY: Allocating boxed `float`, `int32`, `int64`, and `nativeint` operands.
    let (f_val, i32_a, i32_b, i32_zero, i64_a, nat_a, nat_b, nat_zero) = unsafe {
        (
            caml_copy_double(2.5),
            caml_copy_int32(25),
            caml_copy_int32(4),
            caml_copy_int32(0),
            caml_copy_int64(-1024),
            caml_copy_nativeint(35),
            caml_copy_nativeint(6),
            caml_copy_nativeint(0),
        )
    };

    let _ = call_prim("%int32_neg", &[i32_a]);
    for op in [
        "%int32_add",
        "%int32_sub",
        "%int32_mul",
        "%int32_div",
        "%int32_mod",
        "%int32_and",
        "%int32_or",
        "%int32_xor",
    ] {
        let _ = call_prim(op, &[i32_a, i32_b]);
    }
    for sh in ["%int32_lsl", "%int32_lsr", "%int32_asr"] {
        let _ = call_prim(sh, &[i32_a, tag_int(3)]);
    }
    for op in [
        "%nativeint_add",
        "%nativeint_sub",
        "%nativeint_mul",
        "%nativeint_div",
        "%nativeint_mod",
        "%nativeint_and",
        "%nativeint_or",
        "%nativeint_xor",
    ] {
        let _ = call_prim(op, &[nat_a, nat_b]);
    }
    for sh in ["%nativeint_lsl", "%nativeint_lsr", "%nativeint_asr"] {
        let _ = call_prim(sh, &[nat_a, tag_int(2)]);
    }
    expect_raise("int32 div 0", || {
        let _ = call_prim("%int32_div", &[i32_a, i32_zero]);
    })?;
    expect_raise("nativeint mod 0", || {
        let _ = call_prim("%nativeint_mod", &[nat_a, nat_zero]);
    })?;

    for fop in ["caml_erf_float", "caml_erfc_float", "caml_frexp_float"] {
        let _ = call_prim(fop, &[f_val]);
    }
    let _ = call_prim("caml_nextafter_float", &[f_val, f_val]);
    for (p, arg) in [
        ("caml_int64_of_int32", i32_a),
        ("caml_int64_to_int32", i64_a),
        ("caml_int64_of_nativeint", nat_a),
        ("caml_int64_to_nativeint", i64_a),
        ("caml_int64_of_float", f_val),
        ("caml_int64_to_float", i64_a),
        ("caml_int32_of_float", f_val),
        ("caml_int32_to_float", i32_a),
        ("caml_int32_bits_of_float", f_val),
        ("caml_int32_float_of_bits", i32_a),
        ("caml_nativeint_of_float", f_val),
        ("caml_nativeint_to_float", nat_a),
        ("caml_nativeint_of_int32", i32_a),
        ("caml_nativeint_to_int32", nat_a),
    ] {
        check(call_prim(p, &[arg]) != 0, p)?;
    }
    Ok(())
}

/// Builds an OCaml cons-list of tagged integer ordinals.
///
/// # Arguments
/// * `ords` - Ordinals in reverse cons order.
///
/// # Returns
/// Raw `i64` list head word.
pub(super) fn build_flag_list(ords: &[i64]) -> i64 {
    let mut head = RuntimeValue::from_i64_wrapping(0);
    for &ord in ords {
        // SAFETY: 2-word cons cell.
        let cell = from_c_val(unsafe { caml_alloc_shr(2, 0) });
        // SAFETY: Initializing cons cell.
        unsafe {
            write_block_words_unchecked(
                cell,
                &[RuntimeValue::from_i64_wrapping(ord).raw(), head.raw()],
            );
        }
        head = cell;
    }
    head.raw().cast_signed()
}

/// Covers `Sys` filesystem/process/warning primitives, 64-bit channel `seek`/`pos`/`size`,
/// `isatty`/`buffered`/`binary_mode`, `caml_output_value`/`caml_input_value`, and `Bigarray` provenance.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn sys_filesystem_channels_64_marshal_io_and_bigarray_provenance() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    let base_dir = std::env::temp_dir().join(format!("olang_sys_cov_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    let dir_s = mk_str(&base_dir.to_string_lossy());
    let _ = call_prim("caml_sys_mkdir", &[dir_s, tag_int(0o755)]);
    expect_raise("mkdir duplicate", || {
        let _ = call_prim("caml_sys_mkdir", &[dir_s, tag_int(0o755)]);
    })?;

    let orig_cwd = std::env::current_dir().map_err(|e| OlangError::RuntimeFault {
        subsystem: "test",
        reason: e.to_string(),
    })?;
    let _ = call_prim("caml_sys_chdir", &[dir_s]);
    let _ = call_prim("caml_sys_chdir", &[mk_str(&orig_cwd.to_string_lossy())]);
    expect_raise("chdir bad", || {
        let _ = call_prim("caml_sys_chdir", &[mk_str("/nonexistent_olang_chdir_999")]);
    })?;

    let f1 = base_dir.join("a.bin");
    let f2 = base_dir.join("b.bin");
    let f1_s = mk_str(&f1.to_string_lossy());
    let f2_s = mk_str(&f2.to_string_lossy());
    exercise_channel_64_and_marshal_io(f1_s)?;

    let entries =
        RuntimeValue::from_raw(call_prim("caml_sys_read_directory", &[dir_s]).cast_unsigned());
    // SAFETY: `entries` is a `String_tag array`.
    check(
        unsafe { entries.read_header()?.wosize_words } >= 1,
        "read_directory",
    )?;
    expect_raise("read_directory bad", || {
        let _ = call_prim(
            "caml_sys_read_directory",
            &[mk_str("/nonexistent_olang_readdir_999")],
        );
    })?;

    let _ = call_prim("caml_sys_rename", &[f1_s, f2_s]);
    expect_raise("rename missing", || {
        let _ = call_prim("caml_sys_rename", &[f1_s, f2_s]);
    })?;
    let _ = call_prim("caml_sys_remove", &[f2_s]);
    expect_raise("remove missing", || {
        let _ = call_prim("caml_sys_remove", &[f2_s]);
    })?;
    let _ = call_prim("caml_sys_rmdir", &[dir_s]);
    expect_raise("rmdir missing", || {
        let _ = call_prim("caml_sys_rmdir", &[dir_s]);
    })?;

    check(
        call_prim("caml_sys_system_command", &[mk_str("exit 0")]) == tag_int(0),
        "caml_sys_system_command",
    )?;
    let _ = call_prim("caml_sys_enable_runtime_warnings", &[tag_int(1)]);
    check(
        call_prim("caml_sys_runtime_warnings_enabled", &[]) == tag_int(1),
        "runtime warnings enabled",
    )?;
    let _ = call_prim("caml_ml_enable_runtime_warnings", &[tag_int(0)]);
    let _ = call_prim("caml_sys_time", &[]);

    #[cfg(unix)]
    {
        let mut fds = [0_i32; 2];
        // SAFETY: Creating and closing a POSIX pipe via `caml_sys_close`.
        unsafe {
            if libc::pipe(fds.as_mut_ptr()) == 0 {
                let [r_end, w_end] = fds;
                let _ = call_prim("caml_sys_close", &[tag_int(i64::from(r_end))]);
                let _ = call_prim("caml_sys_close", &[tag_int(i64::from(w_end))]);
            }
        }
    }
    exercise_bigarray_external_c_malloc_provenance()
}

/// Exercises 64-bit channel `seek`/`pos`/`size`, `buffered`, `isatty`, and `caml_output_value`/`caml_input_value`.
///
/// # Arguments
/// * `path_s` - Raw `String_tag` path word.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_channel_64_and_marshal_io(path_s: i64) -> OlangResult<()> {
    let wfd = call_prim(
        "caml_sys_open",
        &[path_s, build_flag_list(&[4, 3, 1]), tag_int(0)],
    );
    let expected_default_bin = tag_int(i64::from(!cfg!(windows)));
    check(
        call_prim("caml_ml_is_binary_mode", &[wfd]) == expected_default_bin
            && call_prim("caml_ml_is_buffered", &[wfd]) == tag_int(1),
        "channel default attrs",
    )?;
    let _ = call_prim("caml_ml_set_binary_mode", &[wfd, tag_int(1)]);
    let _ = call_prim("caml_ml_set_buffered", &[wfd, tag_int(0)]);
    let _ = call_prim("caml_ml_output_char", &[wfd, tag_int(65)]);
    // SAFETY: Boxing 64-bit seek offset `0` and invoking `caml_output_value`.
    let zero_64 = unsafe { caml_copy_int64(0) };
    // SAFETY: Boxing negative 64-bit seek offset `-1`.
    let neg_64 = unsafe { caml_copy_int64(-1) };
    let _ = call_prim("caml_ml_seek_out_64", &[wfd, zero_64]);
    expect_raise("negative seek_out_64", || {
        let _ = call_prim("caml_ml_seek_out_64", &[wfd, neg_64]);
    })?;
    // SAFETY: Writing marshaled payload via direct C export `caml_output_value` on unbuffered channel.
    unsafe {
        let _ = caml_output_value(wfd, mk_str("chan_marshal"), tag_int(0));
    }
    let _ = call_prim("caml_ml_pos_out_64", &[wfd]);
    let _ = call_prim("caml_ml_channel_size_64", &[wfd]);
    let _ = call_prim("caml_ml_isatty", &[wfd]);
    for std_fd in [0_i64, 1, 2, 95, 9999] {
        let _ = call_prim("caml_ml_isatty", &[tag_int(std_fd)]);
    }
    let _ = call_prim("caml_sys_close", &[wfd]);
    expect_raise("output_value on closed channel", || {
        let _ = call_prim("caml_output_value", &[wfd, tag_int(1), tag_int(0)]);
    })?;

    let rfd = call_prim(
        "caml_sys_open",
        &[path_s, build_flag_list(&[0]), tag_int(0)],
    );
    let _ = call_prim("caml_ml_pos_in_64", &[rfd]);
    let _ = call_prim("caml_ml_seek_in_64", &[rfd, zero_64]);
    // SAFETY: Reading back marshaled string via `caml_input_value` and testing EOF on second read.
    unsafe {
        let got = RuntimeValue::from_raw(caml_input_value(rfd).cast_unsigned());
        check(
            got.string_bytes()? == b"chan_marshal",
            "caml_input_value roundtrip",
        )?;
    }
    expect_raise("input_value EOF", || {
        let _ = call_prim("caml_input_value", &[rfd]);
    })?;
    let _ = call_prim("caml_ml_close_channel", &[rfd]);

    // `caml_marshal_string_data_size` C export:
    // SAFETY: Marshaling `42` to bytes and querying `caml_marshal_string_data_size`.
    unsafe {
        let buf = caml_output_value_to_bytes(tag_int(42), tag_int(0));
        let dsz = caml_marshal_string_data_size(buf, tag_int(0));
        check(dsz != tag_int(0), "caml_marshal_string_data_size")?;
    }
    Ok(())
}

/// Verifies `BaBufferOrigin::{ExternalCMalloc, Borrowed, RustAligned}` finalization (unproxied & proxied)
/// without cross-allocator UB.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_bigarray_external_c_malloc_provenance() -> OlangResult<()> {
    // SAFETY: Testing `release_ba_buffer_by_origin` on null + `caml_stat_alloc` + `Borrowed`.
    unsafe {
        release_ba_buffer_by_origin(ptr::null_mut(), BaBufferOrigin::Borrowed);
        let raw_c1 = olang_rt::ffi::caml_stat_alloc(32);
        check(!raw_c1.is_null(), "caml_stat_alloc 1")?;
        release_ba_buffer_by_origin(raw_c1, BaBufferOrigin::ExternalCMalloc);
        let mut stack_byte = 0_u8;
        release_ba_buffer_by_origin(
            (&raw mut stack_byte).cast::<c_void>(),
            BaBufferOrigin::Borrowed,
        );

        // Unproxied `CAML_BA_MANAGED` wrapping C `malloc`/`caml_stat_alloc` buffer swept by `Gc.full_major`:
        let raw_c2 = olang_rt::ffi::caml_stat_alloc(64);
        let _ba_c_unproxied = caml_ba_alloc_dims_slice(0x03 | CAML_BA_MANAGED, raw_c2, &[64])?;

        // Proxied `CAML_BA_MANAGED` wrapping C `malloc`/`caml_stat_alloc` buffer shared across two `sub` views:
        let raw_c3 = olang_rt::ffi::caml_stat_alloc(64);
        let ba_c_parent = caml_ba_alloc_dims_slice(0x03 | CAML_BA_MANAGED, raw_c3, &[64])?;
        let _sub1 = call_prim(
            "caml_ba_sub",
            &[ba_c_parent.raw().cast_signed(), tag_int(0), tag_int(16)],
        );
        let _sub2 = call_prim(
            "caml_ba_sub",
            &[ba_c_parent.raw().cast_signed(), tag_int(16), tag_int(16)],
        );
    }
    let _ = call_prim("caml_gc_full_major", &[]);
    Ok(())
}

/// Covers `Marshal` `CustomOperations::{serialize, deserialize}`, `<caml/intext.h>` helpers,
/// `caml_fresh_oo_id`/`caml_set_oo_id`, `Infix_tag` + multi-entry closures, code-table validation,
/// and zero-alloc `compare` inline/overflow pair structures.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn marshal_custom_infix_codetable_and_compare_inline_overflow() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    exercise_custom_serialize_deserialize_and_oo_id()?;
    exercise_infix_closures_and_code_pointer_table()?;
    exercise_compare_inline_and_overflow_structures()
}

/// Exercises `RICH_CUSTOM_OPS` round-trip, custom deserialization error guards, and `Oo.id` minting.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_custom_serialize_deserialize_and_oo_id() -> OlangResult<()> {
    // SAFETY: Registering `RICH_CUSTOM_OPS`, allocating a `RichCustomPayload` custom block, and roundtripping.
    unsafe {
        caml_register_custom_operations(ptr::null());
        register_custom_operations_table(ptr::null());
        caml_register_custom_operations(&raw const RICH_CUSTOM_OPS);
        let sample = RichCustomPayload {
            b1: -17,
            u1: 240,
            s2: -1234,
            u2: 50_000,
            s4: -123_456,
            u4: 0xDEAD_BEEF,
            s8: -9_876_543_210,
            u8_val: 0xCAFE_BABE_1234_5678,
            f4: 3.25,
            f8: -6.5,
            arr1: [11, 22],
            arr2: [0x1234, 0x5678],
            arr4: [0x1111_2222, 0x3333_4444],
            arr8: [0xAAAA_BBBB_CCCC_DDDD, 0x0102_0304_0506_0708],
            arr_f8: [1.25, -8.75],
        };
        let sz = u64::try_from(size_of::<RichCustomPayload>()).unwrap_or(0);
        let blk = from_c_val(caml_alloc_custom(&raw const RICH_CUSTOM_OPS, sz, 0, 1));
        blk.as_block_ptr()?
            .add(1)
            .cast::<RichCustomPayload>()
            .write(sample);

        let bytes = marshal_to_vec(blk, MarshalOptions::default())?;
        let mut dst_heap = MajorHeap::new(HostMemoryPort);
        let dec = unmarshal_from_slice(&bytes, 0, &mut dst_heap)?;
        let got = *dec.as_block_ptr()?.add(1).cast::<RichCustomPayload>();
        check(
            got == sample,
            "RichCustomPayload full <caml/intext.h> roundtrip",
        )?;

        // Unregistering `_olang_vec` must cause deserialization to reject the unknown custom ID:
        check(
            unregister_custom_operations_by_id(b"_olang_vec")
                && unmarshal_from_slice(&bytes, 0, &mut dst_heap).is_err(),
            "unregistered custom identifier rejected",
        )?;

        // Custom ops lacking `deserialize` hook must fail on decode:
        let ser_only_blk = from_c_val(caml_alloc_custom(&raw const SER_ONLY_CUSTOM_OPS, sz, 0, 1));
        ser_only_blk
            .as_block_ptr()?
            .add(1)
            .cast::<RichCustomPayload>()
            .write(sample);
        let ser_only_bytes = marshal_to_vec(ser_only_blk, MarshalOptions::default())?;
        check(
            unmarshal_from_slice(&ser_only_bytes, 0, &mut dst_heap).is_err(),
            "custom block lacking deserialize rejected",
        )?;

        // Custom ops calling `caml_deserialize_error` inside `deserialize` + outside `deserialize`:
        let err_blk = from_c_val(caml_alloc_custom(&raw const ERR_DESER_CUSTOM_OPS, sz, 0, 1));
        err_blk
            .as_block_ptr()?
            .add(1)
            .cast::<RichCustomPayload>()
            .write(sample);
        let err_bytes = marshal_to_vec(err_blk, MarshalOptions::default())?;
        check(
            unmarshal_from_slice(&err_bytes, 0, &mut dst_heap).is_err(),
            "caml_deserialize_error inside deserialize aborts unmarshal_from_slice",
        )?;
        expect_raise(
            "caml_deserialize_error outside deserialize raises Failure",
            || {
                caml_deserialize_error(c"standalone deser err".as_ptr());
            },
        )?;

        // `caml_fresh_oo_id` and `caml_set_oo_id`:
        let id1 = caml_fresh_oo_id(tag_int(0));
        let id2 = caml_fresh_oo_id(tag_int(0));
        let obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        write_block_words_unchecked(
            obj,
            &[tag_int(0).cast_unsigned(), tag_int(7).cast_unsigned()],
        );
        let _ = caml_set_oo_id(tag_int(0));
        let _ = caml_set_oo_id(obj.raw().cast_signed());
        let refreshed_oid = obj.read_field(1)?.raw();
        check(
            id2 > id1 && refreshed_oid != tag_int(7).cast_unsigned(),
            "caml_fresh_oo_id and caml_set_oo_id mint fresh monotonic IDs",
        )
    }
}

/// Exercises `Infix_tag` + multi-entry `Closure_tag` serialization/deserialization (including cyclic
/// mutually recursive closures) and `Marshal.Closures` code-pointer & code-range validation.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_infix_closures_and_code_pointer_table() -> OlangResult<()> {
    let code = fn_u64_2(sample_infix_code);
    let cl_opts = MarshalOptions {
        sharing: MarshalSharingMode::TrackSharing,
        closures: MarshalClosureMode::AllowClosures,
        compat: MarshalCompatMode::Native64,
    };

    // SAFETY: Building a mutually recursive 2-entry `Closure_tag` + `Infix_tag` block whose environment captures `infix_rv`!
    unsafe {
        let packed_info = (((5_u64 << 32) | 1_u64) << 1) | 1_u64;
        let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        let enclosing = from_c_val(caml_alloc_shr(6, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(
            enclosing,
            &[
                code,
                packed_info,
                infix_hdr,
                code,
                packed_info,
                RuntimeValue::UNIT.raw(),
            ],
        );
        let infix_rv = RuntimeValue::from_block_ptr(enclosing.as_block_ptr()?.add(3))?;
        enclosing.as_block_ptr()?.add(5).write(infix_rv.raw());

        // Pair `(infix_rv, enclosing)` tests `OP_INFIX` as first visit + `OP_BACKREF` on `enclosing`!
        let pair = from_c_val(caml_alloc_shr(2, 0));
        write_block_words_unchecked(pair, &[infix_rv.raw(), enclosing.raw()]);

        let bytes = marshal_to_vec(pair, cl_opts)?;
        let mut dst_heap = MajorHeap::new(HostMemoryPort);
        let dec_pair = unmarshal_from_slice(&bytes, 0, &mut dst_heap)?;
        let dec_infix = dec_pair.read_field(0)?;
        let dec_encl = dec_pair.read_field(1)?;
        check(
            dec_infix.read_header()?.tag == BlockTag::Infix
                && dec_infix.resolve_enclosing_closure()? == dec_encl
                && dec_encl.read_field(5)? == dec_infix,
            "mutually recursive Infix_tag + Closure_tag cyclic roundtrip",
        )?;

        // Unregistering `code` must reject `bytes` until re-registered via `register_code_range`:
        let _ = unregister_code_pointer(code);
        check(
            !is_registered_code_pointer(0)
                && !is_registered_code_pointer(code)
                && unmarshal_from_slice(&bytes, 0, &mut dst_heap).is_err(),
            "unregistered closure code pointer rejected on unmarshal",
        )?;
        register_code_pointer(0);
        register_code_range(0, 10);
        register_code_range(20, 10);
        register_code_range(code.saturating_sub(4), code.saturating_add(16));
        check(
            is_registered_code_pointer(code)
                && unmarshal_from_slice(&bytes, 0, &mut dst_heap).is_ok(),
            "code range registration authorizes closure unmarshaling",
        )?;
        clear_code_ranges();
        register_code_pointer(code);

        // Adversarial `OP_INFIX` frames (offset < 3, immediate target):
        let mut bad_infix = Vec::new();
        bad_infix.extend_from_slice(&MARSHAL_MAGIC_SMALL.to_be_bytes());
        bad_infix.extend_from_slice(&14_u32.to_be_bytes());
        bad_infix.extend_from_slice(&0_u32.to_be_bytes());
        bad_infix.extend_from_slice(&0_u64.to_be_bytes());
        bad_infix.extend_from_slice(&[0x0E, 0, 0, 0, 3, 0x01, 0, 0, 0, 0, 0, 0, 0, 1]);
        check(
            unmarshal_from_slice(&bad_infix, 0, &mut dst_heap).is_err(),
            "OP_INFIX targeting immediate rejected",
        )
    }
}

/// Exercises `compare.rs` `InlineCompareStack` (`> 16` fields) and `InlineVisitedPairs` (`> 16` cyclic/shared nodes).
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_compare_inline_and_overflow_structures() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    // 24-field tuple forces `InlineCompareStack` (> 16 pairs) to spill into `overflow` and drain back!
    let w24 = Wosize::new(24)?;
    let wide_a = heap.alloc_shr(w24, BlockTag::Structured(0), RuntimeValue::UNIT.raw(), None)?;
    let wide_b = heap.alloc_shr(w24, BlockTag::Structured(0), RuntimeValue::UNIT.raw(), None)?;

    // 22-node cyclic list forces `InlineVisitedPairs` (> 16 block pairs) to spill into `BTreeSet`
    // and tests duplicate pair hits in BOTH `inline` (node 0) and `BTreeSet` (node 20)!
    let two = Wosize::new(2)?;
    let mut nodes_a = Vec::with_capacity(22);
    let mut nodes_b = Vec::with_capacity(22);
    for _ in 0..22 {
        nodes_a.push(heap.alloc_shr(
            two,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?);
        nodes_b.push(heap.alloc_shr(
            two,
            BlockTag::Structured(0),
            RuntimeValue::UNIT.raw(),
            None,
        )?);
    }
    // SAFETY: Wiring 22-node cycle where field 0 is successor and field 1 revisits node 0 / node 20.
    unsafe {
        for idx in 0..22_usize {
            let next = (idx.saturating_add(1)) % 22;
            let back = if idx == 21 { 20 } else { 0 };
            let na = *nodes_a.get(idx).unwrap_or(&RuntimeValue::UNIT);
            let nb = *nodes_b.get(idx).unwrap_or(&RuntimeValue::UNIT);
            na.write_field_init(0, *nodes_a.get(next).unwrap_or(&RuntimeValue::UNIT))?;
            na.write_field_init(1, *nodes_a.get(back).unwrap_or(&RuntimeValue::UNIT))?;
            nb.write_field_init(0, *nodes_b.get(next).unwrap_or(&RuntimeValue::UNIT))?;
            nb.write_field_init(1, *nodes_b.get(back).unwrap_or(&RuntimeValue::UNIT))?;
        }
        let head_a = *nodes_a.first().unwrap_or(&RuntimeValue::UNIT);
        let head_b = *nodes_b.first().unwrap_or(&RuntimeValue::UNIT);
        wide_a.write_field_init(20, head_a)?;
        wide_b.write_field_init(20, head_b)?;
        check(
            compare_values(wide_a, wide_b, FloatNanPolicy::Ieee754)? == StructuralOrdering::Equal,
            "compare_values >16 depth and >16 cyclic pairs Equal",
        )
    }
}

/// Executes all `prims_numeric_sys_and_marshal` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_prims_numeric_sys_and_marshal_suite() -> OlangResult<()> {
    numeric_prims_ieee_conversions_and_boxed_intrinsics_covered()?;
    sys_filesystem_channels_64_marshal_io_and_bigarray_provenance()?;
    marshal_custom_infix_codetable_and_compare_inline_overflow()
}
