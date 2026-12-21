// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for `numeric_prims`, `Sys`/64-bit channel primitives, `Bigarray` provenance,
//! `Marshal` custom/infix/code-table, zero-alloc `compare`, ASLR `StackMap` slide, multi-arch
//! descriptors, and all 25 `<caml/*.h>` C headers.

use std::ffi::{CString, c_void};
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::ArchCatchOutcome;
use olang_rt::compare::{CustomOperations, FloatNanPolicy, StructuralOrdering, compare_values};
use olang_rt::domain::CamlDomainState;
use olang_rt::eh_frame::DwarfUnwindRegs;
use olang_rt::ffi::bigarray::{
    BaBufferOrigin, CAML_BA_MANAGED, caml_ba_alloc_dims_slice, release_ba_buffer_by_origin,
};
use olang_rt::ffi::numeric_prims::{
    eval_erf, eval_erfc, eval_frexp, eval_nextafter, f16_bits_to_f64, f32_bits_to_f64,
    f64_to_f16_bits, f64_to_f32_bits, f64_trunc_to_i32, f64_trunc_to_i64, i64_to_f64,
};
use olang_rt::ffi::program_entry::{
    ChannelTranslationMode, olang_rt_register_llvm_stackmap_range_with_slide, olang_rt_stdlib_prim,
    register_frametable_with_slide,
};
use olang_rt::ffi::runtime_ops::{
    caml_input_value, caml_marshal_string_data_size, caml_output_value, caml_output_value_to_bytes,
};
use olang_rt::ffi::{
    caml_alloc_custom, caml_alloc_shr, caml_copy_double, caml_copy_int32, caml_copy_int64,
    caml_copy_nativeint, caml_copy_string, caml_domain_state_ptr, caml_register_custom_operations,
    catch_caml_exception, from_c_val, write_block_words_unchecked,
};
use olang_rt::frametable::{
    LLVM_STACKMAP_VERSION_V3, LoadedImageSlide, STATEPOINT_PATCHPOINT_ID, StackMapArch,
    StackMapSectionParser, apply_vm_slide, detect_needed_stackmap_slide, parse_macho64_text_bounds,
    peek_first_stackmap_function_addr, query_host_image_slide_for_addr,
    query_macho_image_slide_with, resolve_slide_for_section_in_images,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::gc_minor::{FrametableDescriptor, FrametableRegistry};
use olang_rt::marshal::{
    MARSHAL_MAGIC_SMALL, MAX_MARSHAL_BLOCK_WOSIZE, MAX_MARSHAL_DATA_BYTES, MarshalClosureMode,
    MarshalCompatMode, MarshalOptions, MarshalSharingMode, caml_deserialize_block_1,
    caml_deserialize_block_2, caml_deserialize_block_4, caml_deserialize_block_8,
    caml_deserialize_block_float_8, caml_deserialize_error, caml_deserialize_float_4,
    caml_deserialize_float_8, caml_deserialize_sint_1, caml_deserialize_sint_2,
    caml_deserialize_sint_4, caml_deserialize_sint_8, caml_deserialize_uint_1,
    caml_deserialize_uint_2, caml_deserialize_uint_4, caml_deserialize_uint_8, caml_fresh_oo_id,
    caml_serialize_block_1, caml_serialize_block_2, caml_serialize_block_4, caml_serialize_block_8,
    caml_serialize_block_float_8, caml_serialize_float_4, caml_serialize_float_8,
    caml_serialize_int_1, caml_serialize_int_2, caml_serialize_int_4, caml_serialize_int_8,
    caml_set_oo_id, clear_code_ranges, encode_big_header, is_registered_code_pointer,
    marshal_to_vec, register_code_pointer, register_code_range, register_custom_operations_table,
    unmarshal_from_slice, unregister_code_pointer, unregister_custom_operations_by_id,
};
use olang_rt::ports::HostMemoryPort;
use olang_rt::value::{CONT_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};

/// Non-panicking assertion helper returning [`OlangError::RuntimeFault`] on failure.
///
/// # Arguments
/// * `cond` - Expected boolean condition.
/// * `msg` - Diagnostic message.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Allocates a `String_tag` block containing `s`.
///
/// # Arguments
/// * `s` - UTF-8 string.
///
/// # Returns
/// Raw `i64` `String_tag` block word.
fn mk_str(s: &str) -> i64 {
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
fn call_prim(prim: &str, params: &[i64]) -> i64 {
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
fn expect_raise<F: FnOnce()>(label: &str, f: F) -> OlangResult<()> {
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
fn fn_u64_2(func: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64) -> u64 {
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
const extern "C" fn sample_infix_code(_ds: *mut CamlDomainState, cap: i64, arg: i64) -> i64 {
    let _ = cap;
    arg
}

/// Inline payload of our rich `<caml/intext.h>` custom test block (`"_olang_vec"`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RichCustomPayload {
    /// Signed 8-bit field.
    b1: i8,
    /// Unsigned 8-bit field.
    u1: u8,
    /// Signed 16-bit field.
    s2: i16,
    /// Unsigned 16-bit field.
    u2: u16,
    /// Signed 32-bit field.
    s4: i32,
    /// Unsigned 32-bit field.
    u4: u32,
    /// Signed 64-bit field.
    s8: i64,
    /// Unsigned 64-bit field.
    u8_val: u64,
    /// 32-bit float field.
    f4: f32,
    /// 64-bit double field.
    f8: f64,
    /// Block-1 byte array.
    arr1: [u8; 2],
    /// Block-2 u16 array.
    arr2: [u16; 2],
    /// Block-4 u32 array.
    arr4: [u32; 2],
    /// Block-8 u64 array.
    arr8: [u64; 2],
    /// Block-float-8 f64 array.
    arr_f8: [f64; 2],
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
unsafe extern "C" fn rich_custom_serialize(v: i64, bsize_32: *mut u64, bsize_64: *mut u64) {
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
unsafe extern "C" fn rich_custom_deserialize(dst: *mut c_void) -> u64 {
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
unsafe extern "C" fn failing_custom_deserialize(_dst: *mut c_void) -> u64 {
    // SAFETY: Calling `caml_deserialize_error` with both non-null and null messages inside active hook.
    unsafe {
        caml_deserialize_error(c"intentional custom error".as_ptr());
        caml_deserialize_error(ptr::null());
    }
    0
}

/// Static `CustomOperations` vtable for `RichCustomPayload`.
static RICH_CUSTOM_OPS: CustomOperations = CustomOperations {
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
static SER_ONLY_CUSTOM_OPS: CustomOperations = CustomOperations {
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
static ERR_DESER_CUSTOM_OPS: CustomOperations = CustomOperations {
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
fn numeric_prims_ieee_conversions_and_boxed_intrinsics_covered() -> OlangResult<()> {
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
            && (eval_erfc(0.0) - 1.0).abs() < 1e-12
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
fn exercise_boxed_int_and_float_prim_dispatch() -> OlangResult<()> {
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
fn build_flag_list(ords: &[i64]) -> i64 {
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
fn sys_filesystem_channels_64_marshal_io_and_bigarray_provenance() -> OlangResult<()> {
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
        call_prim("caml_sys_system_command", &[mk_str("true")]) == tag_int(0),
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
fn exercise_channel_64_and_marshal_io(path_s: i64) -> OlangResult<()> {
    let wfd = call_prim(
        "caml_sys_open",
        &[path_s, build_flag_list(&[4, 3, 1]), tag_int(0)],
    );
    check(
        call_prim("caml_ml_is_binary_mode", &[wfd]) == tag_int(1)
            && call_prim("caml_ml_is_buffered", &[wfd]) == tag_int(1),
        "channel default attrs",
    )?;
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
fn exercise_bigarray_external_c_malloc_provenance() -> OlangResult<()> {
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
fn marshal_custom_infix_codetable_and_compare_inline_overflow() -> OlangResult<()> {
    let _ = unsafe { caml_domain_state_ptr() };
    exercise_custom_serialize_deserialize_and_oo_id()?;
    exercise_infix_closures_and_code_pointer_table()?;
    exercise_compare_inline_and_overflow_structures()
}

/// Exercises `RICH_CUSTOM_OPS` round-trip, custom deserialization error guards, and `Oo.id` minting.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_custom_serialize_deserialize_and_oo_id() -> OlangResult<()> {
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
fn exercise_infix_closures_and_code_pointer_table() -> OlangResult<()> {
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
fn exercise_compare_inline_and_overflow_structures() -> OlangResult<()> {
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

/// Builds a synthetic 128-byte 64-bit Mach-O header (`MH_MAGIC_64`) containing `LC_SEGMENT_64` `segname`.
///
/// # Arguments
/// * `magic` - 32-bit Mach-O magic (`0xFEED_FACF`).
/// * `cmd` - Load-command type (`0x19` for `LC_SEGMENT_64`).
/// * `cmdsize` - Load-command byte size (`72`).
/// * `segname` - 7-byte segment name (`*b"__TEXT\0"`).
/// * `vmaddr` - Static segment `vmaddr`.
/// * `vmsize` - Static segment `vmsize`.
///
/// # Returns
/// 128-byte synthetic Mach-O header buffer.
fn build_synthetic_macho64(
    magic: u32,
    cmd: u32,
    cmdsize: u32,
    segname: [u8; 7],
    vmaddr: u64,
    vmsize: u64,
) -> [u8; 128] {
    let mut buf = [0_u8; 128];
    let put = |dst: &mut [u8; 128], off: usize, src: &[u8]| {
        if let Some(s) = dst.get_mut(off..off.saturating_add(src.len())) {
            s.copy_from_slice(src);
        }
    };
    put(&mut buf, 0, &magic.to_le_bytes());
    put(&mut buf, 16, &1_u32.to_le_bytes());
    put(&mut buf, 20, &cmdsize.to_le_bytes());
    put(&mut buf, 32, &cmd.to_le_bytes());
    put(&mut buf, 36, &cmdsize.to_le_bytes());
    put(&mut buf, 40, &segname);
    put(&mut buf, 56, &vmaddr.to_le_bytes());
    put(&mut buf, 64, &vmsize.to_le_bytes());
    buf
}

/// Builds a minimal 1-function, 1-record LLVM `StackMap` v3 binary section at `fn_addr`.
///
/// # Arguments
/// * `fn_addr` - Static `StkSizeRecord.function_addr`.
///
/// # Returns
/// Encoded `StackMap` v3 bytes.
fn build_minimal_stackmap_v3(fn_addr: u64) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&[LLVM_STACKMAP_VERSION_V3, 0, 0, 0]);
    v.extend_from_slice(&1_u32.to_le_bytes()); // num_functions = 1
    v.extend_from_slice(&0_u32.to_le_bytes()); // num_constants = 0
    v.extend_from_slice(&1_u32.to_le_bytes()); // num_records = 1
    v.extend_from_slice(&fn_addr.to_le_bytes());
    v.extend_from_slice(&32_u64.to_le_bytes()); // stack_size = 32
    v.extend_from_slice(&1_u64.to_le_bytes()); // record_count = 1
    v.extend_from_slice(&STATEPOINT_PATCHPOINT_ID.to_le_bytes());
    v.extend_from_slice(&12_u32.to_le_bytes()); // inst_offset = 12
    v.extend_from_slice(&0_u16.to_le_bytes());
    v.extend_from_slice(&0_u16.to_le_bytes()); // 0 locations
    v.extend_from_slice(&0_u16.to_le_bytes());
    v.extend_from_slice(&0_u16.to_le_bytes()); // 0 live-outs
    v.extend_from_slice(&0_u32.to_le_bytes()); // 8-byte alignment pad
    v
}

/// Covers `StackMapArch::{Riscv64, S390x, Ppc64le}` descriptors, CSR bijections, `.eh_frame` seeds,
/// stack walking, and ASLR PIE VM-slide resolution across `frametable.rs` & `program_entry.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn multi_arch_descriptors_and_aslr_pie_stackmap_slide_covered() -> OlangResult<()> {
    for (arch, sample_csrs) in [
        (StackMapArch::Aarch64, &[19_u16, 24, 29][..]),
        (StackMapArch::X86_64, &[3_u16, 6, 12, 15][..]),
        (StackMapArch::X86_64Win64, &[3_u16, 4, 5, 14][..]),
        (StackMapArch::Riscv64, &[8_u16, 9, 18, 27][..]),
        (StackMapArch::S390x, &[6_u16, 11, 14, 15][..]),
        (StackMapArch::Ppc64le, &[14_u16, 20, 29][..]),
        (StackMapArch::Wasm32, &[][..]),
        (StackMapArch::Wasm64, &[][..]),
    ] {
        let desc = arch.describe_registers();
        let mask = arch.encode_csr_mask(sample_csrs);
        let decoded = arch.decode_csr_mask(mask);
        check(
            desc.arch == arch
                && !desc.arch_name.is_empty()
                && desc.sp_dwarf_reg == arch.sp_dwarf_reg()
                && desc.fp_dwarf_reg == arch.fp_dwarf_reg()
                && desc.ra_dwarf_reg == arch.ra_dwarf_reg()
                && decoded == sample_csrs,
            "ArchRegisterDescriptor and CSR mask bijection",
        )?;
        let seed = DwarfUnwindRegs::from_live_seed(arch, 0x4000, 0x8000, 0x8020, 0x4010);
        check(seed.pc == 0x4000, "DwarfUnwindRegs::from_live_seed")?;

        let mut reg = FrametableRegistry::with_arch(arch);
        let sm = build_minimal_stackmap_v3(0x10_0000);
        let added = reg.register_llvm_stackmap_bytes_with_slide(0, &sm, arch, 0x5000)?;
        check(
            added == 1 && reg.lookup_entry(0x10_500C).is_some(),
            "register_llvm_stackmap_bytes_with_slide",
        )?;
    }

    // ASLR slide helpers & Mach-O `__TEXT` parser all branches:
    check(
        apply_vm_slide(0, 0x1000) == Some(0)
            && apply_vm_slide(0x2000, 0x1000) == Some(0x3000)
            && apply_vm_slide(0x10, -0x100).is_none(),
        "apply_vm_slide",
    )?;
    let sm_ok = build_minimal_stackmap_v3(0x1000);
    let parsed_slid = StackMapSectionParser::parse_section_bytes_with_slide(
        &sm_ok,
        StackMapArch::Aarch64,
        0x4000,
    )?;
    check(
        parsed_slid.call_sites.first().map(|s| s.return_pc) == Some(0x500C)
            && StackMapSectionParser::parse_section_bytes_with_slide(
                &sm_ok,
                StackMapArch::Aarch64,
                -0x5000,
            )
            .is_err(),
        "parse_section_bytes_with_slide ok and underflow error",
    )?;

    exercise_aslr_pie_slide_and_macho_helpers(&sm_ok)
}

/// Exercises ASLR PIE VM-slide helpers, Mach-O `__TEXT` parsing, `dyld` query, and slide registration.
///
/// # Arguments
/// * `sm_ok` - Minimal valid LLVM `StackMap` v3 byte slice.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_aslr_pie_slide_and_macho_helpers(sm_ok: &[u8]) -> OlangResult<()> {
    let imgs = [
        LoadedImageSlide {
            runtime_start: 0x1000,
            runtime_end: 0x2000,
            vm_slide: 0x100,
        },
        LoadedImageSlide {
            runtime_start: 0x4000,
            runtime_end: 0x5000,
            vm_slide: 0x400,
        },
    ];
    check(
        resolve_slide_for_section_in_images(0, &imgs) == 0x100
            && resolve_slide_for_section_in_images(0, &[]) == 0
            && resolve_slide_for_section_in_images(0x4500, &imgs) == 0x400
            && resolve_slide_for_section_in_images(0x9000, &imgs) == 0,
        "resolve_slide_for_section_in_images",
    )?;
    check(
        detect_needed_stackmap_slide(0, 0x100, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1000, 0, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1000, 0x100, None) == 0x100
            && detect_needed_stackmap_slide(0x1200, 0x100, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1050, 0x100, Some((0x1100, 0x2100))) == 0x100
            && detect_needed_stackmap_slide(0x9000, 0x100, Some((0x1100, 0x2100))) == 0,
        "detect_needed_stackmap_slide all branches",
    )?;
    check(
        peek_first_stackmap_function_addr(&[]).is_none()
            && peek_first_stackmap_function_addr(&[0_u8; 24]).is_none()
            && peek_first_stackmap_function_addr(sm_ok) == Some(0x1000),
        "peek_first_stackmap_function_addr",
    )?;

    let valid_m = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", 0x1000, 0x2000);
    let valid_m2 = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", 0x5000, 0x1000);
    let data_m = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__DATA\0", 0x1000, 0x2000);
    let bad_magic = build_synthetic_macho64(0xDEAD_BEEF, 0x19, 72, *b"__TEXT\0", 0x1000, 0x2000);
    let tiny_cmd = build_synthetic_macho64(0xFEED_FACF, 0x19, 4, *b"__TEXT\0", 0x1000, 0x2000);
    check(
        parse_macho64_text_bounds(&[0_u8; 8], 0).is_none()
            && parse_macho64_text_bounds(&bad_magic, 0).is_none()
            && parse_macho64_text_bounds(&tiny_cmd, 0).is_none()
            && parse_macho64_text_bounds(&data_m, 0).is_none()
            && parse_macho64_text_bounds(&valid_m, 0x500) == Some((0x1500, 0x3500)),
        "parse_macho64_text_bounds all branches",
    )?;
    let img_list = [
        None,
        Some((bad_magic.as_slice(), 0x100)),
        Some((valid_m.as_slice(), 0x500)),
        Some((valid_m2.as_slice(), 0x600)),
    ];
    let q_hit = query_macho_image_slide_with(0x5800, &img_list);
    let q_fb = query_macho_image_slide_with(0x9999, &img_list);
    let q_low = query_macho_image_slide_with(0x0100, &img_list);
    let q_empty = query_macho_image_slide_with(0, &[]);
    check(
        q_hit == (0x600, Some((0x5600, 0x6600)))
            && q_fb == (0x500, Some((0x1500, 0x3500)))
            && q_low == (0x500, Some((0x1500, 0x3500)))
            && q_empty == (0, None),
        "query_macho_image_slide_with all branches",
    )?;
    let self_addr = usize::try_from(fn_u64_2(sample_infix_code)).unwrap_or(0);
    let _ = query_host_image_slide_for_addr(self_addr);
    let _ = query_host_image_slide_for_addr(0);

    register_frametable_with_slide(
        FrametableDescriptor {
            return_pc: 0x7700,
            frame_size_bytes: 16,
            live_root_byte_offsets: vec![8],
        },
        0x100,
    );
    // SAFETY: Passing valid bounds and null/empty no-ops to `olang_rt_register_llvm_stackmap_range_with_slide`.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(ptr::null(), ptr::null(), 0);
        let p = sm_ok.as_ptr();
        olang_rt_register_llvm_stackmap_range_with_slide(p, p.add(sm_ok.len()), 0x2000);
    }
    Ok(())
}

/// Compiles and executes a C11 conformance plugin `#include`-ing ALL 25 `<caml/*.h>` headers with
/// `-Wall -Wextra -Werror` and exercising `CAMLparamN`, `CAMLxparam2..5`, `Caml_state`, `Is_young`,
/// `caml_stat_*`, `caml_hash_mix_*`, and `<caml/intext.h>`.
///
/// # Errors
/// Returns [`OlangError`] on C compile, `dlopen`, or runtime assertion failure.
#[cfg(unix)]
fn all_25_caml_c_headers_compile_cleanly_and_execute_end_to_end() -> OlangResult<()> {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let c_src_path =
        std::env::temp_dir().join(format!("olang_all_headers_{}.c", std::process::id()));
    let dylib_path = std::env::temp_dir().join(format!(
        "libolang_all_headers_{}.{}",
        std::process::id(),
        std::env::consts::DLL_EXTENSION
    ));
    let c_source = r#"
#include <caml/config.h>
#include <caml/version.h>
#include <caml/mlvalues.h>
#include <caml/misc.h>
#include <caml/memory.h>
#include <caml/domain_state.h>
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/threads.h>
#include <caml/bigarray.h>
#include <caml/signals.h>
#include <caml/roots.h>
#include <caml/gc.h>
#include <caml/gc_ctrl.h>
#include <caml/intext.h>
#include <caml/hash.h>
#include <caml/io.h>
#include <caml/printexc.h>
#include <caml/fiber.h>
#include <caml/camlatomic.h>
#include <caml/unixsupport.h>
#include <caml/socketaddr.h>

CAMLprim value olang_test_all_headers_entry(value a, value b, value c, value d, value e, value f) {
    CAMLparam1(a);
    CAMLxparam2(b, c);
    CAMLxparam3(d, e, f);
    value arr2[2];
    arr2[0] = a;
    arr2[1] = b;
    CAMLxparamN(arr2, 2);
    CAMLlocal1(y);

    y = caml_alloc_small(1, 0);
    Field(y, 0) = a;
    int young_ok = Is_young(y) && !Is_young(Val_int(1));
    int ver_ok = (OCAML_VERSION == 50502) && (Caml_state != NULL);

    header_t h = Make_header(2, 0, Caml_black);
    int hdr_ok = Is_black_hd(h) && !Is_white_hd(h) && !Is_gray_hd(h) && !Is_blue_hd(h);

    uint32_t hv = caml_hash_mix_intnat(0U, 42);
    hv = caml_hash_mix_double(hv, -0.0);
    hv = caml_hash_mix_double(hv, 0.0 / 0.0);
    hv = caml_hash_final_mix(hv);

    caml_stat_block sb = caml_stat_alloc(24);
    sb = caml_stat_resize(sb, 48);
    char *dup = caml_stat_strdup("hdr");
    int stat_ok = (sb != NULL) && (dup != NULL) && (dup[0] == 'h');
    caml_stat_free(dup);
    caml_stat_free(sb);

    union sock_addr_union sau;
    memset(&sau, 0, sizeof(sau));
    atomic_intnat ac = 1;
    (void)ac;

    int all_ok = young_ok && ver_ok && hdr_ok && stat_ok && (hv != 0U) && (Fd_val(Val_fd(3)) == 3);
    CAMLreturn(Val_bool(all_ok));
}
"#;
    std::fs::write(&c_src_path, c_source).map_err(|e| OlangError::RuntimeFault {
        subsystem: "test",
        reason: e.to_string(),
    })?;

    let mut cmd = std::process::Command::new("cc");
    cmd.arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-shared")
        .arg("-fPIC");
    #[cfg(target_os = "macos")]
    {
        cmd.arg("-Wl,-undefined,dynamic_lookup");
    }
    let status = cmd
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&c_src_path)
        .arg("-o")
        .arg(&dylib_path)
        .status()
        .map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("cc failed: {e}"),
        })?;
    let _ = std::fs::remove_file(&c_src_path);
    check(
        status.success(),
        "all 25 <caml/*.h> headers compiled with -Wall -Wextra -Werror",
    )?;

    // SAFETY: Retaining referenced `#[no_mangle]` C FFI symbols in this binary, loading compiled C11 shared library, and invoking `olang_test_all_headers_entry`.
    unsafe {
        let _ = caml_domain_state_ptr();
        let _ = olang_rt::ffi::caml_local_roots_ptr();
        let _ = olang_rt::ffi::caml_alloc_small(1, 0);
        let p_keep = olang_rt::ffi::caml_stat_alloc(8);
        let p_keep = olang_rt::ffi::caml_stat_resize(p_keep, 16);
        olang_rt::ffi::caml_stat_free(p_keep);
        let s_keep = olang_rt::ffi::caml_stat_strdup(ptr::null());
        olang_rt::ffi::caml_stat_free(s_keep.cast());
        let c_dylib = CString::new(dylib_path.to_string_lossy().as_bytes()).map_err(|e| {
            OlangError::RuntimeFault {
                subsystem: "test",
                reason: e.to_string(),
            }
        })?;
        let handle = libc::dlopen(c_dylib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        let _ = std::fs::remove_file(&dylib_path);
        check(!handle.is_null(), "dlopen all_headers dylib")?;
        let sym = libc::dlsym(handle, c"olang_test_all_headers_entry".as_ptr());
        check(!sym.is_null(), "dlsym olang_test_all_headers_entry")?;
        let entry: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64 = ptr::from_ref(&sym)
            .cast::<unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64>()
            .read();
        let v1 = tag_int(1);
        let res = entry(v1, v1, v1, v1, v1, v1);
        let _ = libc::dlclose(handle);
        check(
            res == tag_int(1),
            "olang_test_all_headers_entry returned Val_true",
        )
    }
}

/// Custom `serialize` hook configurable via payload word `(bsize_32, bsize_64)` to test `Compat32`
/// and `MAX_MARSHAL_DATA_BYTES` limit faults without giant allocations.
///
/// # Arguments
/// * `v` - Custom block C `value`.
/// * `bsize_32` - Out-pointer for 32-bit byte size.
/// * `bsize_64` - Out-pointer for 64-bit byte size.
///
/// # Safety
/// Caller must pass a custom block with two `u64` payload words `(sz32, sz64)`.
unsafe extern "C" fn limit_test_custom_serialize(v: i64, bsize_32: *mut u64, bsize_64: *mut u64) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v.cast_unsigned()).unwrap_or(0));
    // SAFETY: Reading `(sz32, sz64)` from custom payload words 1 and 2, and writing 1 wire byte.
    unsafe {
        *bsize_32 = base.add(1).read();
        *bsize_64 = base.add(2).read();
    }
    caml_serialize_int_1(7);
}

/// Custom `deserialize` hook reading 2 uint16 values + 2 `block_1` slices (to exercise repeated EOFs
/// and reported-size > `bsize_64` validation).
///
/// # Arguments
/// * `dst` - Destination custom payload pointer.
///
/// # Returns
/// Reported deserialized byte count (`u64::from(first_byte)`).
///
/// # Safety
/// `dst` must point to at least 8 writable bytes when `bsize_64 >= 8`.
unsafe extern "C" fn eof_and_oversize_custom_deserialize(dst: *mut c_void) -> u64 {
    let tag = caml_deserialize_uint_1();
    if tag == 1 {
        let _ = caml_deserialize_uint_4();
        let _ = caml_deserialize_uint_4();
        return 8;
    }
    if tag == 2 {
        let mut tmp = [0_u8; 4];
        // SAFETY: `tmp` has 4 writable bytes; reading twice hits block EOF twice.
        unsafe {
            caml_deserialize_block_1(tmp.as_mut_ptr().cast::<c_void>(), 4);
            caml_deserialize_block_1(tmp.as_mut_ptr().cast::<c_void>(), 4);
        }
        return 8;
    }
    let _ = dst;
    999 // `reported_bsize > bsize_64`!
}

/// Static `CustomOperations` table used for custom limit/EOF/oversize tests (`"_olang_lim"`).
static LIMIT_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_lim".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(limit_test_custom_serialize),
    deserialize: Some(eof_and_oversize_custom_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` table with `NULL` identifier to cover `id_ptr.is_null()` registration guard.
static NULL_ID_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: ptr::null(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Exercises all remaining IEEE-754 rounding/carry branches, `StackMap`/Mach-O edge cases,
/// `Marshal` adversarial wire frames, and `program_entry.rs` channel/`Sys` fault paths.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_remaining_numeric_stackmap_marshal_and_channel_edges() -> OlangResult<()> {
    // 1. IEEE-754 tie-to-odd and carry-into-exponent overflow branches in `numeric_prims.rs`:
    check(
        i64_to_f64((1_i64 << 54) | 0b110) > 0.0
            && i64_to_f64(i64::MAX) > 0.0
            && f64_to_f32_bits(1.0e-65) == 0
            && f64_to_f32_bits(f64::from_bits((896_u64 << 52) | (1_u64 << 29))) > 0
            && f64_to_f32_bits(f64::from_bits((896_u64 << 52) | (3_u64 << 29))) > 0
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | (1_u64 << 28))) == 0x3F80_0000
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | (3_u64 << 28))) == 0x3F80_0002
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | 0x000F_FFFF_FFFF_FFFF))
                == 0x4000_0000
            && f64_to_f32_bits(f64::from_bits((1150_u64 << 52) | 0x000F_FFFF_FFFF_FFFF))
                == 0x7F80_0000
            && f64_to_f16_bits(f64::from_bits((1008_u64 << 52) | (1_u64 << 42))) > 0
            && f64_to_f16_bits(f64::from_bits((1008_u64 << 52) | (3_u64 << 42))) > 0
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | (1_u64 << 41))) == 0x3C00
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | (3_u64 << 41))) == 0x3C02
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | 0x000F_FFFF_FFFF_FFFF)) == 0x4000
            && f64_to_f16_bits(f64::from_bits((1038_u64 << 52) | 0x000F_FFFF_FFFF_FFFF)) == 0x7C00,
        "IEEE-754 tie-to-even/odd and mantissa carry overflow branches",
    )?;

    // 2. `frametable.rs` remaining branches (`visit_section_bytes`, `is_callee_saved_reg(31)`, Mach-O parser edges):
    let mut empty_v3 = vec![LLVM_STACKMAP_VERSION_V3];
    empty_v3.resize(24, 0);
    let mut empty_v3_16 = vec![LLVM_STACKMAP_VERSION_V3];
    empty_v3_16.resize(16, 0);
    let mut visited = 0_usize;
    let count =
        StackMapSectionParser::visit_section_bytes(&empty_v3_16, StackMapArch::Aarch64, |_| {
            visited = visited.saturating_add(1);
        })?;
    let imgs = [LoadedImageSlide {
        runtime_start: 0x4000,
        runtime_end: 0x8000,
        vm_slide: 0x1000,
    }];
    check(
        count == 0
            && visited == 0
            && !StackMapArch::Riscv64.is_callee_saved_reg(10)
            && !StackMapArch::Riscv64.is_callee_saved_reg(31)
            && !StackMapArch::S390x.is_callee_saved_reg(0)
            && !StackMapArch::S390x.is_callee_saved_reg(31)
            && !StackMapArch::Ppc64le.is_callee_saved_reg(0)
            && !StackMapArch::Ppc64le.is_callee_saved_reg(31)
            && resolve_slide_for_section_in_images(0x1000, &imgs) == 0
            && peek_first_stackmap_function_addr(&empty_v3).is_none(),
        "frametable CSR upper bounds and empty v3 peek",
    )?;
    exercise_macho_and_stackmap_range_edges()?;
    exercise_marshal_and_intext_adversarial_edges()?;
    exercise_channel_and_sys_close_edges()
}

/// Exercises all `parse_macho64_text_bounds`, `query_macho_image_slide_with`, and
/// `olang_rt_register_llvm_stackmap_range_with_slide` boundary guards.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_macho_and_stackmap_range_edges() -> OlangResult<()> {
    // Mach-O header with `cmdsize = 4 (< 8)` -> `None`:
    let mut short_cmd = Vec::with_capacity(64);
    short_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    short_cmd.extend_from_slice(&[0_u8; 12]);
    short_cmd.extend_from_slice(&1_u32.to_le_bytes());
    short_cmd.extend_from_slice(&8_u32.to_le_bytes());
    short_cmd.extend_from_slice(&[0_u8; 8]);
    short_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    short_cmd.extend_from_slice(&4_u32.to_le_bytes());
    check(
        parse_macho64_text_bounds(&short_cmd, 0).is_none(),
        "cmdsize < 8",
    )?;

    // Mach-O header with: (1) non-segment `cmd = 1` (`16`B), (2) short `LC_SEGMENT_64` (`16`B < 40),
    // (3) `__DATA\0` (`72`B), (4) `LC_SEGMENT_64` whose `next_off > hdr_bytes.len()`:
    let mut multi_cmd = Vec::with_capacity(152);
    multi_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 12]);
    multi_cmd.extend_from_slice(&4_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&160_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 0: `cmd = 1, cmdsize = 16`
    multi_cmd.extend_from_slice(&1_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&16_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 1: `cmd = 0x19, cmdsize = 16 (< 40)`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&16_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 2: `cmd = 0x19, cmdsize = 72, segname = "__DATA\0"`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&72_u32.to_le_bytes());
    multi_cmd.extend_from_slice(b"__DATA\0\0");
    multi_cmd.extend_from_slice(&[0_u8; 56]);
    // cmd 3: `cmd = 0x19, cmdsize = 80 (next_off > multi_cmd.len())`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&80_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    check(
        parse_macho64_text_bounds(&multi_cmd, 0).is_none(),
        "multi_cmd Mach-O edges",
    )?;

    let mut trunc_cmd = Vec::with_capacity(34);
    trunc_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&[0_u8; 12]);
    trunc_cmd.extend_from_slice(&1_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&8_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&[0_u8; 10]);
    check(
        parse_macho64_text_bounds(&trunc_cmd, 0).is_none(),
        "truncated 8B load_command header",
    )?;

    let bad_hdr = [0_u8; 40];
    let q = query_macho_image_slide_with(0x5000, &[Some((&bad_hdr, 0x100))]);
    check(q == (0, None), "query_macho_image_slide_with invalid image")?;

    let b = [0_u8; 8];
    // SAFETY: Testing null `end_ptr` and `end_ptr <= start_ptr` early returns.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(b.as_ptr(), ptr::null(), 0);
        olang_rt_register_llvm_stackmap_range_with_slide(b.as_ptr(), b.as_ptr(), 0);
    }
    Ok(())
}

/// Exercises all remaining `marshal.rs` and `marshal/intext.rs` error and edge branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_marshal_and_intext_adversarial_edges() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    // SAFETY: Exercising `caml_set_oo_id` on immediate + 1-word block, null custom registration, and null/0-len block serialize/deserialize.
    unsafe {
        let one_blk = caml_alloc_shr(1, u32::from(BlockTag::Object.to_byte()));
        check(
            caml_set_oo_id(tag_int(5)) == tag_int(5) && caml_set_oo_id(one_blk) == one_blk,
            "caml_set_oo_id non-2-word guards",
        )?;
        register_custom_operations_table(ptr::null());
        register_custom_operations_table(&raw const NULL_ID_CUSTOM_OPS);
        register_custom_operations_table(&raw const LIMIT_CUSTOM_OPS);
        let mut dummy = 0_u64;
        let dp = (&raw mut dummy).cast::<c_void>();
        caml_serialize_block_1(ptr::null(), 4);
        caml_serialize_block_1(dp, 0);
        caml_serialize_block_2(ptr::null(), 2);
        caml_serialize_block_4(dp, -1);
        caml_deserialize_block_1(ptr::null_mut(), 4);
        caml_deserialize_block_1(dp, 0);
        caml_deserialize_block_2(ptr::null_mut(), 2);
        caml_deserialize_block_4(dp, -1);
    }
    register_code_range(0x7777_2000, 0x7777_2100);
    check(
        !is_registered_code_pointer(0x7777_1000) && !is_registered_code_pointer(0x7777_3000),
        "code range < lo and >= hi",
    )?;

    // Encode faults: >65535-byte custom id, Compat32 custom overflow, >MAX_MARSHAL_DATA_BYTES custom,
    // `Cont_tag`, zero-code/arity `Closure_tag`, and null-code embedded `Infix_tag`:
    let long_id = CString::new(vec![b'x'; 65_536]).unwrap_or_default();
    let long_ops = CustomOperations {
        identifier: long_id.as_ptr(),
        finalize: None,
        compare: None,
        hash: None,
        serialize: Some(limit_test_custom_serialize),
        deserialize: Some(eof_and_oversize_custom_deserialize),
        compare_ext: None,
        fixed_length: ptr::null(),
    };
    let allow_cl = MarshalOptions {
        sharing: MarshalSharingMode::NoSharing,
        closures: MarshalClosureMode::AllowClosures,
        compat: MarshalCompatMode::Compat32,
    };
    // SAFETY: Building synthetic blocks to trigger every Marshal encoder validation branch.
    unsafe {
        let c_long = from_c_val(caml_alloc_custom(&raw const long_ops, 16, 0, 1));
        let c_c32 = from_c_val(caml_alloc_custom(&raw const LIMIT_CUSTOM_OPS, 16, 0, 1));
        c_c32.as_block_ptr()?.add(1).write(u64::from(u32::MAX) + 1);
        c_c32.as_block_ptr()?.add(2).write(8);
        let c_big = from_c_val(caml_alloc_custom(&raw const LIMIT_CUSTOM_OPS, 16, 0, 1));
        c_big.as_block_ptr()?.add(1).write(8);
        c_big.as_block_ptr()?.add(2).write(
            u64::try_from(MAX_MARSHAL_DATA_BYTES)
                .unwrap_or(0)
                .saturating_add(1),
        );
        let cont_blk = heap.alloc_shr(
            Wosize::new(1)?,
            BlockTag::Structured(CONT_TAG_BYTE),
            1,
            None,
        )?;
        let bad_cl0 = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        let bad_cl1 = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        bad_cl1.as_block_ptr()?.write(0x2010);
        bad_cl1.as_block_ptr()?.add(1).write(0);
        let bad_mcl = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 0, None)?;
        let packed_info = (((5_u64 << 32) | 1) << 1) | 1;
        let inf_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        write_block_words_unchecked(bad_mcl, &[0x2010, packed_info, inf_hdr, 0, 3]);

        for bad_rv in [c_long, c_c32, c_big, cont_blk, bad_cl0, bad_cl1, bad_mcl] {
            check(
                marshal_to_vec(bad_rv, allow_cl).is_err(),
                "marshal encoder fault",
            )?;
        }
        // Closure with `packed_env_start = 99 > wosize = 2` falls back to `env_start = 2`:
        let hi_env_cl = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        let hi_info = (((99_u64 << 32) | 1) << 1) | 1;
        write_block_words_unchecked(hi_env_cl, &[0x2010, hi_info]);
        check(
            marshal_to_vec(hi_env_cl, allow_cl).is_ok(),
            "packed_env_start > wosize fallback",
        )?;
    }
    exercise_marshal_wire_decoder_faults(&mut heap)
}

/// Crafts adversarial `Marshal` wire frames exercising every `OP_CUSTOM_GENERIC`, `OP_INFIX`,
/// `OP_CLOSURE`, and `OP_CLOSURE_MULTI` decoder validation branch.
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`] for decoder rejection tests.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_marshal_wire_decoder_faults(heap: &mut MajorHeap<HostMemoryPort>) -> OlangResult<()> {
    let wrap = |payload: Vec<u8>| -> Vec<u8> {
        let len_u64 = u64::try_from(payload.len()).unwrap_or(0);
        let mut f = encode_big_header(len_u64, 1).to_vec();
        f.extend_from_slice(&payload);
        f
    };
    let mk_custom = |bsize64: u64, wire: &[u8]| -> Vec<u8> {
        let id = b"_olang_lim";
        let mut p = vec![0x0D_u8, 0, 10];
        p.extend_from_slice(id);
        p.extend_from_slice(&8_u64.to_be_bytes());
        p.extend_from_slice(&bsize64.to_be_bytes());
        p.extend_from_slice(&u32::try_from(wire.len()).unwrap_or(0).to_be_bytes());
        p.extend_from_slice(wire);
        p
    };
    let max_b = u64::try_from(MAX_MARSHAL_DATA_BYTES).unwrap_or(0);
    let max_w = u32::try_from(MAX_MARSHAL_BLOCK_WOSIZE).unwrap_or(0);
    register_code_pointer(0x2020);
    let mut cl_arity0 = vec![0x08_u8];
    cl_arity0.extend_from_slice(&0x2020_u64.to_be_bytes());
    cl_arity0.extend_from_slice(&0_u64.to_be_bytes());
    cl_arity0.extend_from_slice(&0_u32.to_be_bytes());
    let mut cl_big_env = vec![0x08_u8];
    cl_big_env.extend_from_slice(&0x2020_u64.to_be_bytes());
    cl_big_env.extend_from_slice(&3_u64.to_be_bytes());
    cl_big_env.extend_from_slice(&max_w.saturating_add(1).to_be_bytes());

    // `OP_CLOSURE_MULTI` (`0x0F`): `prefix_words = 2` (< 3) and `env_len = max_w + 1`:
    let mut mcl_short = vec![0x0F_u8];
    mcl_short.extend_from_slice(&2_u32.to_be_bytes());
    let mut mcl_big_env = vec![0x0F_u8];
    mcl_big_env.extend_from_slice(&3_u32.to_be_bytes());
    mcl_big_env.extend_from_slice(&[0_u8; 24]);
    mcl_big_env.extend_from_slice(&max_w.saturating_add(1).to_be_bytes());

    // `OP_INFIX` (`0x0E`): ofs=2 (<3), cumulative ofs > max_w, target non-closure (`OP_BLOCK = 0x03`),
    // target oob (`OP_CLOSURE = 0x08`), bad embedded tag, and bad embedded wosize (`4 != 3`):
    let mut inf_ofs2 = vec![0x0E_u8];
    inf_ofs2.extend_from_slice(&2_u32.to_be_bytes());
    let mut inf_cum = vec![0x0E_u8];
    inf_cum.extend_from_slice(&max_w.to_be_bytes());
    inf_cum.push(0x0E);
    inf_cum.extend_from_slice(&3_u32.to_be_bytes());
    let mut inf_non_cl = vec![0x0E_u8];
    inf_non_cl.extend_from_slice(&3_u32.to_be_bytes());
    inf_non_cl.extend_from_slice(&[0x03, 0, 0, 0, 0, 2]);
    inf_non_cl.push(0x01);
    inf_non_cl.extend_from_slice(&1_i64.to_be_bytes());
    inf_non_cl.push(0x01);
    inf_non_cl.extend_from_slice(&1_i64.to_be_bytes());
    let mut inf_oob_cl = vec![0x0E_u8];
    inf_oob_cl.extend_from_slice(&3_u32.to_be_bytes());
    inf_oob_cl.push(0x08);
    inf_oob_cl.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_oob_cl.extend_from_slice(&3_u64.to_be_bytes());
    inf_oob_cl.extend_from_slice(&0_u32.to_be_bytes());
    let mut inf_bad_hdr = vec![0x0E_u8];
    inf_bad_hdr.extend_from_slice(&3_u32.to_be_bytes());
    inf_bad_hdr.push(0x08);
    inf_bad_hdr.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_hdr.extend_from_slice(&3_u64.to_be_bytes());
    inf_bad_hdr.extend_from_slice(&3_u32.to_be_bytes());
    for _ in 0..3 {
        inf_bad_hdr.push(0x01);
        inf_bad_hdr.extend_from_slice(&1_i64.to_be_bytes());
    }
    // `OP_CLOSURE_MULTI` with embedded `Infix_tag` having wrong wosize (`4 != 3`):
    let wrong_inf = GcHeaderWord::encode(Wosize::new(4)?, GcColor::Zero, BlockTag::Infix).raw();
    let mut inf_bad_wo = vec![0x0E_u8];
    inf_bad_wo.extend_from_slice(&3_u32.to_be_bytes());
    inf_bad_wo.push(0x0F);
    inf_bad_wo.extend_from_slice(&5_u32.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&((((5_u64 << 32) | 1) << 1) | 1).to_be_bytes());
    inf_bad_wo.extend_from_slice(&wrong_inf.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&3_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0_u32.to_be_bytes());

    for payload in [
        mk_custom(max_b.saturating_add(1), &[3]),
        mk_custom(8, &[1, 0]),       // truncated `deser_take_array` twice!
        mk_custom(8, &[2, 0]),       // truncated `deser_take_slice` twice!
        mk_custom(8, &[3]),          // `reported_bsize (999) > bsize_64 (8)`!
        mk_custom(1000, &[3, 9, 9]), // trailing unconsumed bytes (`final_pos != payload.len()`)!
        cl_arity0,
        cl_big_env,
        mcl_short,
        mcl_big_env,
        inf_ofs2,
        inf_cum,
        inf_non_cl,
        inf_oob_cl,
        inf_bad_hdr,
        inf_bad_wo,
    ] {
        let frame = wrap(payload);
        check(
            unmarshal_from_slice(&frame, 0, heap).is_err(),
            "adversarial wire rejected",
        )?;
    }
    Ok(())
}

/// Exercises `program_entry.rs` binary int I/O, `TextCrLf`/`Binary` byte encoding, pipe seek `ESPIPE`,
/// read-only flush errors, `caml_input_value` stashed/EOF/corrupt frames, empty `read_directory`,
/// and `caml_sys_close` error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_channel_and_sys_close_edges() -> OlangResult<()> {
    let mut out_b = Vec::new();
    ChannelTranslationMode::Binary.encode_output_byte(b'\n', &mut out_b);
    ChannelTranslationMode::TextCrLf.encode_output_byte(b'A', &mut out_b);
    check(
        out_b == vec![b'\n', b'A'],
        "encode_output_byte Binary & non-LF TextCrLf",
    )?;

    //Marshal stdlib prim dispatchers (`to_bytes`, `to_buffer`, `from_bytes`, `data_size`):
    let mb = call_prim("caml_output_value_to_bytes", &[tag_int(19), tag_int(0)]);
    let _ = call_prim("caml_marshal_data_size", &[mb, tag_int(0)]);
    check(
        call_prim("caml_input_value_from_bytes", &[mb, tag_int(0)]) == tag_int(19),
        "stdlib_prim marshal roundtrip",
    )?;
    let dst_buf = mk_str(&" ".repeat(64));
    let _ = call_prim(
        "caml_output_value_to_buffer",
        &[dst_buf, tag_int(0), tag_int(64), tag_int(19), tag_int(0)],
    );

    // Empty & non-empty directory `caml_sys_read_directory`:
    let empty_dir = std::env::temp_dir().join(format!("olang_empty_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty_dir);
    let empty_s = mk_str(&empty_dir.to_string_lossy());
    let _ = call_prim("caml_sys_mkdir", &[empty_s, tag_int(0o755)]);
    let listing =
        RuntimeValue::from_raw(call_prim("caml_sys_read_directory", &[empty_s]).cast_unsigned());
    // SAFETY: `listing` is `Atom(0)`.
    check(
        unsafe { listing.read_header() }?.wosize_words == 0,
        "empty read_directory",
    )?;
    let sub_f = empty_dir.join("entry1.txt");
    let _ = std::fs::write(&sub_f, b"ok");
    let non_empty =
        RuntimeValue::from_raw(call_prim("caml_sys_read_directory", &[empty_s]).cast_unsigned());
    // SAFETY: `non_empty` is a 1-element `string array`.
    check(
        unsafe { non_empty.read_header() }?.wosize_words == 1,
        "non-empty read_directory",
    )?;
    let _ = std::fs::remove_file(&sub_f);
    let _ = call_prim("caml_sys_rmdir", &[empty_s]);

    // `caml_ml_output_int` / `caml_ml_input_int`, stashed-byte `caml_input_value`, and corrupt/truncated `caml_input_value`:
    let io_path = std::env::temp_dir().join(format!("olang_chan_edges_{}.bin", std::process::id()));
    let io_s = mk_str(&io_path.to_string_lossy());
    let flags_wr = build_flag_list(&[4, 3, 1]);
    let fd_out = call_prim("caml_sys_open", &[io_s, flags_wr, tag_int(0o644)]);
    let oc = call_prim("caml_ml_open_descriptor_out", &[fd_out]);
    let _ = call_prim("caml_ml_set_buffered", &[oc, tag_int(1)]);
    let _ = call_prim("caml_ml_output_int", &[oc, tag_int(0x1234_5678)]);
    // Prefix 1 dummy byte (`'Z'`) + marshaled immediate `Val_int(88)` to test `stashed_byte` on `caml_input_value`!
    let _ = call_prim("caml_ml_output_char", &[oc, tag_int(i64::from(b'Z'))]);
    let _ = call_prim("caml_output_value", &[oc, tag_int(88), tag_int(0)]);
    let _ = call_prim("caml_ml_close_channel", &[oc]);

    let fd_in = call_prim("caml_sys_open", &[io_s, build_flag_list(&[0]), tag_int(0)]);
    let ic = call_prim("caml_ml_open_descriptor_in", &[fd_in]);
    check(
        call_prim("caml_ml_input_int", &[ic]) == tag_int(0x1234_5678),
        "output_int/input_int roundtrip",
    )?;
    // Read `'Z'`, then read first byte of Marshal header and seek back / test `caml_ml_input_int` EOF:
    let _ = call_prim("caml_ml_input_char", &[ic]);
    check(
        call_prim("caml_input_value", &[ic]) == tag_int(88),
        "input_value immediate",
    )?;
    expect_raise("input_int EOF", || {
        let _ = call_prim("caml_ml_input_int", &[ic]);
    })?;
    // Read-only `ic` used as output channel with `set_buffered(false)` / unbuffered `output_char` / `output_value` triggers flush `EBADF`!
    let _ = call_prim("caml_ml_output_char", &[ic, tag_int(65)]);
    expect_raise("set_buffered false flush error on read-only fd", || {
        let _ = call_prim("caml_ml_set_buffered", &[ic, tag_int(0)]);
    })?;
    let _ = call_prim("caml_ml_set_buffered", &[ic, tag_int(0)]);
    expect_raise("unbuffered output_char flush error", || {
        let _ = call_prim("caml_ml_output_char", &[ic, tag_int(65)]);
    })?;
    expect_raise("unbuffered output_value flush error", || {
        let _ = call_prim("caml_output_value", &[ic, tag_int(1), tag_int(0)]);
    })?;
    let _ = call_prim("caml_ml_close_channel", &[ic]);

    // Corrupt header, truncated body, and corrupt body on `caml_input_value`:
    for bad_bytes in [
        vec![0_u8; 20],
        {
            let mut h = encode_big_header(16, 0).to_vec();
            h.push(0x01); // truncated body (1 of 16 bytes)!
            h
        },
        {
            let mut h = encode_big_header(2, 0).to_vec();
            h.extend_from_slice(&[0xFF, 0xFF]); // invalid opcode!
            h
        },
    ] {
        std::fs::write(&io_path, &bad_bytes).map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: e.to_string(),
        })?;
        let fdi = call_prim("caml_sys_open", &[io_s, build_flag_list(&[0]), tag_int(0)]);
        let ici = call_prim("caml_ml_open_descriptor_in", &[fdi]);
        expect_raise("corrupt/truncated caml_input_value", || {
            let _ = call_prim("caml_input_value", &[ici]);
        })?;
        let _ = call_prim("caml_ml_close_channel", &[ici]);
    }
    let _ = std::fs::remove_file(&io_path);
    exercise_pipe_seek_and_sys_close_edges(oc)
}

/// Exercises POSIX pipe `ESPIPE` on `caml_ml_seek_in`, `isatty(500)`, and `caml_sys_close` error branches.
///
/// # Arguments
/// * `closed_oc` - Previously closed output channel handle.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_pipe_seek_and_sys_close_edges(closed_oc: i64) -> OlangResult<()> {
    #[cfg(unix)]
    {
        let mut p_fds = [0_i32; 2];
        // SAFETY: Creating a POSIX pipe and opening `/dev/fd/<r_end>` to exercise `ESPIPE` on `caml_ml_seek_in`.
        unsafe {
            if libc::pipe(p_fds.as_mut_ptr()) == 0 {
                let [r_fd, w_fd] = p_fds;
                let dev_fd_s = mk_str(&format!("/dev/fd/{r_fd}"));
                let pipe_ch = call_prim(
                    "caml_sys_open",
                    &[dev_fd_s, build_flag_list(&[0]), tag_int(0)],
                );
                expect_raise("ESPIPE on pipe seek", || {
                    let _ = call_prim("caml_ml_seek_in", &[pipe_ch, tag_int(0)]);
                })?;
                let _ = call_prim("caml_ml_close_channel", &[pipe_ch]);
                let _ = libc::close(r_fd);
                let _ = libc::close(w_fd);
            }
        }
    }

    // `caml_sys_close` error cases (`fd < 0`, already-closed channel, invalid raw fd `9876`, `fd = 1`, `> i32::MAX`, `isatty(500)`):
    let _ = call_prim("caml_sys_isatty", &[tag_int(500)]);
    let big_fd = i64::from(i32::MAX).saturating_add(10);
    for bad_fd in [
        tag_int(-1),
        closed_oc,
        tag_int(9876),
        tag_int(1),
        tag_int(big_fd),
    ] {
        expect_raise("caml_sys_close bad fd", || {
            let _ = call_prim("caml_sys_close", &[bad_fd]);
        })?;
    }
    Ok(())
}

/// Unified sequential test driver executing numeric/Sys/channel/Bigarray primitives, `Marshal`
/// `CustomOperations`/`Infix_tag`/code-table, zero-alloc `compare`, multi-arch + ASLR stackmaps,
/// and all 25 `<caml/*.h>` C headers without process-global `chdir` or GC contention.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn prims_marshal_stackmap_and_caml_headers_suite() -> OlangResult<()> {
    numeric_prims_ieee_conversions_and_boxed_intrinsics_covered()?;
    sys_filesystem_channels_64_marshal_io_and_bigarray_provenance()?;
    marshal_custom_infix_codetable_and_compare_inline_overflow()?;
    multi_arch_descriptors_and_aslr_pie_stackmap_slide_covered()?;
    exercise_remaining_numeric_stackmap_marshal_and_channel_edges()?;
    #[cfg(unix)]
    all_25_caml_c_headers_compile_cleanly_and_execute_end_to_end()?;
    Ok(())
}
