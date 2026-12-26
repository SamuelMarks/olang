// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Scalar `%int` / `%cmp` intrinsics, string/bytes blitting, numeric format/parse, and `Marshal` buffer primitives.

use crate::compare::{FloatNanPolicy, StructuralOrdering, compare_values};
use crate::ffi::{
    AllocTarget, alloc_block_internal, alloc_exn_packet_named, from_c_val, or_raise_invalid_arg,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, to_c_val, with_channel_mut,
    with_global_inner, write_block_words_unchecked,
};
use crate::marshal::{alloc_boxed_int32, alloc_boxed_int64, alloc_boxed_nativeint};
use crate::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, OcamlInt63};
use std::fs::File;

use super::channels_io::flush_channel_by_id;
use super::{
    ChannelTranslationMode, marshal_input_value_from_channel, marshal_output_value_to_channel,
    try_dispatch_optional_marshal_prim,
};

/// Extracts argument `idx` from `params`, returning `RuntimeValue::UNIT` if out of bounds.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Decoded [`RuntimeValue`].
pub(super) fn arg_rv(params: &[i64], idx: usize) -> RuntimeValue {
    RuntimeValue::from_raw(params.get(idx).copied().unwrap_or(1).cast_unsigned())
}

/// Reads an untagged `i64` from `params[idx]`.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Untagged 63-bit integer widened to `i64`.
pub(super) fn arg_i64(params: &[i64], idx: usize) -> i64 {
    arg_rv(params, idx).to_int63().map_or(0, OcamlInt63::raw)
}

/// Reads an unboxed `f64` from boxed `Double_tag` `params[idx]`.
///
/// # Arguments
/// * `params` - Raw `i64` parameter slice.
/// * `idx` - 0-based parameter index.
///
/// # Returns
/// Unboxed `f64`.
fn arg_f64(params: &[i64], idx: usize) -> f64 {
    let rv = arg_rv(params, idx);
    // SAFETY: Caller passes a live `Double_tag` block for float primitives.
    or_raise_invalid_arg(unsafe { rv.read_double() })
}

/// Boxes an `f64` on the heap as `Double_tag` (`253`).
///
/// # Arguments
/// * `val` - Unboxed `f64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_f64(val: f64) -> i64 {
    // SAFETY: Delegating to `caml_copy_double`.
    from_c_val(unsafe { crate::ffi::caml_copy_double(val) })
        .raw()
        .cast_signed()
}

/// Allocates an OCaml `String_tag` block on the non-moving major heap initialized from `bytes`.
///
/// # Arguments
/// * `bytes` - Source byte slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
pub(super) fn alloc_str_bits(bytes: &[u8]) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        inner.major_heap.alloc_string(bytes)
    }));
    rv.raw().cast_signed()
}

/// Allocates an OCaml `String_tag` block in the young nursery (falling back to major heap for large strings).
///
/// # Arguments
/// * `bytes` - Source byte slice.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
pub(super) fn alloc_young_str_bits(bytes: &[u8]) -> i64 {
    let wosize_words = (bytes.len() / 8).saturating_add(1);
    let rv = or_raise_invalid_arg(alloc_block_internal(
        wosize_words,
        BlockTag::String.to_byte(),
        AllocTarget::YoungPreferred,
    ));
    // SAFETY: `rv` was freshly allocated with `wosize_words` words and `BlockTag::String`.
    or_raise_invalid_arg(unsafe { rv.init_string_bytes(bytes) });
    rv.raw().cast_signed()
}

/// Reads the raw `i64` payload from a 2-word `Custom_tag` (`int64` / `nativeint`) block.
///
/// # Arguments
/// * `rv` - Boxed custom integer [`RuntimeValue`].
///
/// # Returns
/// Payload `i64`.
pub(super) fn read_custom_i64(rv: RuntimeValue) -> i64 {
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block stores the 64-bit integer payload.
    unsafe { ptr.add(1).read().cast_signed() }
}

/// Reads the raw `i32` payload from a 2-word `Custom_tag` (`int32`) block.
///
/// # Arguments
/// * `rv` - Boxed `int32` [`RuntimeValue`].
///
/// # Returns
/// Payload `i32`.
fn read_custom_i32(rv: RuntimeValue) -> i32 {
    let ptr = or_raise_invalid_arg(rv.as_block_ptr());
    // SAFETY: Word 1 of 2-word `Custom_tag` block stores the low-order 32-bit integer payload.
    unsafe { crate::marshal::read_boxed_int32_payload(ptr) }
}

/// Boxes an `i64` into an OCaml `int64` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
pub(super) fn box_i64(v: i64) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int64(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Boxes an `i32` into an OCaml `int32` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i32`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_i32(v: i32) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_int32(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Boxes an `i64` into an OCaml `nativeint` `Custom_tag` block.
///
/// # Arguments
/// * `v` - Raw `i64`.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn box_nativeint(v: i64) -> i64 {
    let rv = or_raise_invalid_arg(with_global_inner(|inner| {
        alloc_boxed_nativeint(&mut inner.major_heap, v)
    }));
    rv.raw().cast_signed()
}

/// Dispatches comparison and 63-bit integer `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_percent_int_and_cmp(prim: &str, params: &[i64]) -> Option<i64> {
    let out: RuntimeValue = match prim {
        "%identity" | "%opaque" | "%obj_magic" => arg_rv(params, 0),
        "%ignore" => RuntimeValue::UNIT,
        "%boolnot" => RuntimeValue::from_bool(arg_i64(params, 0) == 0),
        "%eq" => RuntimeValue::from_bool(arg_rv(params, 0) == arg_rv(params, 1)),
        "%noteq" => RuntimeValue::from_bool(arg_rv(params, 0) != arg_rv(params, 1)),
        "%equal" | "%notequal" | "%lessthan" | "%lessequal" | "%greaterthan" | "%greaterequal"
        | "%compare" => eval_structural_cmp_intrinsic(prim, params),
        "%negint" => RuntimeValue::from_i64_wrapping(0_i64.wrapping_sub(arg_i64(params, 0))),
        "%addint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_add(arg_i64(params, 1)))
        }
        "%subint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_sub(arg_i64(params, 1)))
        }
        "%mulint" => {
            RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_mul(arg_i64(params, 1)))
        }
        "%divint" | "%modint" => eval_div_mod_intrinsic(prim, params),
        "%andint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) & arg_i64(params, 1)),
        "%orint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) | arg_i64(params, 1)),
        "%xorint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0) ^ arg_i64(params, 1)),
        "%lslint" | "%lsrint" | "%asrint" => eval_shift_int_intrinsic(prim, params),
        _ => return dispatch_percent_mem_and_numeric(prim, params),
    };
    Some(out.raw().cast_signed())
}

/// Evaluates structural comparison `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Comparison intrinsic name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged boolean or ordering [`RuntimeValue`].
fn eval_structural_cmp_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let policy = if prim == "%compare" {
        FloatNanPolicy::TotalOrder
    } else {
        FloatNanPolicy::Ieee754
    };
    // SAFETY: Both operands are live OCaml values.
    let ord = or_raise_invalid_arg(unsafe {
        compare_values(arg_rv(params, 0), arg_rv(params, 1), policy)
    });
    match prim {
        "%compare" => RuntimeValue::from_i64_wrapping(ord.to_total_i64()),
        "%equal" => RuntimeValue::from_bool(ord == StructuralOrdering::Equal),
        "%notequal" => RuntimeValue::from_bool(ord != StructuralOrdering::Equal),
        "%lessthan" => RuntimeValue::from_bool(ord == StructuralOrdering::Less),
        "%lessequal" => RuntimeValue::from_bool(matches!(
            ord,
            StructuralOrdering::Less | StructuralOrdering::Equal
        )),
        "%greaterthan" => RuntimeValue::from_bool(ord == StructuralOrdering::Greater),
        _ => RuntimeValue::from_bool(matches!(
            ord,
            StructuralOrdering::Greater | StructuralOrdering::Equal
        )),
    }
}

/// Evaluates `%divint` and `%modint`, raising `Division_by_zero` on zero divisor.
///
/// # Arguments
/// * `prim` - `"%divint"` or `"%modint"`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged quotient or remainder [`RuntimeValue`].
fn eval_div_mod_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let b = arg_i64(params, 1);
    if b == 0 {
        let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
        // SAFETY: Unwinding `Division_by_zero` across active trap.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
    }
    let a = arg_i64(params, 0);
    let r = if prim == "%divint" {
        a.checked_div(b).unwrap_or(a)
    } else {
        a.checked_rem(b).unwrap_or(0)
    };
    RuntimeValue::from_i64_wrapping(r)
}

/// Evaluates `%lslint`, `%lsrint`, and `%asrint` on 63-bit signed integers.
///
/// # Arguments
/// * `prim` - Shift intrinsic name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// Tagged shifted [`RuntimeValue`].
fn eval_shift_int_intrinsic(prim: &str, params: &[i64]) -> RuntimeValue {
    let sh = u32::try_from(arg_i64(params, 1) & 63).unwrap_or(0);
    match prim {
        "%lslint" => RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_shl(sh)),
        "%lsrint" => {
            let u = (arg_i64(params, 0).cast_unsigned() & ((1_u64 << 63) - 1)) >> sh;
            RuntimeValue::from_i64_wrapping(u.cast_signed())
        }
        _ => RuntimeValue::from_i64_wrapping(arg_i64(params, 0).wrapping_shr(sh)),
    }
}

/// Dispatches block field, exception raise, float, and boxed-int `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_percent_mem_and_numeric(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%field0" | "%obj_field" => {
            let idx = if prim == "%field0" {
                0
            } else {
                usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0)
            };
            // SAFETY: Reading live structured block field.
            let rv = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_field(idx) });
            Some(rv.raw().cast_signed())
        }
        "%field1" => {
            // SAFETY: Reading field 1 of live pair block.
            let rv = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_field(1) });
            Some(rv.raw().cast_signed())
        }
        "%setfield0" | "%obj_set_field" => {
            let (idx, val) = if prim == "%setfield0" {
                (0_usize, arg_rv(params, 1))
            } else {
                (
                    usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0),
                    arg_rv(params, 2),
                )
            };
            let ptr = or_raise_invalid_arg(arg_rv(params, 0).as_block_ptr());
            // SAFETY: Generational write barrier on mutable field `idx`.
            unsafe {
                crate::ffi::caml_modify(
                    ptr.add(idx).cast::<crate::ffi::CamlValue>(),
                    to_c_val(val),
                );
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "%makemutable" => {
            let blk = or_raise_invalid_arg(alloc_block_internal(1, 0, AllocTarget::YoungPreferred));
            // SAFETY: 1-word reference block.
            unsafe { write_block_words_unchecked(blk, &[arg_rv(params, 0).raw()]) };
            Some(blk.raw().cast_signed())
        }
        "%raise" | "%raise_notrace" | "%reraise" => {
            // SAFETY: Raising OCaml exception packet across active trap.
            unsafe { raise_raw_bucket_noreturn(arg_rv(params, 0).raw()) }
        }
        "%negfloat" => Some(box_f64(-arg_f64(params, 0))),
        "%absfloat" => Some(box_f64(arg_f64(params, 0).abs())),
        "%addfloat" => Some(box_f64(arg_f64(params, 0) + arg_f64(params, 1))),
        "%subfloat" => Some(box_f64(arg_f64(params, 0) - arg_f64(params, 1))),
        "%mulfloat" => Some(box_f64(arg_f64(params, 0) * arg_f64(params, 1))),
        "%divfloat" => Some(box_f64(arg_f64(params, 0) / arg_f64(params, 1))),
        "%floatofint" => Some(box_f64(crate::ffi::numeric_prims::i64_to_f64(arg_i64(
            params, 0,
        )))),
        "%intoffloat" => {
            let n = crate::ffi::numeric_prims::f64_trunc_to_i64(arg_f64(params, 0));
            Some(RuntimeValue::from_i64_wrapping(n).raw().cast_signed())
        }
        _ => dispatch_percent_boxed_int_and_len(prim, params),
    }
}

/// Dispatches boxed integer (`int64`/`int32`/`nativeint`) and length `%...` intrinsics.
///
/// # Arguments
/// * `prim` - Intrinsic name starting with `'%'`.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
fn dispatch_percent_boxed_int_and_len(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "%int64_neg" | "%nativeint_neg" => {
            let v = 0_i64.wrapping_sub(read_custom_i64(arg_rv(params, 0)));
            Some(if prim == "%int64_neg" {
                box_i64(v)
            } else {
                box_nativeint(v)
            })
        }
        "%int64_add" | "%int64_sub" | "%int64_mul" | "%int64_and" | "%int64_or" | "%int64_xor" => {
            let a = read_custom_i64(arg_rv(params, 0));
            let b = read_custom_i64(arg_rv(params, 1));
            let r = match prim {
                "%int64_add" => a.wrapping_add(b),
                "%int64_sub" => a.wrapping_sub(b),
                "%int64_mul" => a.wrapping_mul(b),
                "%int64_and" => a & b,
                "%int64_or" => a | b,
                _ => a ^ b,
            };
            Some(box_i64(r))
        }
        "%int64_div" | "%int64_mod" => {
            let b = read_custom_i64(arg_rv(params, 1));
            if b == 0 {
                let pkt = alloc_exn_packet_named("Division_by_zero", &[]);
                // SAFETY: Raising `Division_by_zero` across active trap.
                unsafe { raise_raw_bucket_noreturn(pkt.raw()) };
            }
            let a = read_custom_i64(arg_rv(params, 0));
            let r = if prim == "%int64_div" {
                a.checked_div(b).unwrap_or(a)
            } else {
                a.checked_rem(b).unwrap_or(0)
            };
            Some(box_i64(r))
        }
        "%int64_lsl" | "%int64_lsr" | "%int64_asr" => {
            let a = read_custom_i64(arg_rv(params, 0));
            let sh = u32::try_from(arg_i64(params, 1) & 63).unwrap_or(0);
            let r = match prim {
                "%int64_lsl" => a.wrapping_shl(sh),
                "%int64_lsr" => (a.cast_unsigned().wrapping_shr(sh)).cast_signed(),
                _ => a.wrapping_shr(sh),
            };
            Some(box_i64(r))
        }
        "%int64_of_int" => Some(box_i64(arg_i64(params, 0))),
        "%int64_to_int" | "%nativeint_to_int" => Some(
            RuntimeValue::from_i64_wrapping(read_custom_i64(arg_rv(params, 0)))
                .raw()
                .cast_signed(),
        ),
        "%int32_of_int" => Some(box_i32(i32::try_from(arg_i64(params, 0)).unwrap_or(0))),
        "%int32_to_int" => Some(
            RuntimeValue::from_i64_wrapping(i64::from(read_custom_i32(arg_rv(params, 0))))
                .raw()
                .cast_signed(),
        ),
        "%nativeint_of_int" => Some(box_nativeint(arg_i64(params, 0))),
        "%string_length" | "%bytes_length" => {
            // SAFETY: Reading byte length of `String_tag` block.
            let len = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_len() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(len).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "%array_length" | "%obj_size" => {
            // SAFETY: Reading `wosize` of live block.
            let hdr = or_raise_invalid_arg(unsafe { arg_rv(params, 0).read_header() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(hdr.wosize_words).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        _ => crate::ffi::numeric_prims::dispatch_percent_int32_and_nativeint(prim, params),
    }
}

/// Dispatches `String` and `Bytes` `caml_*` buffer primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_bytes_and_string_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_ml_string_length" | "caml_ml_bytes_length" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let len = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_len() });
            Some(
                RuntimeValue::from_i64_wrapping(i64::try_from(len).unwrap_or(0))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_create_bytes" | "caml_create_local_bytes" => {
            let len = usize::try_from(arg_i64(params, 0)).unwrap_or_else(|_| {
                raise_named_with_rust_str("Invalid_argument", "Bytes.create");
            });
            Some(alloc_str_bits(&vec![0_u8; len]))
        }
        "caml_string_of_bytes" | "caml_bytes_of_string" => {
            Some(arg_rv(params, 0).raw().cast_signed())
        }
        "caml_fill_bytes" => {
            let b_rv = arg_rv(params, 0);
            let ofs = usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0);
            let len = usize::try_from(arg_i64(params, 2).max(0)).unwrap_or(0);
            let [fill_byte, ..] = arg_i64(params, 3).to_le_bytes();
            // SAFETY: `b_rv` is a mutable `String_tag` block.
            let slen = or_raise_invalid_arg(unsafe { b_rv.string_len() });
            let ptr = or_raise_invalid_arg(b_rv.as_block_ptr()).cast::<u8>();
            // SAFETY: `ptr` has `slen` payload bytes.
            let dst = unsafe { core::slice::from_raw_parts_mut(ptr, slen) };
            if let Some(sub) = dst.get_mut(ofs..ofs.saturating_add(len)) {
                sub.fill(fill_byte);
            }
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_blit_string" | "caml_blit_bytes" => {
            blit_bytes_slice(params);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_string_unsafe_get"
        | "caml_bytes_unsafe_get"
        | "caml_string_get"
        | "caml_bytes_get" => {
            let rv = arg_rv(params, 0);
            let idx_i64 = arg_i64(params, 1);
            // SAFETY: `rv` is a live `String_tag` block.
            let bytes = or_raise_invalid_arg(unsafe { rv.string_bytes() });
            let Some(&b) = usize::try_from(idx_i64).ok().and_then(|u| bytes.get(u)) else {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds");
            };
            Some(
                RuntimeValue::from_i64_wrapping(i64::from(b))
                    .raw()
                    .cast_signed(),
            )
        }
        "caml_bytes_unsafe_set" | "caml_bytes_set" => {
            let rv = arg_rv(params, 0);
            let idx_i64 = arg_i64(params, 1);
            let [byte_val, ..] = arg_i64(params, 2).to_le_bytes();
            // SAFETY: `rv` is a mutable `String_tag` block.
            let slen = or_raise_invalid_arg(unsafe { rv.string_len() });
            let ptr = or_raise_invalid_arg(rv.as_block_ptr()).cast::<u8>();
            // SAFETY: `ptr` has `slen` payload bytes.
            let slice = unsafe { core::slice::from_raw_parts_mut(ptr, slen) };
            let Some(slot) = usize::try_from(idx_i64).ok().and_then(|u| slice.get_mut(u)) else {
                raise_named_with_rust_str("Invalid_argument", "index out of bounds");
            };
            *slot = byte_val;
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => dispatch_format_and_parse_prim(prim, params),
    }
}

/// Copies `len` bytes from `params[0][params[1]..]` into `params[2][params[3]..]`.
///
/// # Arguments
/// * `params` - `[src, src_pos, dst, dst_pos, len]`.
fn blit_bytes_slice(params: &[i64]) {
    let src_rv = arg_rv(params, 0);
    let src_pos = usize::try_from(arg_i64(params, 1).max(0)).unwrap_or(0);
    let dst_rv = arg_rv(params, 2);
    let dst_pos = usize::try_from(arg_i64(params, 3).max(0)).unwrap_or(0);
    let len = usize::try_from(arg_i64(params, 4).max(0)).unwrap_or(0);
    // SAFETY: Copying `src` slice to a temporary buffer to support overlapping `Bytes.blit`.
    let src_vec = or_raise_invalid_arg(unsafe { src_rv.string_bytes() })
        .get(src_pos..src_pos.saturating_add(len))
        .unwrap_or_default()
        .to_vec();
    // SAFETY: `dst_rv` is a mutable `String_tag` block.
    let dlen = or_raise_invalid_arg(unsafe { dst_rv.string_len() });
    let dptr = or_raise_invalid_arg(dst_rv.as_block_ptr()).cast::<u8>();
    // SAFETY: `dptr` has `dlen` payload bytes.
    let dst = unsafe { core::slice::from_raw_parts_mut(dptr, dlen) };
    if let Some(target) = dst.get_mut(dst_pos..dst_pos.saturating_add(src_vec.len())) {
        target.copy_from_slice(&src_vec);
    }
}

/// Dispatches integer/float formatting and string-parsing `caml_*` primitives.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_format_and_parse_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_format_int" | "caml_int64_format" | "caml_int32_format" | "caml_nativeint_format" => {
            // SAFETY: `params[0]` is a live `String_tag` format specification.
            let fmt_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let fmt_s = String::from_utf8_lossy(fmt_bytes);
            let (n, bit_width) = match prim {
                "caml_format_int" => (arg_i64(params, 1), 63_u32),
                "caml_int32_format" => (i64::from(read_custom_i32(arg_rv(params, 1))), 32_u32),
                _ => (read_custom_i64(arg_rv(params, 1)), 64_u32),
            };
            let formatted = crate::ffi::unix_ops::format_ocaml_int_spec(&fmt_s, n, bit_width);
            Some(alloc_young_str_bits(formatted.as_bytes()))
        }
        "caml_int_of_string"
        | "caml_int64_of_string"
        | "caml_int32_of_string"
        | "caml_nativeint_of_string" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let s_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let cleaned: String = String::from_utf8_lossy(s_bytes)
                .trim()
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let parsed = parse_signed_ocaml_int_str(&cleaned).unwrap_or_else(|| {
                raise_named_with_rust_str("Failure", "int_of_string");
            });
            match prim {
                "caml_int_of_string" => {
                    Some(RuntimeValue::from_i64_wrapping(parsed).raw().cast_signed())
                }
                "caml_int32_of_string" => {
                    let v32 = i32::try_from(parsed).unwrap_or_else(|_| {
                        raise_named_with_rust_str("Failure", "Int32.of_string");
                    });
                    Some(box_i32(v32))
                }
                "caml_int64_of_string" => Some(box_i64(parsed)),
                _ => Some(box_nativeint(parsed)),
            }
        }
        "caml_format_float" => {
            // SAFETY: `params[0]` is a live `String_tag` float format specification.
            let fmt_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let fmt_s = String::from_utf8_lossy(fmt_bytes);
            let s = crate::ffi::unix_ops::format_ocaml_float_spec(&fmt_s, arg_f64(params, 1));
            Some(alloc_young_str_bits(s.as_bytes()))
        }
        "caml_float_of_string" => {
            // SAFETY: `params[0]` is a live `String_tag` block.
            let s_bytes = or_raise_invalid_arg(unsafe { arg_rv(params, 0).string_bytes() });
            let cleaned: String = String::from_utf8_lossy(s_bytes)
                .trim()
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let Ok(v) = cleaned.parse::<f64>() else {
                raise_named_with_rust_str("Failure", "float_of_string");
            };
            Some(box_f64(v))
        }
        _ => None,
    }
}

/// Parses an OCaml decimal/hex/octal/binary integer string into `i64`.
///
/// # Arguments
/// * `cleaned` - Whitespace-trimmed, `_`-stripped string.
///
/// # Returns
/// `Some(i64)` on valid syntax, else `None`.
fn parse_signed_ocaml_int_str(cleaned: &str) -> Option<i64> {
    let (neg, rest) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned), |r| (true, r));
    let body = rest.strip_prefix('+').unwrap_or(rest);
    let (radix, digits) = match (body.get(..2), body.get(2..)) {
        (Some("0x" | "0X"), Some(d)) => (16, d),
        (Some("0o" | "0O"), Some(d)) => (8, d),
        (Some("0b" | "0B"), Some(d)) => (2, d),
        _ => (10, body),
    };
    let mag = u64::from_str_radix(digits, radix).ok()?;
    Some(if neg {
        0_i64.wrapping_sub(mag.cast_signed())
    } else {
        mag.cast_signed()
    })
}

/// Dispatches IEEE-754 transcendental/bitcast float primitives (`caml_*_float`, `caml_int64_*_float`).
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_float_math_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_int64_float_of_bits" => {
            let bits = read_custom_i64(arg_rv(params, 0)).cast_unsigned();
            Some(box_f64(f64::from_bits(bits)))
        }
        "caml_int64_bits_of_float" => Some(box_i64(arg_f64(params, 0).to_bits().cast_signed())),
        "caml_sqrt_float" => Some(box_f64(arg_f64(params, 0).sqrt())),
        "caml_exp_float" => Some(box_f64(arg_f64(params, 0).exp())),
        "caml_log_float" => Some(box_f64(arg_f64(params, 0).ln())),
        "caml_log10_float" => Some(box_f64(arg_f64(params, 0).log10())),
        "caml_expm1_float" => Some(box_f64(arg_f64(params, 0).exp_m1())),
        "caml_log1p_float" => Some(box_f64(arg_f64(params, 0).ln_1p())),
        "caml_cos_float" => Some(box_f64(arg_f64(params, 0).cos())),
        "caml_sin_float" => Some(box_f64(arg_f64(params, 0).sin())),
        "caml_tan_float" => Some(box_f64(arg_f64(params, 0).tan())),
        "caml_acos_float" => Some(box_f64(arg_f64(params, 0).acos())),
        "caml_asin_float" => Some(box_f64(arg_f64(params, 0).asin())),
        "caml_atan_float" => Some(box_f64(arg_f64(params, 0).atan())),
        "caml_cosh_float" => Some(box_f64(arg_f64(params, 0).cosh())),
        "caml_sinh_float" => Some(box_f64(arg_f64(params, 0).sinh())),
        "caml_tanh_float" => Some(box_f64(arg_f64(params, 0).tanh())),
        "caml_acosh_float" => Some(box_f64(arg_f64(params, 0).acosh())),
        "caml_asinh_float" => Some(box_f64(arg_f64(params, 0).asinh())),
        "caml_atanh_float" => Some(box_f64(arg_f64(params, 0).atanh())),
        "caml_ceil_float" => Some(box_f64(arg_f64(params, 0).ceil())),
        "caml_floor_float" => Some(box_f64(arg_f64(params, 0).floor())),
        "caml_round_float" => Some(box_f64(arg_f64(params, 0).round())),
        "caml_trunc_float" => Some(box_f64(arg_f64(params, 0).trunc())),
        "caml_cbrt_float" => Some(box_f64(arg_f64(params, 0).cbrt())),
        "caml_exp2_float" => Some(box_f64(arg_f64(params, 0).exp2())),
        "caml_log2_float" => Some(box_f64(arg_f64(params, 0).log2())),
        "caml_fma_float" => Some(box_f64(
            arg_f64(params, 0).mul_add(arg_f64(params, 1), arg_f64(params, 2)),
        )),
        "caml_power_float" => Some(box_f64(arg_f64(params, 0).powf(arg_f64(params, 1)))),
        "caml_atan2_float" => Some(box_f64(arg_f64(params, 0).atan2(arg_f64(params, 1)))),
        "caml_hypot_float" => Some(box_f64(arg_f64(params, 0).hypot(arg_f64(params, 1)))),
        "caml_copysign_float" => Some(box_f64(arg_f64(params, 0).copysign(arg_f64(params, 1)))),
        "caml_fmod_float" => Some(box_f64(arg_f64(params, 0) % arg_f64(params, 1))),
        "caml_ldexp_float" => {
            let exp = i32::try_from(arg_i64(params, 1)).unwrap_or(0);
            Some(box_f64(arg_f64(params, 0) * 2.0_f64.powi(exp)))
        }
        "caml_modf_float" => {
            let x = arg_f64(params, 0);
            let f_part = box_f64(x.fract()).cast_unsigned();
            let i_part = box_f64(x.trunc()).cast_unsigned();
            let pair =
                or_raise_invalid_arg(alloc_block_internal(2, 0, AllocTarget::YoungPreferred));
            // SAFETY: 2-word tuple `(fract, trunc)`.
            unsafe { write_block_words_unchecked(pair, &[f_part, i_part]) };
            Some(pair.raw().cast_signed())
        }
        _ => crate::ffi::numeric_prims::dispatch_extended_float_and_boxed_int_prim(prim, params),
    }
}

/// Queries whether descriptor or channel `ch_id` is attached to an interactive terminal (`isatty`).
///
/// # Arguments
/// * `ch_id` - Channel or file descriptor number.
///
/// # Returns
/// `true` if `ch_id` refers to a TTY.
#[must_use]
fn query_channel_isatty(ch_id: i64) -> bool {
    use std::io::IsTerminal as _;
    if let Some(Some(file_tty)) =
        with_channel_mut(ch_id, |ch| ch.file.as_ref().map(File::is_terminal))
    {
        return file_tty;
    }
    match ch_id {
        0 => std::io::stdin().is_terminal(),
        1 => std::io::stdout().is_terminal(),
        2 => std::io::stderr().is_terminal(),
        _ => {
            #[cfg(unix)]
            {
                i32::try_from(ch_id)
                    .ok()
                    .filter(|&fd_i32| (0..100).contains(&fd_i32))
                    // SAFETY: `libc::isatty` is thread-safe for any integer file descriptor.
                    .is_some_and(|fd_i32| unsafe { libc::isatty(fd_i32) } == 1)
            }
            #[cfg(not(unix))]
            {
                false
            }
        }
    }
}

/// Dispatches channel mode/buffering/isatty queries and `Marshal` primitives (`stdlib/{in_channel,out_channel,marshal}.ml`).
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_channel_attr_and_marshal_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_channel_descriptor" => {
            let arg_fd = arg_i64(params, 0);
            let raw_fd = with_channel_mut(arg_fd, |ch| ch.fd).unwrap_or(arg_fd);
            Some(RuntimeValue::from_i64_wrapping(raw_fd).raw().cast_signed())
        }
        "caml_ml_is_binary_mode" | "caml_ml_binary_mode" => {
            let is_bin = with_channel_mut(arg_i64(params, 0), |ch| {
                ch.translation == ChannelTranslationMode::Binary
            })
            .unwrap_or(true);
            Some(RuntimeValue::from_bool(is_bin).raw().cast_signed())
        }
        "caml_ml_set_buffered" => {
            let ch_id = arg_i64(params, 0);
            let want_buf = arg_i64(params, 1) != 0;
            if !want_buf && let Err(err) = flush_channel_by_id(ch_id) {
                raise_named_with_rust_str("Sys_error", &err.to_string());
            }
            let _ = with_channel_mut(ch_id, |ch| {
                ch.buffered = want_buf;
            });
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_ml_is_buffered" => {
            let is_buf = with_channel_mut(arg_i64(params, 0), |ch| ch.buffered).unwrap_or(true);
            Some(RuntimeValue::from_bool(is_buf).raw().cast_signed())
        }
        "caml_ml_isatty" | "caml_sys_isatty" => {
            let tty = query_channel_isatty(arg_i64(params, 0));
            Some(RuntimeValue::from_bool(tty).raw().cast_signed())
        }
        _ => try_dispatch_optional_marshal_prim(prim, params),
    }
}

/// Dispatches `Marshal` primitives (`stdlib/marshal.ml`) when the `Marshal` subsystem is enabled.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `params` - Raw `i64` parameter slice.
///
/// # Returns
/// `Some(result_bits)` when handled, or `None`.
pub(super) fn dispatch_marshal_only_prim(prim: &str, params: &[i64]) -> Option<i64> {
    match prim {
        "caml_output_value" => Some(marshal_output_value_to_channel(
            arg_rv(params, 0).raw().cast_signed(),
            arg_rv(params, 1).raw().cast_signed(),
            arg_rv(params, 2).raw().cast_signed(),
        )),
        "caml_input_value" => Some(marshal_input_value_from_channel(
            arg_rv(params, 0).raw().cast_signed(),
        )),
        "caml_output_value_to_bytes" | "caml_output_value_to_string" => {
            // SAFETY: Forwarding live OCaml `value` and `flags` list.
            Some(unsafe {
                crate::ffi::runtime_ops::caml_output_value_to_bytes(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        "caml_output_value_to_buffer" => {
            // SAFETY: Forwarding live `Bytes` slice and `value`/`flags`.
            Some(unsafe {
                crate::ffi::runtime_ops::caml_output_value_to_buffer(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                    arg_rv(params, 2).raw().cast_signed(),
                    arg_rv(params, 3).raw().cast_signed(),
                    arg_rv(params, 4).raw().cast_signed(),
                )
            })
        }
        "caml_input_value_from_bytes" | "caml_input_value_from_string" => {
            // SAFETY: Forwarding live `String_tag` buffer and tagged offset.
            Some(unsafe {
                crate::ffi::runtime_ops::caml_input_value_from_bytes(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        "caml_marshal_data_size" | "caml_marshal_string_data_size" => {
            // SAFETY: Forwarding live `String_tag` buffer and tagged offset.
            Some(unsafe {
                crate::ffi::runtime_ops::caml_marshal_data_size(
                    arg_rv(params, 0).raw().cast_signed(),
                    arg_rv(params, 1).raw().cast_signed(),
                )
            })
        }
        _ => None,
    }
}

/// Dispatches `caml_eventlog_pause` / `caml_eventlog_resume` when `Runtime_events` is enabled.
///
/// # Arguments
/// * `prim` - Primitive symbol name.
/// * `_params` - Unused parameter slice.
///
/// # Returns
/// `Some(Val_unit)` when handled, or `None`.
pub(super) fn dispatch_runtime_events_ctl_prim(prim: &str, _params: &[i64]) -> Option<i64> {
    match prim {
        "caml_eventlog_pause" => {
            // SAFETY: Safe on any attached mutator domain.
            let _ = unsafe { crate::ffi::runtime_ops::caml_runtime_events_pause() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_eventlog_resume" => {
            // SAFETY: Safe on any attached mutator domain.
            let _ = unsafe { crate::ffi::runtime_ops::caml_runtime_events_resume() };
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}
