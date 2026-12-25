// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D `<caml/intext.h>` custom serializer hooks, ASLR-safe code-digest closure tables, and block codecs.

use olang_error::{OlangError, OlangResult};
use olang_rt::compare::{CustomFixedLength, CustomOperations};
use olang_rt::gc_major::MajorHeap;
use olang_rt::marshal::{
    CODE_BLOCK32, CODE_BLOCK64, CODE_INT8, CODE_INT16, CODE_INT32, CODE_INT64, CODE_STRING8,
    CODE_STRING32, CODE_STRING64, MARSHAL_HEADER_BYTES, MARSHAL_MAGIC_SMALL,
    MAX_MARSHAL_BLOCK_WOSIZE, MarshalClosureMode, MarshalCodeDigest, MarshalCompatMode,
    MarshalHeader, MarshalOptions, MarshalSharingMode, PREFIX_SMALL_BLOCK, PREFIX_SMALL_INT,
    PREFIX_SMALL_STRING, caml_deserialize_block_1, caml_deserialize_block_2,
    caml_deserialize_block_4, caml_deserialize_block_8, caml_deserialize_block_float_8,
    caml_deserialize_error, caml_deserialize_float_4, caml_deserialize_float_8,
    caml_deserialize_sint_1, caml_deserialize_sint_2, caml_deserialize_sint_4,
    caml_deserialize_sint_8, caml_deserialize_uint_1, caml_deserialize_uint_2,
    caml_deserialize_uint_4, caml_deserialize_uint_8, caml_fresh_oo_id, caml_serialize_block_1,
    caml_serialize_block_2, caml_serialize_block_4, caml_serialize_block_8,
    caml_serialize_block_float_8, caml_serialize_float_4, caml_serialize_float_8,
    caml_serialize_int_1, caml_serialize_int_2, caml_serialize_int_4, caml_serialize_int_8,
    caml_set_oo_id, clear_code_ranges, compute_code_table_digest, encode_big_header,
    encode_small_header, fresh_oo_id, is_registered_code_pointer, marshal_data_size,
    marshal_to_vec, parse_header, register_code_pointer, register_code_range, register_code_table,
    resolve_code_pointer_to_digest_offset, resolve_digest_offset_to_code_pointer,
    unmarshal_from_slice, unregister_code_pointer, unregister_code_table,
};
use olang_rt::ports::HostMemoryPort;
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};
use std::collections::hash_map::DefaultHasher;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::ptr;

///
/// # Arguments
/// * `val` - Value reference to clone.
///
/// # Returns
/// Cloned `T` instance.
pub(super) fn exercise_clone<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Returns `Ok(())` when `cond` holds, or [`OlangError::RuntimeFault`] with `msg`.
///
/// # Arguments
/// * `cond` - Assertion predicate.
/// * `msg` - Failure diagnostic context.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `!cond`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "phase2d_marshal_intext_test",
            reason: msg.to_owned(),
        })
    }
}

/// Wraps a raw `intext` payload into a 20-byte `MARSHAL_MAGIC_SMALL` frame.
///
/// # Arguments
/// * `num_objects` - Declared distinct heap object count.
/// * `payload` - Encoded `intext` payload bytes.
///
/// # Returns
/// Complete 20-byte header + payload frame.
pub(super) fn make_small_frame(num_objects: u32, payload: &[u8]) -> Vec<u8> {
    let dlen = u32::try_from(payload.len()).unwrap_or(0);
    let hdr = encode_small_header(dlen, num_objects, 0, 0);
    let mut out = Vec::with_capacity(MARSHAL_HEADER_BYTES.saturating_add(payload.len()));
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    out
}

/// Wraps a raw `intext` payload into a 20-byte `MARSHAL_MAGIC_BIG` frame.
///
/// # Arguments
/// * `num_objects` - Declared distinct heap object count.
/// * `payload` - Encoded `intext` payload bytes.
///
/// # Returns
/// Complete 20-byte big-magic header + payload frame.
pub(super) fn make_big_frame(num_objects: u64, payload: &[u8]) -> Vec<u8> {
    let dlen = u64::try_from(payload.len()).unwrap_or(0);
    let hdr = encode_big_header(dlen, num_objects);
    let mut out = Vec::with_capacity(MARSHAL_HEADER_BYTES.saturating_add(payload.len()));
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    out
}

/// Fixed byte-length descriptor for the 8-byte user custom test block (`"_p2d_fix"`).
pub(super) static P2D_FIXED_DESC: CustomFixedLength = CustomFixedLength {
    bsize_32: 8,
    bsize_64: 8,
};

/// Invalid negative fixed byte-length descriptor (`"_p2d_negfix"`) for `OSEC-2026-23` rejection testing.
pub(super) static P2D_NEG_FIXED_DESC: CustomFixedLength = CustomFixedLength {
    bsize_32: -4,
    bsize_64: -8,
};

/// Serializes an 8-byte `u64` custom payload at `Field(v, 1)`.
///
/// # Arguments
/// * `v` - Raw OCaml `Custom_tag` block value.
/// * `bsize_32` - Out-pointer for 32-bit byte size.
/// * `bsize_64` - Out-pointer for 64-bit byte size.
///
/// # Safety
/// Caller must pass a live `Custom_tag` block with at least 1 payload word.
pub(super) unsafe extern "C" fn p2d_fixed_serialize(
    v: i64,
    bsize_32: *mut u64,
    bsize_64: *mut u64,
) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v.cast_unsigned()).unwrap_or(0));
    // SAFETY: Reading word 1 and writing 8-byte custom payload + out sizes.
    unsafe {
        let word = base.add(1).read();
        caml_serialize_int_8(word.cast_signed());
        *bsize_32 = 8;
        *bsize_64 = 8;
    }
}

/// Deserializes an 8-byte `u64` custom payload into `dst`.
///
/// # Arguments
/// * `dst` - Writable payload pointer (`>= 8` bytes).
///
/// # Returns
/// `8`.
///
/// # Safety
/// `dst` must point to at least 8 writable bytes.
pub(super) unsafe extern "C" fn p2d_fixed_deserialize(dst: *mut c_void) -> u64 {
    let word = caml_deserialize_uint_8();
    // SAFETY: Writing 8-byte `u64` into pre-allocated scratch buffer.
    unsafe { dst.cast::<u64>().write_unaligned(word) };
    8
}

/// Buggy fixed-length serializer emitting 4 bytes when `fixed_length.bsize_64 == 8`.
///
/// # Arguments
/// * `_v` - Unused custom block value.
/// * `bsize_32` - Out-pointer for 32-bit byte size.
/// * `bsize_64` - Out-pointer for 64-bit byte size.
///
/// # Safety
/// Out-pointers must be valid.
pub(super) unsafe extern "C" fn p2d_mismatch_fixed_serialize(
    _v: i64,
    bsize_32: *mut u64,
    bsize_64: *mut u64,
) {
    caml_serialize_int_4(123);
    // SAFETY: Writing out sizes.
    unsafe {
        *bsize_32 = 8;
        *bsize_64 = 8;
    }
}

///Static user `CustomOperations` with `fixed_length` (`"_p2d_fix"`).
pub(super) static P2D_FIXED_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_fix".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_fixed_serialize),
    deserialize: Some(p2d_fixed_deserialize),
    compare_ext: None,
    fixed_length: &raw const P2D_FIXED_DESC,
};

/// Static user `CustomOperations` whose serializer mismatches `fixed_length` (`"_p2d_badfix"`).
pub(super) static P2D_BAD_FIXED_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_badfix".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_mismatch_fixed_serialize),
    deserialize: Some(p2d_fixed_deserialize),
    compare_ext: None,
    fixed_length: &raw const P2D_FIXED_DESC,
};

/// Static user `CustomOperations` with negative `fixed_length` (`"_p2d_negfix"`).
pub(super) static P2D_NEG_FIXED_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_negfix".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_fixed_serialize),
    deserialize: Some(p2d_fixed_deserialize),
    compare_ext: None,
    fixed_length: &raw const P2D_NEG_FIXED_DESC,
};

/// Rich `<caml/intext.h>` payload exercising every `caml_serialize_*` and `caml_deserialize_*` helper.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct P2dVarCustomPayload {
    /// Signed 8-bit integer.
    pub(super) s1: i8,
    /// Unsigned 8-bit integer.
    pub(super) u1: u8,
    /// Signed 16-bit integer.
    pub(super) s2: i16,
    /// Unsigned 16-bit integer.
    pub(super) u2: u16,
    /// Signed 32-bit integer.
    pub(super) s4: i32,
    /// Unsigned 32-bit integer.
    pub(super) u4: u32,
    /// Signed 64-bit integer.
    pub(super) s8: i64,
    /// Unsigned 64-bit integer.
    pub(super) u8_word: u64,
    /// 32-bit float.
    pub(super) f4: f32,
    /// 64-bit double.
    pub(super) f8: f64,
    /// 1-byte block array.
    pub(super) b1: [u8; 2],
    /// 2-byte block array.
    pub(super) b2: [u16; 2],
    /// 4-byte block array.
    pub(super) b4: [u32; 2],
    /// 8-byte block array.
    pub(super) b8: [u64; 2],
    /// 8-byte double block array.
    pub(super) bf8: [f64; 2],
}

/// Serializes [`P2dVarCustomPayload`] using all 11 `caml_serialize_*` entrypoints.
///
/// # Arguments
/// * `v` - Raw OCaml `Custom_tag` block value.
/// * `bsize_32` - Out-pointer for 32-bit in-memory byte size.
/// * `bsize_64` - Out-pointer for 64-bit in-memory byte size.
///
/// # Safety
/// Caller passes a live `Custom_tag` block storing [`P2dVarCustomPayload`] at `Field(v, 1)`.
pub(super) unsafe extern "C" fn p2d_var_serialize(v: i64, bsize_32: *mut u64, bsize_64: *mut u64) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(v, 1)` holds `P2dVarCustomPayload`.
    let p = unsafe { &*base.add(1).cast::<P2dVarCustomPayload>() };
    caml_serialize_int_1(i32::from(p.s1));
    caml_serialize_int_1(i32::from(p.u1));
    caml_serialize_int_2(i32::from(p.s2));
    caml_serialize_int_2(i32::from(p.u2));
    caml_serialize_int_4(p.s4);
    caml_serialize_int_4(p.u4.cast_signed());
    caml_serialize_int_8(p.s8);
    caml_serialize_int_8(p.u8_word.cast_signed());
    caml_serialize_float_4(p.f4);
    caml_serialize_float_8(p.f8);
    // SAFETY: Passing valid array pointers and lengths, plus null/0 no-op guards.
    unsafe {
        caml_serialize_block_1(ptr::null(), 4);
        caml_serialize_block_1(p.b1.as_ptr().cast::<c_void>(), 0);
        caml_serialize_block_1(p.b1.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_2(p.b2.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_4(p.b4.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_8(p.b8.as_ptr().cast::<c_void>(), 2);
        caml_serialize_block_float_8(p.bf8.as_ptr().cast::<c_void>(), 2);
    }
    let sz = u64::try_from(size_of::<P2dVarCustomPayload>()).unwrap_or(0);
    // SAFETY: Writing out sizes.
    unsafe {
        *bsize_32 = sz;
        *bsize_64 = sz;
    }
}

/// Deserializes [`P2dVarCustomPayload`] using all 15 `caml_deserialize_*` entrypoints.
///
/// # Arguments
/// * `dst` - Writable destination buffer.
///
/// # Returns
/// `size_of::<P2dVarCustomPayload>()` as `u64`.
///
/// # Safety
/// `dst` must point to `size_of::<P2dVarCustomPayload>()` writable bytes.
pub(super) unsafe extern "C" fn p2d_var_deserialize(dst: *mut c_void) -> u64 {
    let s1 = i8::try_from(caml_deserialize_sint_1()).unwrap_or(0);
    let u1 = u8::try_from(caml_deserialize_uint_1()).unwrap_or(0);
    let s2 = i16::try_from(caml_deserialize_sint_2()).unwrap_or(0);
    let u2 = u16::try_from(caml_deserialize_uint_2()).unwrap_or(0);
    let s4 = caml_deserialize_sint_4();
    let u4 = caml_deserialize_uint_4();
    let s8 = caml_deserialize_sint_8();
    let u8_word = caml_deserialize_uint_8();
    let f4 = caml_deserialize_float_4();
    let f8 = caml_deserialize_float_8();
    let mut b1 = [0_u8; 2];
    let mut b2 = [0_u16; 2];
    let mut b4 = [0_u32; 2];
    let mut b8 = [0_u64; 2];
    let mut bf8 = [0.0_f64; 2];
    // SAFETY: Reading fixed slices into stack arrays, plus null/0 no-op guards.
    unsafe {
        caml_deserialize_block_1(ptr::null_mut(), 4);
        caml_deserialize_block_1(b1.as_mut_ptr().cast::<c_void>(), 0);
        caml_deserialize_block_1(b1.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_2(b2.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_4(b4.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_8(b8.as_mut_ptr().cast::<c_void>(), 2);
        caml_deserialize_block_float_8(bf8.as_mut_ptr().cast::<c_void>(), 2);
        dst.cast::<P2dVarCustomPayload>()
            .write(P2dVarCustomPayload {
                s1,
                u1,
                s2,
                u2,
                s4,
                u4,
                s8,
                u8_word,
                f4,
                f8,
                b1,
                b2,
                b4,
                b8,
                bf8,
            });
    }
    u64::try_from(size_of::<P2dVarCustomPayload>()).unwrap_or(0)
}

/// Static variable-length `CustomOperations` (`"_p2d_var"`).
pub(super) static P2D_VAR_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_var".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_var_serialize),
    deserialize: Some(p2d_var_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Fault-injecting custom `serialize` hook reading `(bsize_32, bsize_64)` from payload words 1 & 2.
///
/// # Arguments
/// * `v` - Raw custom block value.
/// * `bsize_32` - Out-pointer for 32-bit size.
/// * `bsize_64` - Out-pointer for 64-bit size.
///
/// # Safety
/// `v` must have 2 `u64` payload words.
pub(super) unsafe extern "C" fn p2d_fault_serialize(
    v: i64,
    bsize_32: *mut u64,
    bsize_64: *mut u64,
) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v.cast_unsigned()).unwrap_or(0));
    // SAFETY: Reading words 1 and 2 and writing out sizes.
    unsafe {
        *bsize_32 = base.add(1).read();
        *bsize_64 = base.add(2).read();
    }
    caml_serialize_int_1(1);
}

/// Fault-injecting custom `deserialize` hook exercising EOF, `caml_deserialize_error`, and oversized return.
///
/// # Arguments
/// * `_dst` - Unused destination buffer.
///
/// # Returns
/// Reported byte size (`8` or `u64::MAX` on mode `4`).
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
pub(super) unsafe extern "C" fn p2d_fault_deserialize(_dst: *mut c_void) -> u64 {
    let mode = caml_deserialize_uint_1();
    if mode == 1 {
        let _ = caml_deserialize_uint_4();
        let _ = caml_deserialize_uint_4();
        return 8;
    }
    if mode == 2 {
        let mut buf = [0_u8; 4];
        // SAFETY: `buf` has 4 writable bytes; reading twice triggers block EOF twice.
        unsafe {
            caml_deserialize_block_1(buf.as_mut_ptr().cast::<c_void>(), 4);
            caml_deserialize_block_1(buf.as_mut_ptr().cast::<c_void>(), 4);
        }
        return 8;
    }
    if mode == 3 {
        // SAFETY: Exercising both null and non-null `caml_deserialize_error` messages inside active hook.
        unsafe {
            caml_deserialize_error(ptr::null());
            caml_deserialize_error(c"secondary error".as_ptr());
        }
        return 8;
    }
    if mode == 5 {
        // SAFETY: Exercising non-null `caml_deserialize_error` as first error.
        unsafe { caml_deserialize_error(c"primary custom error".as_ptr()) };
        return 8;
    }
    u64::MAX
}

/// Static fault-injection `CustomOperations` (`"_p2d_flt"`).
pub(super) static P2D_FAULT_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_flt".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_fault_serialize),
    deserialize: Some(p2d_fault_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` lacking `deserialize` (`"_p2d_nodeser"`).
pub(super) static P2D_NO_DESER_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_nodeser".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(p2d_fixed_serialize),
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` lacking `serialize` (`"_p2d_noser"`).
pub(super) static P2D_NO_SER_OPS: CustomOperations = CustomOperations {
    identifier: c"_p2d_noser".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` with null `identifier`.
pub(super) static P2D_NULL_ID_OPS: CustomOperations = CustomOperations {
    identifier: ptr::null(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Verifies [`MarshalCodeDigest`], [`MarshalOptions`], [`MarshalHeader`], and `Oo.id` traits and invariants.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn digest_options_headers_and_oo_id_traits() -> OlangResult<()> {
    let d_empty = compute_code_table_digest("", 0);
    let d_unit_a = compute_code_table_digest("Stdlib__List", 12);
    let d_unit_a_dup = MarshalCodeDigest::new(*d_unit_a.as_bytes());
    let d_unit_b = compute_code_table_digest("Stdlib__Array", 12);
    let cloned = exercise_clone(&d_unit_a);
    let mut hasher = DefaultHasher::new();
    cloned.hash(&mut hasher);
    let _ = hasher.finish();
    check(
        d_empty != d_unit_a
            && d_unit_a == d_unit_a_dup
            && d_unit_a != d_unit_b
            && (d_unit_a < d_unit_b || d_unit_b < d_unit_a)
            && d_unit_a.cmp(&d_unit_a_dup) == core::cmp::Ordering::Equal
            && !format!("{d_unit_a:?}").is_empty()
            && MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE.as_bytes().len()
                == MarshalCodeDigest::BYTE_LEN,
        "MarshalCodeDigest traits and determinism",
    )?;

    let o_def = MarshalOptions::default();
    let o_clone = exercise_clone(&o_def);
    let o_parsed = MarshalOptions::from_flag_ordinals(&[0, 1, 2, 3])?;
    check(
        o_def == o_clone
            && o_parsed.sharing == MarshalSharingMode::NoSharing
            && o_parsed.closures == MarshalClosureMode::AllowClosures
            && o_parsed.compat == MarshalCompatMode::Compat32
            && !format!("{o_parsed:?}").is_empty()
            && MarshalOptions::from_flag_ordinals(&[4]).is_err(),
        "MarshalOptions traits and ordinals",
    )?;

    let small_hdr_bytes = encode_small_header(4, 1, 3, 5);
    let parsed_small: MarshalHeader = parse_header(&small_hdr_bytes, 0)?;
    let parsed_clone = exercise_clone(&parsed_small);
    check(
        parsed_small == parsed_clone
            && parsed_small.magic == MARSHAL_MAGIC_SMALL
            && parsed_small.data_len == 4
            && parsed_small.num_objects == 1
            && parsed_small.whsize_words == 5
            && marshal_data_size(&small_hdr_bytes, 0)? == 4
            && !format!("{parsed_small:?}").is_empty(),
        "encode_small_header and MarshalHeader traits",
    )?;

    let mut heap = MajorHeap::new(HostMemoryPort);
    let id_a = fresh_oo_id();
    let id_b = caml_fresh_oo_id(1);
    let obj_2 = heap.alloc_shr(Wosize::new(2)?, BlockTag::Object, 1, None)?;
    let obj_1 = heap.alloc_shr(Wosize::new(1)?, BlockTag::Object, 1, None)?;
    // SAFETY: Exercising `caml_set_oo_id` on immediate, 1-word block, and 2-word `Object_tag` block.
    unsafe {
        obj_2.as_block_ptr()?.add(1).write(1);
        let r_imm = caml_set_oo_id(1);
        let r_short = caml_set_oo_id(obj_1.raw().cast_signed());
        let r_ok = caml_set_oo_id(obj_2.raw().cast_signed());
        check(
            id_a > 0
                && id_b != 1
                && r_imm == 1
                && r_short == obj_1.raw().cast_signed()
                && r_ok == obj_2.raw().cast_signed()
                && obj_2.read_field(1)?.raw() != 1,
            "Oo.id minting and caml_set_oo_id guards",
        )
    }
}

/// Verifies cross-ASLR-base closure and multi-closure/`Infix_tag` round-trips with zero raw virtual addresses on wire.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn aslr_safe_code_digest_closures_and_infix_relocation() -> OlangResult<()> {
    let unit_digest = compute_code_table_digest("Phase2D__Closures", 3);
    let proc_a_fn0: u64 = 0x1000_0100;
    let proc_a_fn1: u64 = 0x1000_0200;
    let rebased_entry0: u64 = 0x7F00_4000_0100;
    let rebased_entry1: u64 = 0x7F00_4000_0200;

    register_code_table(unit_digest, &[proc_a_fn0, proc_a_fn1, 0]);
    check(
        resolve_code_pointer_to_digest_offset(0).is_none()
            && resolve_code_pointer_to_digest_offset(0xDEAD_BEEF_9999).is_none()
            && resolve_code_pointer_to_digest_offset(proc_a_fn0) == Some((unit_digest, 0))
            && resolve_code_pointer_to_digest_offset(proc_a_fn1) == Some((unit_digest, 1))
            && is_registered_code_pointer(proc_a_fn0)
            && resolve_digest_offset_to_code_pointer(unit_digest, 0) == Some(proc_a_fn0)
            && resolve_digest_offset_to_code_pointer(unit_digest, 2).is_none()
            && resolve_digest_offset_to_code_pointer(unit_digest, 99).is_none(),
        "code table lookup and zero/oob guards",
    )?;

    let mut heap_a = MajorHeap::new(HostMemoryPort);
    let cl_opts = MarshalOptions {
        sharing: MarshalSharingMode::TrackSharing,
        closures: MarshalClosureMode::AllowClosures,
        compat: MarshalCompatMode::Native64,
    };
    let wire_bytes = build_and_marshal_aslr_closures(&mut heap_a, proc_a_fn0, proc_a_fn1, cl_opts)?;

    // Verify ZERO raw virtual addresses from Process A appear anywhere in `wire_bytes`!
    for raw_bytes in [
        proc_a_fn0.to_be_bytes(),
        proc_a_fn0.to_le_bytes(),
        proc_a_fn1.to_be_bytes(),
        proc_a_fn1.to_le_bytes(),
    ] {
        let leaked = wire_bytes.windows(8).any(|w| w == raw_bytes);
        check(!leaked, "no raw virtual addresses emitted to wire")?;
    }
    let has_digest = wire_bytes
        .windows(MarshalCodeDigest::BYTE_LEN)
        .any(|w| w == unit_digest.as_bytes());
    check(has_digest, "MarshalCodeDigest present on wire")?;

    // Unregister Process A table: decoding MUST fail until Process B registers at new ASLR base!
    let mut heap_b = MajorHeap::new(HostMemoryPort);
    check(
        unregister_code_table(unit_digest)
            && !unregister_code_table(unit_digest)
            && unmarshal_from_slice(&wire_bytes, 0, &mut heap_b).is_err(),
        "unregistered code table rejected before Process B registration",
    )?;

    // Register Process B table at ASLR base `0x7F00_4000_0000` and decode `wire_bytes`:
    register_code_table(unit_digest, &[rebased_entry0, rebased_entry1, 0]);
    let decoded = unmarshal_from_slice(&wire_bytes, 0, &mut heap_b)?;
    // SAFETY: Inspecting reconstructed closures in `heap_b`.
    unsafe {
        let dec_single = decoded.read_field(0)?;
        let dec_infix = decoded.read_field(1)?;
        let dec_multi = decoded.read_field(2)?;
        check(
            dec_single.as_block_ptr()?.read() == rebased_entry0
                && dec_single.read_field(2)?.to_int63()?.raw() == 777
                && dec_multi.as_block_ptr()?.read() == rebased_entry0
                && dec_infix.as_block_ptr()?.read() == rebased_entry1
                && dec_infix.resolve_enclosing_closure()? == dec_multi
                && dec_multi.read_field(5)? == dec_infix,
            "closures relocated cleanly to Process B ASLR base",
        )?;
    }
    let _ = unregister_code_table(unit_digest);
    verify_code_range_and_dynamic_slot_relocation(cl_opts)
}

/// Allocates and serializes a 3-tuple `(single_closure, infix_closure, multi_closure)` at Process A's ASLR base.
///
/// # Arguments
/// * `heap_a` - Source [`MajorHeap`] representing Process A.
/// * `fn0` - Primary closure entry address in Process A.
/// * `fn1` - Embedded `Infix_tag` closure entry address in Process A.
/// * `cl_opts` - Closure-enabled [`MarshalOptions`].
///
/// # Returns
/// Serialized `intext` frame bytes.
///
/// # Errors
/// Returns [`OlangError`] on allocation or serialization failure.
pub(super) fn build_and_marshal_aslr_closures(
    heap_a: &mut MajorHeap<HostMemoryPort>,
    fn0: u64,
    fn1: u64,
    cl_opts: MarshalOptions,
) -> OlangResult<Vec<u8>> {
    // SAFETY: Constructing single-entry and cyclic multi-entry `Closure_tag` + `Infix_tag` blocks in `heap_a`.
    unsafe {
        let single_cl = heap_a.alloc_shr(Wosize::new(3)?, BlockTag::Closure, 1, None)?;
        let sp = single_cl.as_block_ptr()?;
        sp.write(fn0);
        sp.add(1).write((((2_u64 << 32) | 1_u64) << 1) | 1_u64);
        sp.add(2).write(RuntimeValue::from_i64_wrapping(777).raw());

        let packed_multi = (((5_u64 << 32) | 1_u64) << 1) | 1_u64;
        let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        let multi_cl = heap_a.alloc_shr(Wosize::new(6)?, BlockTag::Closure, 1, None)?;
        let mp = multi_cl.as_block_ptr()?;
        mp.write(fn0);
        mp.add(1).write(packed_multi);
        mp.add(2).write(infix_hdr);
        mp.add(3).write(fn1);
        mp.add(4).write(packed_multi);
        let infix_rv = RuntimeValue::from_block_ptr(mp.add(3))?;
        mp.add(5).write(infix_rv.raw());

        let root = heap_a.alloc_shr(Wosize::new(3)?, BlockTag::Structured(0), 1, None)?;
        let rp = root.as_block_ptr()?;
        rp.write(single_cl.raw());
        rp.add(1).write(infix_rv.raw());
        rp.add(2).write(multi_cl.raw());
        marshal_to_vec(root, cl_opts)
    }
}

/// Exercises ASLR-relocatable [`register_code_range`] segments and [`MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE`] edges.
///
/// # Arguments
/// * `cl_opts` - Closure-enabled [`MarshalOptions`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_code_range_and_dynamic_slot_relocation(
    cl_opts: MarshalOptions,
) -> OlangResult<()> {
    clear_code_ranges();
    register_code_pointer(0);
    register_code_range(0, 0x100);
    register_code_range(0x200, 0x100);
    register_code_range(0x2200_0000, 0x2200_0100);
    register_code_range(0x3300_0000, 0x3300_1000);
    let range_digest = compute_code_table_digest("__olang_code_range__", 0x1000);
    check(
        resolve_digest_offset_to_code_pointer(range_digest, 0x2000).is_none()
            && resolve_digest_offset_to_code_pointer(
                compute_code_table_digest("Unknown__Unit", 1),
                0,
            )
            .is_none()
            && resolve_digest_offset_to_code_pointer(
                MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE,
                999_999,
            )
            .is_none(),
        "range oob, unknown digest, and dynamic slot oob",
    )?;

    let mut heap = MajorHeap::new(HostMemoryPort);
    // SAFETY: Building a closure targeting range `[0x3300_0000, 0x3300_1000)` + dynamic closure `0x4400_0080`.
    let (range_wire, dyn_wire) = unsafe {
        let rcl = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 1, None)?;
        rcl.as_block_ptr()?.write(0x3300_0450);
        rcl.as_block_ptr()?.add(1).write(3);
        let rw = marshal_to_vec(rcl, cl_opts)?;

        clear_code_ranges();
        let dcl = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 1, None)?;
        dcl.as_block_ptr()?.write(0x4400_0080);
        // `packed_env_start = 99 > wosize = 2` exercises fallback to `env_start = 2`:
        dcl.as_block_ptr()?
            .add(1)
            .write((((99_u64 << 32) | 1_u64) << 1) | 1_u64);
        register_code_pointer(0x4400_0080);
        register_code_pointer(0x4400_0080);
        let dw = marshal_to_vec(dcl, cl_opts)?;
        (rw, dw)
    };

    check(
        unmarshal_from_slice(&range_wire, 0, &mut heap).is_err(),
        "cleared code range rejected",
    )?;
    register_code_range(0x5500_0000, 0x5500_0100);
    register_code_range(0x7700_0000_0000, 0x7700_0000_1000);
    let reloc_cl = unmarshal_from_slice(&range_wire, 0, &mut heap)?;
    // SAFETY: Reading word 0 of relocated range closure.
    check(
        unsafe { reloc_cl.as_block_ptr()?.read() } == 0x7700_0000_0450,
        "code range relocated across ASLR bases",
    )?;
    clear_code_ranges();

    // Dynamic slot unregister -> reject -> range re-authorize -> accept:
    check(
        unregister_code_pointer(0x4400_0080)
            && !unregister_code_pointer(0x4400_0080)
            && unmarshal_from_slice(&dyn_wire, 0, &mut heap).is_err(),
        "unregistered dynamic slot rejected",
    )?;
    register_code_range(0x1100_0000, 0x1100_0100);
    register_code_range(0x9900_0000, 0x9900_0100);
    register_code_range(0x4400_0000, 0x4400_0100);
    check(
        unmarshal_from_slice(&dyn_wire, 0, &mut heap).is_ok(),
        "range re-authorizes dynamic slot",
    )?;
    clear_code_ranges();
    Ok(())
}

/// Exercises all `PREFIX_SMALL_*`, `CODE_INT8/16/32/64`, `CODE_STRING8/32/64`, `CODE_BLOCK32`, and `Object_tag` formats.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn intext_integers_strings_atoms_blocks_and_objects() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    let opts = MarshalOptions::default();

    // Every integer tier: `PREFIX_SMALL_INT`, `CODE_INT8`, `CODE_INT16`, `CODE_INT32`, `CODE_INT64`:
    let int_cases: &[(i64, u8)] = &[
        (0, PREFIX_SMALL_INT),
        (63, PREFIX_SMALL_INT | 63),
        (-1, CODE_INT8),
        (-128, CODE_INT8),
        (64, CODE_INT8),
        (127, CODE_INT8),
        (-129, CODE_INT16),
        (32_000, CODE_INT16),
        (100_000, CODE_INT32),
        (-100_000, CODE_INT32),
        (1_i64 << 40, CODE_INT64),
        (OcamlInt63::MIN, CODE_INT64),
        (OcamlInt63::MAX, CODE_INT64),
    ];
    for &(val, expected_first_byte) in int_cases {
        let rv = RuntimeValue::from_i64_wrapping(val);
        // SAFETY: `rv` is an immediate.
        let bytes = unsafe { marshal_to_vec(rv, opts)? };
        check(
            bytes.get(MARSHAL_HEADER_BYTES).copied() == Some(expected_first_byte),
            "integer opcode tier",
        )?;
        let dec = unmarshal_from_slice(&bytes, 0, &mut heap)?;
        check(dec.to_int63()?.raw() == val, "integer roundtrip")?;
    }

    // Strings: `PREFIX_SMALL_STRING` (0 & 12B), `CODE_STRING8` (80B), `CODE_STRING32` (300B), and synthetic `CODE_STRING64`:
    let s0 = heap.alloc_string(b"")?;
    let s12 = heap.alloc_string(b"hello-intext")?;
    let vec80 = vec![b'a'; 80];
    let s80 = heap.alloc_string(&vec80)?;
    let vec300 = vec![b'z'; 300];
    let s300 = heap.alloc_string(&vec300)?;
    // SAFETY: Live strings in `heap`.
    unsafe {
        let b0 = marshal_to_vec(s0, opts)?;
        let b12 = marshal_to_vec(s12, opts)?;
        let b80 = marshal_to_vec(s80, opts)?;
        let b300 = marshal_to_vec(s300, opts)?;
        check(
            b0.get(MARSHAL_HEADER_BYTES).copied() == Some(PREFIX_SMALL_STRING)
                && b12.get(MARSHAL_HEADER_BYTES).copied() == Some(PREFIX_SMALL_STRING | 0x0C)
                && b80.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_STRING8)
                && b300.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_STRING32)
                && unmarshal_from_slice(&b0, 0, &mut heap)?.string_bytes()? == b""
                && unmarshal_from_slice(&b80, 0, &mut heap)?.string_bytes()? == vec80.as_slice()
                && unmarshal_from_slice(&b300, 0, &mut heap)?.string_bytes()? == vec300.as_slice(),
            "string tiers roundtrip",
        )?;
    }
    let mut s64_payload = vec![CODE_STRING64];
    s64_payload.extend_from_slice(&5_u64.to_be_bytes());
    s64_payload.extend_from_slice(b"str64");
    let s64_dec = unmarshal_from_slice(&make_big_frame(1, &s64_payload), 0, &mut heap)?;
    // SAFETY: `s64_dec` is a freshly allocated `String_tag`.
    check(
        unsafe { s64_dec.string_bytes()? } == b"str64",
        "CODE_STRING64 decode",
    )?;

    verify_atoms_blocks_and_objects(&mut heap, opts)
}

/// Verifies `PREFIX_SMALL_BLOCK`, `CODE_BLOCK32`, `CODE_BLOCK64`, `Forward_tag`, and `Object_tag` round-trips.
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`].
/// * `opts` - Default [`MarshalOptions`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_atoms_blocks_and_objects(
    heap: &mut MajorHeap<HostMemoryPort>,
    opts: MarshalOptions,
) -> OlangResult<()> {
    let atom_small = RuntimeValue::atom(BlockTag::Structured(7));
    let atom_big_tag = RuntimeValue::atom(BlockTag::Structured(42));
    let blk_hi_tag = heap.alloc_shr(
        Wosize::new(2)?,
        BlockTag::Structured(25),
        RuntimeValue::from_i64_wrapping(9).raw(),
        None,
    )?;
    let blk_wide = heap.alloc_shr(
        Wosize::new(9)?,
        BlockTag::Structured(1),
        RuntimeValue::from_i64_wrapping(4).raw(),
        None,
    )?;
    let fwd = heap.alloc_shr(Wosize::new(1)?, BlockTag::Forward, blk_hi_tag.raw(), None)?;
    let obj = heap.alloc_shr(
        Wosize::new(3)?,
        BlockTag::Object,
        RuntimeValue::from_i64_wrapping(10).raw(),
        None,
    )?;
    // SAFETY: Live blocks in `heap`.
    unsafe {
        obj.as_block_ptr()?
            .add(1)
            .write(RuntimeValue::from_i64_wrapping(55).raw());
        let a_sm = marshal_to_vec(atom_small, opts)?;
        let a_bg = marshal_to_vec(atom_big_tag, opts)?;
        let b_hi = marshal_to_vec(fwd, opts)?;
        let b_wd = marshal_to_vec(blk_wide, opts)?;
        let b_ob = marshal_to_vec(obj, opts)?;
        check(
            a_sm.get(MARSHAL_HEADER_BYTES).copied() == Some(PREFIX_SMALL_BLOCK | 7)
                && a_bg.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_BLOCK32)
                && b_hi.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_BLOCK32)
                && b_wd.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_BLOCK32)
                && unmarshal_from_slice(&a_sm, 0, heap)?.read_header()?.tag
                    == BlockTag::Structured(7)
                && unmarshal_from_slice(&a_bg, 0, heap)?.read_header()?.tag
                    == BlockTag::Structured(42)
                && unmarshal_from_slice(&b_hi, 0, heap)?.read_header()?.tag
                    == BlockTag::Structured(25)
                && unmarshal_from_slice(&b_wd, 0, heap)?
                    .read_header()?
                    .wosize_words
                    == 9,
            "atoms and CODE_BLOCK32 blocks",
        )?;
        let dec_obj = unmarshal_from_slice(&b_ob, 0, heap)?;
        check(
            dec_obj.read_field(0)?.to_int63()?.raw() == 10
                && dec_obj.read_field(1)?.to_int63()?.raw() != 55
                && dec_obj.read_field(2)?.to_int63()?.raw() == 10,
            "Object_tag refreshes Field(1) Oo.id and preserves other fields",
        )?;

        // `CODE_BLOCK64`: `wosize = MAX_MARSHAL_BLOCK_WOSIZE (4_194_304 > COMPAT32_MAX_WOSIZE)` encoder + decoder:
        let max_wo = u64::try_from(MAX_MARSHAL_BLOCK_WOSIZE).unwrap_or(0);
        let huge_blk = heap.alloc_shr(
            Wosize::new(max_wo)?,
            BlockTag::Structured(3),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        let huge_wire = marshal_to_vec(huge_blk, opts)?;
        check(
            huge_wire.get(MARSHAL_HEADER_BYTES).copied() == Some(CODE_BLOCK64),
            "CODE_BLOCK64 emitted for 4M-word block",
        )?;
        let mut dst_heap = MajorHeap::new(HostMemoryPort);
        let huge_dec = unmarshal_from_slice(&huge_wire, 0, &mut dst_heap)?;
        check(
            huge_dec.read_header()?.wosize_words == max_wo
                && huge_dec.read_header()?.tag == BlockTag::Structured(3),
            "CODE_BLOCK64 4M-word roundtrip",
        )?;
    }

    // Synthetic `CODE_BLOCK64` zero-word atom (`wosize == 0, tag = 19`):
    let mut atom64 = vec![CODE_BLOCK64];
    atom64.extend_from_slice(&19_u64.to_be_bytes());
    let dec_atom64 = unmarshal_from_slice(&make_small_frame(0, &atom64), 0, heap)?;
    // SAFETY: `dec_atom64` is a static atom.
    check(
        unsafe { dec_atom64.read_header()? }.tag == BlockTag::Structured(19),
        "CODE_BLOCK64 zero-word atom",
    )
}
