// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room upstream-compatible `intext` `Marshal` serializer and `OSEC-2026-23`-hardened deserializer.
//!
//! Implements OCaml's standard `<caml/intext.h>` prefix/code wire encoding (`PREFIX_SMALL_*`, `CODE_*`)
//! and ASLR-safe `(MarshalCodeDigest, index_or_offset)` closure serialization while enforcing strict
//! header magic, object count, string/block length, and relative back-reference bounds prior to allocation.

use crate::compare::{CustomFixedLength, CustomOperations};
use crate::domain::AbiPtr64;
use crate::gc_major::MajorHeap;
use crate::ports::OsMemoryPort;
use crate::value::RuntimeValue;
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, Wosize};

/// Clean-room `<caml/intext.h>` serialization cursor and ASLR-safe code table.
///
pub mod intext;
pub use intext::{
    MarshalCodeDigest, caml_deserialize_block_1, caml_deserialize_block_2,
    caml_deserialize_block_4, caml_deserialize_block_8, caml_deserialize_block_float_8,
    caml_deserialize_error, caml_deserialize_float_4, caml_deserialize_float_8,
    caml_deserialize_sint_1, caml_deserialize_sint_2, caml_deserialize_sint_4,
    caml_deserialize_sint_8, caml_deserialize_uint_1, caml_deserialize_uint_2,
    caml_deserialize_uint_4, caml_deserialize_uint_8, caml_fresh_oo_id, caml_serialize_block_1,
    caml_serialize_block_2, caml_serialize_block_4, caml_serialize_block_8,
    caml_serialize_block_float_8, caml_serialize_float_4, caml_serialize_float_8,
    caml_serialize_int_1, caml_serialize_int_2, caml_serialize_int_4, caml_serialize_int_8,
    caml_set_oo_id, clear_code_ranges, compute_code_table_digest, fresh_oo_id,
    is_registered_code_pointer, lookup_custom_operations_by_id, register_code_pointer,
    register_code_range, register_code_table, register_custom_operations_table,
    resolve_code_pointer_to_digest_offset, resolve_digest_offset_to_code_pointer,
    unregister_code_pointer, unregister_code_table, unregister_custom_operations_by_id,
};

/// `OSEC-2026-23`-hardened iterative explicit-stack `Marshal` graph decoder.
mod decoder;
/// Sharing-aware prefix-compressed `intext` `Marshal` graph encoder.
mod encoder;
pub use decoder::unmarshal_from_slice;
pub use encoder::{marshal_to_buffer, marshal_to_vec};

/// Fixed 20-byte header size matching `Marshal.header_size` (`4`B magic + `16`B sizes).
pub const MARSHAL_HEADER_BYTES: usize = 20;

/// Standard 32-bit header magic (`0x8495_A6BE`: `magic` + four `u32` big-endian fields).
pub const MARSHAL_MAGIC_SMALL: u32 = 0x8495_A6BE;

/// Extended 64-bit header magic (`0x8495_A6BF`: `magic` + two `u64` big-endian fields).
pub const MARSHAL_MAGIC_BIG: u32 = 0x8495_A6BF;

/// Upper bound on serialized payload bytes accepted by `OSEC-2026-23` pre-flight validation (`256 MiB`).
pub const MAX_MARSHAL_DATA_BYTES: usize = 256 * 1024 * 1024;

/// Upper bound on distinct shared heap objects accepted in one frame (`16M` objects).
pub const MAX_MARSHAL_OBJECTS: usize = 16 * 1024 * 1024;

/// Upper bound on structured block `wosize` accepted during deserialization (`4M` words).
pub const MAX_MARSHAL_BLOCK_WOSIZE: usize = 4 * 1024 * 1024;

/// Standard `<caml/intext.h>` small block prefix (`0x80..=0xFF`: `tag = b & 0x0F`, `wosize = (b >> 4) & 0x07`).
pub const PREFIX_SMALL_BLOCK: u8 = 0x80;

/// Standard `<caml/intext.h>` small unsigned integer prefix (`0x40..=0x7F`: immediate `0..=63`).
pub const PREFIX_SMALL_INT: u8 = 0x40;

/// Standard `<caml/intext.h>` small string prefix (`0x20..=0x3F`: `String_tag` of length `b & 0x1F` in `0..=31`).
pub const PREFIX_SMALL_STRING: u8 = 0x20;

/// Standard `<caml/intext.h>` opcode for a signed 8-bit integer (`1`B payload).
pub const CODE_INT8: u8 = 0x00;

/// Standard `<caml/intext.h>` opcode for a big-endian signed 16-bit integer (`2`B payload).
pub const CODE_INT16: u8 = 0x01;

/// Standard `<caml/intext.h>` opcode for a big-endian signed 32-bit integer (`4`B payload).
pub const CODE_INT32: u8 = 0x02;

/// Standard `<caml/intext.h>` opcode for a big-endian signed 64-bit integer in 63-bit OCaml range (`8`B payload).
pub const CODE_INT64: u8 = 0x03;

/// Standard `<caml/intext.h>` opcode for a 1-byte relative shared-object back-reference offset.
pub const CODE_SHARED8: u8 = 0x04;

/// Standard `<caml/intext.h>` opcode for a big-endian 2-byte relative shared-object back-reference offset.
pub const CODE_SHARED16: u8 = 0x05;

/// Standard `<caml/intext.h>` opcode for a big-endian 4-byte relative shared-object back-reference offset.
pub const CODE_SHARED32: u8 = 0x06;

/// Standard `<caml/intext.h>` opcode for a 32-bit-length little-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY32_LITTLE: u8 = 0x07;

/// Standard `<caml/intext.h>` opcode for a 32-bit block header (`(wosize << 10) | tag`).
pub const CODE_BLOCK32: u8 = 0x08;

/// Standard `<caml/intext.h>` opcode for a 1-byte-length `String_tag` payload.
pub const CODE_STRING8: u8 = 0x09;

/// Standard `<caml/intext.h>` opcode for a big-endian 4-byte-length `String_tag` payload.
pub const CODE_STRING32: u8 = 0x0A;

/// Standard `<caml/intext.h>` opcode for a big-endian 8-byte IEEE-754 `Double_tag` float.
pub const CODE_DOUBLE_BIG: u8 = 0x0B;

/// Standard `<caml/intext.h>` opcode for a little-endian 8-byte IEEE-754 `Double_tag` float.
pub const CODE_DOUBLE_LITTLE: u8 = 0x0C;

/// Standard `<caml/intext.h>` opcode for an 8-bit-length big-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY8_BIG: u8 = 0x0D;

/// Standard `<caml/intext.h>` opcode for an 8-bit-length little-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY8_LITTLE: u8 = 0x0E;

/// Standard `<caml/intext.h>` opcode for a 32-bit-length big-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY32_BIG: u8 = 0x0F;

/// Standard `<caml/intext.h>` opcode for an ASLR-safe closure code pointer (`8`B index/offset + `16`B [`MarshalCodeDigest`]).
pub const CODE_CODEPOINTER: u8 = 0x10;

/// Standard `<caml/intext.h>` opcode for an interior `Infix_tag` (`249`) closure offset (`4`B word offset + enclosing closure).
pub const CODE_INFIXPOINTER: u8 = 0x11;

/// Standard `<caml/intext.h>` opcode for a legacy unprefixed variable-length `Custom_tag` block.
pub const CODE_CUSTOM: u8 = 0x12;

/// Standard `<caml/intext.h>` opcode for a 64-bit block header (`(wosize << 10) | tag`).
pub const CODE_BLOCK64: u8 = 0x13;

/// Standard `<caml/intext.h>` opcode for a big-endian 8-byte relative shared-object back-reference offset.
pub const CODE_SHARED64: u8 = 0x14;

/// Standard `<caml/intext.h>` opcode for a big-endian 8-byte-length `String_tag` payload.
pub const CODE_STRING64: u8 = 0x15;

/// Standard `<caml/intext.h>` opcode for a 64-bit-length big-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY64_BIG: u8 = 0x16;

/// Standard `<caml/intext.h>` opcode for a 64-bit-length little-endian `Double_array_tag` float array.
pub const CODE_DOUBLE_ARRAY64_LITTLE: u8 = 0x17;

/// Standard `<caml/intext.h>` opcode for a length-prefixed `Custom_tag` block (`id\0` + `4`B len32 + `8`B len64 + payload).
pub const CODE_CUSTOM_LEN: u8 = 0x18;

/// Standard `<caml/intext.h>` opcode for a fixed-length `Custom_tag` block (`id\0` + fixed payload bytes).
pub const CODE_CUSTOM_FIXED: u8 = 0x19;

/// Native-endian wire opcode for a boxed `Double_tag` float on little-endian hosts.
#[cfg(target_endian = "little")]
const CODE_DOUBLE_NATIVE: u8 = CODE_DOUBLE_LITTLE;
/// Native-endian wire opcode for a boxed `Double_tag` float on big-endian hosts.
#[cfg(target_endian = "big")]
const CODE_DOUBLE_NATIVE: u8 = CODE_DOUBLE_BIG;

/// Native-endian wire opcode for an 8-bit-length `Double_array_tag` on little-endian hosts.
#[cfg(target_endian = "little")]
const CODE_DOUBLE_ARRAY8_NATIVE: u8 = CODE_DOUBLE_ARRAY8_LITTLE;
/// Native-endian wire opcode for an 8-bit-length `Double_array_tag` on big-endian hosts.
#[cfg(target_endian = "big")]
const CODE_DOUBLE_ARRAY8_NATIVE: u8 = CODE_DOUBLE_ARRAY8_BIG;

/// Native-endian wire opcode for a 32-bit-length `Double_array_tag` on little-endian hosts.
#[cfg(target_endian = "little")]
const CODE_DOUBLE_ARRAY32_NATIVE: u8 = CODE_DOUBLE_ARRAY32_LITTLE;
/// Native-endian wire opcode for a 32-bit-length `Double_array_tag` on big-endian hosts.
#[cfg(target_endian = "big")]
const CODE_DOUBLE_ARRAY32_NATIVE: u8 = CODE_DOUBLE_ARRAY32_BIG;

/// Minimum signed 31-bit OCaml `int` under `Marshal.Compat_32`.
const COMPAT32_MIN_INT: i64 = -(1_i64 << 30);

/// Maximum signed 31-bit OCaml `int` under `Marshal.Compat_32`.
const COMPAT32_MAX_INT: i64 = (1_i64 << 30) - 1;

/// Maximum 22-bit `wosize` representable in `CODE_BLOCK32` / 32-bit targets under `Marshal.Compat_32`.
const COMPAT32_MAX_WOSIZE: u64 = (1_u64 << 22) - 1;

/// Fixed serialized byte-length descriptor for `_i` (`int32`: 4 bytes on 32/64-bit).
static INT32_FIXED_LEN: CustomFixedLength = CustomFixedLength {
    bsize_32: 4,
    bsize_64: 4,
};

/// Fixed serialized byte-length descriptor for `_j` (`int64`: 8 bytes on 32/64-bit).
static INT64_FIXED_LEN: CustomFixedLength = CustomFixedLength {
    bsize_32: 8,
    bsize_64: 8,
};

/// Fixed serialized byte-length descriptor for `_n` (`nativeint`: 4 bytes on 32-bit, 8 bytes on 64-bit).
static NATIVEINT_FIXED_LEN: CustomFixedLength = CustomFixedLength {
    bsize_32: 4,
    bsize_64: 8,
};

/// Reads the signed 32-bit integer payload from the low-order 32 bits of `Field(v, 1)` in a
/// 2-word `Custom_tag` (`"_i"`) block identically across little-endian and big-endian hosts.
///
/// # Arguments
/// * `block_field0_ptr` - Non-null pointer to `Field(v, 0)` of a live `int32` `Custom_tag` block.
///
/// # Returns
/// Extracted signed 32-bit integer payload.
///
/// # Safety
/// Caller must ensure `block_field0_ptr` points to field 0 of a readable `>= 2`-word `Custom_tag` block.
#[must_use]
pub(crate) const unsafe fn read_boxed_int32_payload(block_field0_ptr: *const u64) -> i32 {
    // SAFETY: Caller guarantees `block_field0_ptr.add(1)` is a readable 8-byte payload word.
    let word = unsafe { block_field0_ptr.add(1).read_unaligned() };
    let [b0, b1, b2, b3, ..] = word.to_le_bytes();
    i32::from_le_bytes([b0, b1, b2, b3])
}

/// Structural comparison hook for `_i` boxed `int32` custom blocks.
///
/// # Arguments
/// * `v1` - Raw OCaml `value` pointing to left `int32` block.
/// * `v2` - Raw OCaml `value` pointing to right `int32` block.
///
/// # Returns
/// `-1`, `0`, or `+1`.
///
/// # Safety
/// Caller must pass valid live 2-word `Custom_tag` `int32` blocks.
unsafe extern "C" fn custom_int32_compare(v1: i64, v2: i64) -> i32 {
    let p1 = AbiPtr64::<u64>::from_raw_u64(v1.cast_unsigned()).as_const_ptr();
    let p2 = AbiPtr64::<u64>::from_raw_u64(v2.cast_unsigned()).as_const_ptr();
    // SAFETY: Payload lives in the low-order 32 bits of `Field(v, 1)`.
    let a = unsafe { read_boxed_int32_payload(p1) };
    // SAFETY: Payload lives in the low-order 32 bits of `Field(v, 1)`.
    let b = unsafe { read_boxed_int32_payload(p2) };
    match a.cmp(&b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// Structural hash hook for `_i` boxed `int32` custom blocks.
///
/// # Arguments
/// * `v` - Raw OCaml `value` pointing to `int32` block.
///
/// # Returns
/// Signed integer hash word.
///
/// # Safety
/// Caller must pass a valid live 2-word `Custom_tag` `int32` block.
unsafe extern "C" fn custom_int32_hash(v: i64) -> i64 {
    let p = AbiPtr64::<u64>::from_raw_u64(v.cast_unsigned()).as_const_ptr();
    // SAFETY: Payload lives in the low-order 32 bits of `Field(v, 1)`.
    let n = unsafe { read_boxed_int32_payload(p) };
    i64::from(n)
}

/// Structural comparison hook for `_j` / `_n` 64-bit signed integer custom blocks.
///
/// # Arguments
/// * `v1` - Raw OCaml `value` pointing to left 64-bit integer custom block.
/// * `v2` - Raw OCaml `value` pointing to right 64-bit integer custom block.
///
/// # Returns
/// `-1`, `0`, or `+1`.
///
/// # Safety
/// Caller must pass valid live 2-word `Custom_tag` `int64`/`nativeint` blocks.
unsafe extern "C" fn custom_int64_compare(v1: i64, v2: i64) -> i32 {
    let p1 = AbiPtr64::<u64>::from_raw_u64(v1.cast_unsigned()).as_const_ptr();
    let p2 = AbiPtr64::<u64>::from_raw_u64(v2.cast_unsigned()).as_const_ptr();
    // SAFETY: Word 1 holds signed 64-bit integer payload.
    let a = unsafe { p1.add(1).cast::<i64>().read_unaligned() };
    // SAFETY: Word 1 holds signed 64-bit integer payload.
    let b = unsafe { p2.add(1).cast::<i64>().read_unaligned() };
    match a.cmp(&b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

/// Structural hash hook for `_j` / `_n` 64-bit signed integer custom blocks.
///
/// # Arguments
/// * `v` - Raw OCaml `value` pointing to 64-bit integer custom block.
///
/// # Returns
/// Folded signed hash word.
///
/// # Safety
/// Caller must pass a valid live 2-word `Custom_tag` `int64`/`nativeint` block.
unsafe extern "C" fn custom_int64_hash(v: i64) -> i64 {
    let p = AbiPtr64::<u64>::from_raw_u64(v.cast_unsigned()).as_const_ptr();
    // SAFETY: Word 1 holds signed 64-bit integer payload.
    let n = unsafe { p.add(1).cast::<u64>().read_unaligned() };
    let folded = n ^ (n >> 32);
    folded.cast_signed()
}

/// Canonical `custom_operations` vtable for boxed OCaml `int32` (`"_i"`).
#[cfg_attr(feature = "c-abi", unsafe(export_name = "olang_custom_int32_ops"))]
pub static INT32_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_i".as_ptr(),
    finalize: None,
    compare: Some(custom_int32_compare),
    hash: Some(custom_int32_hash),
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: &raw const INT32_FIXED_LEN,
};

/// Canonical `custom_operations` vtable for boxed OCaml `int64` (`"_j"`).
#[cfg_attr(feature = "c-abi", unsafe(export_name = "olang_custom_int64_ops"))]
pub static INT64_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_j".as_ptr(),
    finalize: None,
    compare: Some(custom_int64_compare),
    hash: Some(custom_int64_hash),
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: &raw const INT64_FIXED_LEN,
};

/// Canonical `custom_operations` vtable for boxed OCaml `nativeint` (`"_n"`).
#[cfg_attr(feature = "c-abi", unsafe(export_name = "olang_custom_nativeint_ops"))]
pub static NATIVEINT_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_n".as_ptr(),
    finalize: None,
    compare: Some(custom_int64_compare),
    hash: Some(custom_int64_hash),
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: &raw const NATIVEINT_FIXED_LEN,
};

/// Allocates a boxed `int32` (`Custom_tag = 255`, `"_i"`) in `heap`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `val` - Signed 32-bit integer.
///
/// # Returns
/// Allocated `int32` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on allocation failure.
pub fn alloc_boxed_int32<M: OsMemoryPort>(
    heap: &mut MajorHeap<M>,
    val: i32,
) -> OlangResult<RuntimeValue> {
    let two = Wosize::new(2)?;
    let ops_word = u64::try_from((&raw const INT32_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = heap.alloc_shr(two, BlockTag::Custom, ops_word, None)?;
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `blk` is a freshly allocated 2-word `Custom_tag` block; word 1 stores sign-extended `i32`.
    unsafe {
        ptr.add(1).write(i64::from(val).cast_unsigned());
    }
    Ok(blk)
}

/// Allocates a boxed `int64` (`Custom_tag = 255`, `"_j"`) in `heap`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `val` - Signed 64-bit integer.
///
/// # Returns
/// Allocated `int64` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on allocation failure.
pub fn alloc_boxed_int64<M: OsMemoryPort>(
    heap: &mut MajorHeap<M>,
    val: i64,
) -> OlangResult<RuntimeValue> {
    let two = Wosize::new(2)?;
    let ops_word = u64::try_from((&raw const INT64_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = heap.alloc_shr(two, BlockTag::Custom, ops_word, None)?;
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `blk` is a freshly allocated 2-word `Custom_tag` block; word 1 holds the `i64` payload.
    unsafe { ptr.add(1).write(val.cast_unsigned()) };
    Ok(blk)
}

/// Allocates a boxed `nativeint` (`Custom_tag = 255`, `"_n"`) in `heap`.
///
/// # Arguments
/// * `heap` - Target [`MajorHeap`].
/// * `val` - Signed 64-bit native word integer.
///
/// # Returns
/// Allocated `nativeint` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on allocation failure.
pub fn alloc_boxed_nativeint<M: OsMemoryPort>(
    heap: &mut MajorHeap<M>,
    val: i64,
) -> OlangResult<RuntimeValue> {
    let two = Wosize::new(2)?;
    let ops_word = u64::try_from((&raw const NATIVEINT_CUSTOM_OPS).addr()).unwrap_or(0);
    let blk = heap.alloc_shr(two, BlockTag::Custom, ops_word, None)?;
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `blk` is a freshly allocated 2-word `Custom_tag` block; word 1 holds the `i64` payload.
    unsafe { ptr.add(1).write(val.cast_unsigned()) };
    Ok(blk)
}

/// Graph sharing mode for [`MarshalOptions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarshalSharingMode {
    /// Default DAG/cycle sharing mode recording visited heap blocks (`CODE_SHARED*`).
    TrackSharing,
    /// `Marshal.No_sharing` tree-expansion mode omitting back-reference tables.
    NoSharing,
}

/// Closure code-pointer serialization policy for [`MarshalOptions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarshalClosureMode {
    /// Default mode rejecting `Closure_tag` / `Infix_tag` with `Invalid_argument`.
    ForbidClosures,
    /// `Marshal.Closures` mode serializing ASLR-safe code digest, index/offset, arity, and environment words.
    AllowClosures,
}

/// Target word-width compatibility check mode for [`MarshalOptions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarshalCompatMode {
    /// Default 64-bit mode accepting full 63-bit immediates and 54-bit `wosize`.
    Native64,
    /// `Marshal.Compat_32` mode verifying all immediates and block sizes fit 32-bit OCaml limits.
    Compat32,
}

/// Strongly typed `Marshal.extern_flags` configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarshalOptions {
    /// Sharing preservation vs `No_sharing`.
    pub sharing: MarshalSharingMode,
    /// Closure rejection vs `Closures`.
    pub closures: MarshalClosureMode,
    /// 64-bit vs `Compat_32` range checking.
    pub compat: MarshalCompatMode,
}

impl Default for MarshalOptions {
    /// Returns default `Marshal` options (`TrackSharing`, `ForbidClosures`, `Native64`).
    ///
    /// # Returns
    /// Default [`MarshalOptions`].
    fn default() -> Self {
        Self::new()
    }
}

impl MarshalOptions {
    /// Constructs default `Marshal` options (`[]` flag list).
    ///
    /// # Returns
    /// Default [`MarshalOptions`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sharing: MarshalSharingMode::TrackSharing,
            closures: MarshalClosureMode::ForbidClosures,
            compat: MarshalCompatMode::Native64,
        }
    }

    /// Decodes a slice of `Marshal.extern_flags` constructor ordinals (`0..=3`).
    ///
    /// - `0`: `No_sharing`
    /// - `1`: `Closures`
    /// - `2`: `Compat_32`
    /// - `3`: `Compression` (accepted as no-op compatibility flag, matching OCaml without zstd)
    ///
    /// # Arguments
    /// * `ordinals` - Slice of constructor tag ordinals.
    ///
    /// # Returns
    /// Parsed [`MarshalOptions`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if any ordinal is outside `0..=3`.
    pub fn from_flag_ordinals(ordinals: &[u8]) -> OlangResult<Self> {
        let mut opts = Self::new();
        for &ord in ordinals {
            match ord {
                0 => opts.sharing = MarshalSharingMode::NoSharing,
                1 => opts.closures = MarshalClosureMode::AllowClosures,
                2 => opts.compat = MarshalCompatMode::Compat32,
                3 => {}
                other => {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "marshal",
                        reason: format!("unknown Marshal.extern_flags ordinal {other}"),
                    });
                }
            }
        }
        Ok(opts)
    }
}

/// Validated 20-byte `Marshal` frame header (`OSEC-2026-23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarshalHeader {
    /// Validated magic (`MARSHAL_MAGIC_SMALL` or `MARSHAL_MAGIC_BIG`).
    pub magic: u32,
    /// Validated payload byte length following the 20-byte header.
    pub data_len: usize,
    /// Validated shared heap object count declared in the header.
    pub num_objects: usize,
    /// Validated 64-bit heap word count (`whsize`) estimate.
    pub whsize_words: usize,
}

/// Reads a big-endian `u16` from `buf[ofs..ofs+2]`.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `ofs` - Starting byte offset.
///
/// # Returns
/// Decoded `u16`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ofs` is out of bounds or fewer than 2 bytes remain.
fn read_be_u16(buf: &[u8], ofs: usize) -> OlangResult<u16> {
    let Some(&bytes) = buf.get(ofs..).and_then(<[u8]>::first_chunk::<2>) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("truncated u16 in Marshal frame (OSEC-2026-23)"),
        });
    };
    Ok(u16::from_be_bytes(bytes))
}

/// Reads a big-endian `u32` from `buf[ofs..ofs+4]`.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `ofs` - Starting byte offset.
///
/// # Returns
/// Decoded `u32`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ofs` is out of bounds or fewer than 4 bytes remain.
fn read_be_u32(buf: &[u8], ofs: usize) -> OlangResult<u32> {
    let Some(&bytes) = buf.get(ofs..).and_then(<[u8]>::first_chunk::<4>) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("truncated u32 in Marshal frame (OSEC-2026-23)"),
        });
    };
    Ok(u32::from_be_bytes(bytes))
}

/// Reads a big-endian `u64` from `buf[ofs..ofs+8]`.
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `ofs` - Starting byte offset.
///
/// # Returns
/// Decoded `u64`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ofs` is out of bounds or fewer than 8 bytes remain.
fn read_be_u64(buf: &[u8], ofs: usize) -> OlangResult<u64> {
    let Some(&bytes) = buf.get(ofs..).and_then(<[u8]>::first_chunk::<8>) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("truncated u64 in Marshal frame (OSEC-2026-23)"),
        });
    };
    Ok(u64::from_be_bytes(bytes))
}

/// Encodes a 20-byte big-endian `MARSHAL_MAGIC_SMALL` (`0x8495_A6BE`) header from 32-bit counts.
///
/// # Arguments
/// * `data_len` - 32-bit payload byte length.
/// * `num_objects` - 32-bit shared object count.
/// * `whsize_32` - 32-bit target word-size estimate.
/// * `whsize_64` - 64-bit target word-size estimate.
///
/// # Returns
/// 20-byte big-endian header array.
#[must_use]
pub const fn encode_small_header(
    data_len: u32,
    num_objects: u32,
    whsize_32: u32,
    whsize_64: u32,
) -> [u8; MARSHAL_HEADER_BYTES] {
    let [m0, m1, m2, m3] = MARSHAL_MAGIC_SMALL.to_be_bytes();
    let [d0, d1, d2, d3] = data_len.to_be_bytes();
    let [n0, n1, n2, n3] = num_objects.to_be_bytes();
    let [w0, w1, w2, w3] = whsize_32.to_be_bytes();
    let [x0, x1, x2, x3] = whsize_64.to_be_bytes();
    [
        m0, m1, m2, m3, d0, d1, d2, d3, n0, n1, n2, n3, w0, w1, w2, w3, x0, x1, x2, x3,
    ]
}

/// Encodes a 20-byte big-endian `MARSHAL_MAGIC_BIG` (`0x8495_A6BF`) header from 64-bit counts.
///
/// # Arguments
/// * `data_len` - 64-bit payload byte length.
/// * `num_objects` - 64-bit shared object count.
///
/// # Returns
/// 20-byte big-endian header array.
#[must_use]
pub const fn encode_big_header(data_len: u64, num_objects: u64) -> [u8; MARSHAL_HEADER_BYTES] {
    let [m0, m1, m2, m3] = MARSHAL_MAGIC_BIG.to_be_bytes();
    let [d0, d1, d2, d3, d4, d5, d6, d7] = data_len.to_be_bytes();
    let [n0, n1, n2, n3, n4, n5, n6, n7] = num_objects.to_be_bytes();
    [
        m0, m1, m2, m3, d0, d1, d2, d3, d4, d5, d6, d7, n0, n1, n2, n3, n4, n5, n6, n7,
    ]
}

/// Parses and validates a 20-byte `Marshal` header at `buf[ofs .. ofs + 20]` (`OSEC-2026-23`).
///
/// Verifies header bounds, magic number, maximum payload byte limit, maximum object count,
/// and object-count-vs-payload-byte feasibility (`num_objects <= data_len`) BEFORE
/// any object table or heap block is allocated.
///
/// # Arguments
/// * `buf` - Byte slice containing at least `ofs + 20` bytes.
/// * `ofs` - Starting header offset.
///
/// # Returns
/// Validated [`MarshalHeader`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on truncated slices, invalid magic, or overflowing counts.
pub fn parse_header(buf: &[u8], ofs: usize) -> OlangResult<MarshalHeader> {
    let hdr_end =
        ofs.checked_add(MARSHAL_HEADER_BYTES)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("header offset overflow (OSEC-2026-23)"),
            })?;
    if hdr_end > buf.len() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("truncated 20-byte Marshal header (OSEC-2026-23)"),
        });
    }
    let magic = read_be_u32(buf, ofs)?;
    let (data_len, num_objects, whsize_words) = match magic {
        MARSHAL_MAGIC_SMALL => {
            let dlen = usize::try_from(read_be_u32(buf, ofs.saturating_add(4))?).unwrap_or(0);
            let nobj = usize::try_from(read_be_u32(buf, ofs.saturating_add(8))?).unwrap_or(0);
            let wh64 = usize::try_from(read_be_u32(buf, ofs.saturating_add(16))?).unwrap_or(0);
            (dlen, nobj, wh64)
        }
        MARSHAL_MAGIC_BIG => {
            let raw_dlen = read_be_u64(buf, ofs.saturating_add(4))?;
            let raw_nobj = read_be_u64(buf, ofs.saturating_add(12))?;
            let dlen = usize::try_from(raw_dlen).unwrap_or(usize::MAX);
            let nobj = usize::try_from(raw_nobj).unwrap_or(usize::MAX);
            (dlen, nobj, nobj.saturating_mul(2))
        }
        bad => {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("invalid Marshal magic 0x{bad:08x} (OSEC-2026-23)"),
            });
        }
    };

    if data_len == 0 || data_len > MAX_MARSHAL_DATA_BYTES {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("invalid Marshal data_len {data_len} (OSEC-2026-23)"),
        });
    }
    // Every distinct serialized heap object occupies at least 1 wire byte (`PREFIX_SMALL_STRING` / `PREFIX_SMALL_BLOCK`),
    // so `num_objects > data_len` is provably impossible and rejected pre-allocation!
    if num_objects > MAX_MARSHAL_OBJECTS || num_objects > data_len {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal header num_objects {num_objects} exceeds bounds for data_len {data_len} (OSEC-2026-23)"
            ),
        });
    }
    Ok(MarshalHeader {
        magic,
        data_len,
        num_objects,
        whsize_words,
    })
}

/// Returns the validated payload byte length from the 20-byte header at `buf[ofs]` (`Marshal.data_size`).
///
/// # Arguments
/// * `buf` - Source buffer.
/// * `ofs` - Header start offset.
///
/// # Returns
/// Validated `data_len` in bytes.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if the header is truncated, malformed, or out-of-bounds.
pub fn marshal_data_size(buf: &[u8], ofs: usize) -> OlangResult<usize> {
    Ok(parse_header(buf, ofs)?.data_len)
}
