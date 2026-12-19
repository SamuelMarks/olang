// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room upstream-compatible `intext` `Marshal` serializer and `OSEC-2026-23`-hardened deserializer.
//!
//! Implements OCaml's standard `<caml/intext.h>` prefix/code wire encoding (`PREFIX_SMALL_*`, `CODE_*`)
//! and ASLR-safe `(MarshalCodeDigest, index_or_offset)` closure serialization while enforcing strict
//! header magic, object count, string/block length, and relative back-reference bounds prior to allocation.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::compare::{CustomFixedLength, CustomOperations};
use crate::domain::AbiPtr64;
use crate::gc_major::MajorHeap;
use crate::ports::OsMemoryPort;
use crate::value::{
    CLOSURE_TAG_BYTE, CONT_TAG_BYTE, DecodedHeader, OBJECT_TAG_BYTE, RuntimeValue,
    compute_string_layout,
};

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
    // SAFETY: Payload starts at `Field(v, 1)`.
    let a = unsafe { p1.add(1).cast::<i32>().read_unaligned() };
    // SAFETY: Payload starts at `Field(v, 1)`.
    let b = unsafe { p2.add(1).cast::<i32>().read_unaligned() };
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
    // SAFETY: Payload starts at `Field(v, 1)`.
    let n = unsafe { p.add(1).cast::<i32>().read_unaligned() };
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(export_name = "olang_custom_int32_ops")
)]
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(export_name = "olang_custom_int64_ops")
)]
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
#[cfg_attr(
    not(all(target_arch = "wasm32", target_os = "unknown")),
    unsafe(export_name = "olang_custom_nativeint_ops")
)]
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
    // SAFETY: `blk` is a freshly allocated 2-word `Custom_tag` block; word 1 holds the 4-byte `i32` payload.
    unsafe {
        ptr.add(1).write(0);
        ptr.add(1).cast::<i32>().write_unaligned(val);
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

/// Mutable encoder state accumulating payload bytes, object table indices, and word-size accounting.
struct EncoderState {
    /// Marshaling configuration flags.
    options: MarshalOptions,
    /// Encoded payload bytes (excluding the 20-byte prefix header).
    payload: Vec<u8>,
    /// Map from visited block raw address to sequential 0-based object index.
    seen_blocks: BTreeMap<u64, u32>,
    /// Total distinct heap blocks recorded in the frame.
    num_objects: u32,
    /// Cumulative 64-bit heap words (`wosize + 1`) across serialized objects.
    whsize_64: u64,
}

impl EncoderState {
    /// Registers a heap block in the sharing table (or increments object count under `NoSharing`).
    ///
    /// # Arguments
    /// * `blk_raw` - Raw block address.
    /// * `wosize_words` - Block word size for `whsize_64` accounting.
    ///
    /// # Returns
    /// `Some(rel_ofs)` if `blk_raw` was already serialized under `TrackSharing`, or `None` for first visit.
    fn check_or_record_object(&mut self, blk_raw: u64, wosize_words: u64) -> Option<u32> {
        if self.options.sharing == MarshalSharingMode::TrackSharing
            && let Some(&prev_idx) = self.seen_blocks.get(&blk_raw)
        {
            return Some(self.num_objects.saturating_sub(prev_idx));
        }
        let idx = self.num_objects;
        self.num_objects = self.num_objects.saturating_add(1);
        self.whsize_64 = self
            .whsize_64
            .saturating_add(wosize_words.saturating_add(1));
        if self.options.sharing == MarshalSharingMode::TrackSharing {
            self.seen_blocks.insert(blk_raw, idx);
        }
        None
    }
}

/// Encodes a signed 63-bit OCaml immediate using upstream `PREFIX_SMALL_INT` or `CODE_INT8/16/32/64`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `imm` - Signed 63-bit OCaml immediate integer.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `Compat_32` is active and `imm` overflows 31-bit signed range.
fn encode_immediate(enc: &mut EncoderState, imm: i64) -> OlangResult<()> {
    if enc.options.compat == MarshalCompatMode::Compat32
        && !(COMPAT32_MIN_INT..=COMPAT32_MAX_INT).contains(&imm)
    {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("Marshal.Compat_32: immediate {imm} overflows 31-bit int"),
        });
    }
    if (0..=63).contains(&imm) {
        let low = u8::try_from(imm).unwrap_or(0);
        enc.payload.push(PREFIX_SMALL_INT | low);
    } else if let Ok(v8) = i8::try_from(imm) {
        enc.payload.push(CODE_INT8);
        enc.payload.push(v8.cast_unsigned());
    } else if let Ok(v16) = i16::try_from(imm) {
        enc.payload.push(CODE_INT16);
        enc.payload.extend_from_slice(&v16.to_be_bytes());
    } else if let Ok(v32) = i32::try_from(imm) {
        enc.payload.push(CODE_INT32);
        enc.payload.extend_from_slice(&v32.to_be_bytes());
    } else {
        enc.payload.push(CODE_INT64);
        enc.payload.extend_from_slice(&imm.to_be_bytes());
    }
    Ok(())
}

/// Emits a relative shared-object back-reference using `CODE_SHARED8`, `CODE_SHARED16`, or `CODE_SHARED32`.
///
/// # Arguments
/// * `payload` - Output wire byte buffer.
/// * `rel_ofs` - Positive relative object distance (`1..=num_objects`).
fn emit_shared_backref(payload: &mut Vec<u8>, rel_ofs: u32) {
    if let Ok(r8) = u8::try_from(rel_ofs) {
        payload.push(CODE_SHARED8);
        payload.push(r8);
    } else if let Ok(r16) = u16::try_from(rel_ofs) {
        payload.push(CODE_SHARED16);
        payload.extend_from_slice(&r16.to_be_bytes());
    } else {
        payload.push(CODE_SHARED32);
        payload.extend_from_slice(&rel_ofs.to_be_bytes());
    }
}

/// Emits a block header using `PREFIX_SMALL_BLOCK`, `CODE_BLOCK32`, or `CODE_BLOCK64`.
///
/// # Arguments
/// * `payload` - Output wire byte buffer.
/// * `wosize_words` - Block payload word count (`0` for atoms).
/// * `tag_byte` - 8-bit OCaml block tag.
fn emit_block_header(payload: &mut Vec<u8>, wosize_words: u64, tag_byte: u8) {
    if tag_byte < 16 && wosize_words <= 7 {
        let w8 = u8::try_from(wosize_words).unwrap_or(0);
        payload.push(PREFIX_SMALL_BLOCK | (w8 << 4) | tag_byte);
    } else if wosize_words <= COMPAT32_MAX_WOSIZE {
        let w32 = u32::try_from(wosize_words).unwrap_or(0);
        let hdr32 = (w32 << 10) | u32::from(tag_byte);
        payload.push(CODE_BLOCK32);
        payload.extend_from_slice(&hdr32.to_be_bytes());
    } else {
        let hdr64 = (wosize_words << 10) | u64::from(tag_byte);
        payload.push(CODE_BLOCK64);
        payload.extend_from_slice(&hdr64.to_be_bytes());
    }
}

/// Emits a `String_tag` byte slice using `PREFIX_SMALL_STRING`, `CODE_STRING8`, or `CODE_STRING32`.
///
/// # Arguments
/// * `payload` - Output wire byte buffer.
/// * `bytes` - Raw string content bytes.
fn encode_string_payload(payload: &mut Vec<u8>, bytes: &[u8]) {
    if bytes.len() <= 31 {
        let low = u8::try_from(bytes.len()).unwrap_or(0);
        payload.push(PREFIX_SMALL_STRING | low);
    } else if let Ok(len8) = u8::try_from(bytes.len()) {
        payload.push(CODE_STRING8);
        payload.push(len8);
    } else {
        let len32 = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        payload.push(CODE_STRING32);
        payload.extend_from_slice(&len32.to_be_bytes());
    }
    payload.extend_from_slice(bytes);
}

/// Emits an unboxed `Double_array_tag` (`254`) block in native IEEE-754 endianness (`CODE_DOUBLE_ARRAY8/32_*`).
///
/// # Arguments
/// * `payload` - Output wire byte buffer.
/// * `blk` - Live `Double_array_tag` [`RuntimeValue`].
/// * `wosize_words` - Number of 64-bit `f64` elements (`>= 1`).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if reading any float element fails.
///
/// # Safety
/// Caller must ensure `blk` is a live `Double_array_tag` block with `wosize_words` elements.
unsafe fn encode_double_array_block(
    payload: &mut Vec<u8>,
    blk: RuntimeValue,
    wosize_words: u64,
) -> OlangResult<()> {
    if let Ok(n8) = u8::try_from(wosize_words) {
        payload.push(CODE_DOUBLE_ARRAY8_NATIVE);
        payload.push(n8);
    } else {
        let n32 = u32::try_from(wosize_words).unwrap_or(u32::MAX);
        payload.push(CODE_DOUBLE_ARRAY32_NATIVE);
        payload.extend_from_slice(&n32.to_be_bytes());
    }
    let len = usize::try_from(wosize_words).unwrap_or(0);
    let mut idx = 0_usize;
    while idx < len {
        // SAFETY: `idx < len` on live `Double_array_tag` block `blk`.
        let d = unsafe { blk.read_double_field(idx)? };
        payload.extend_from_slice(&d.to_bits().to_ne_bytes());
        idx = idx.saturating_add(1);
    }
    Ok(())
}

/// Encodes a user-registered `CustomOperations` block using `CODE_CUSTOM_FIXED` or `CODE_CUSTOM_LEN`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Custom_tag` [`RuntimeValue`].
/// * `ops` - Non-null `*const CustomOperations` vtable pointer.
/// * `id_bytes` - Custom identifier bytes (without trailing NUL).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on missing `serialize` hook, oversized identifier/payload,
/// `Compat_32` overflow, or `fixed_length` byte-count mismatch.
///
/// # Safety
/// Caller must ensure `blk` is a live `Custom_tag` block matching `ops` and `ops` has a valid NUL-terminated identifier.
unsafe fn encode_user_custom_block(
    enc: &mut EncoderState,
    blk: RuntimeValue,
    ops: *const CustomOperations,
    id_bytes: &[u8],
) -> OlangResult<()> {
    // SAFETY: `ops` was verified non-null by caller.
    let Some(ser_fn) = (unsafe { (*ops).serialize }) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal: unsupported custom block '{}'",
                String::from_utf8_lossy(id_bytes)
            ),
        });
    };
    if u16::try_from(id_bytes.len()).is_err() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: custom identifier exceeds 65535 bytes"),
        });
    }
    // SAFETY: `ops` is a live `CustomOperations` table with valid NUL-terminated `identifier`.
    unsafe { register_custom_operations_table(ops) };
    // SAFETY: `blk` is a live `Custom_tag` block matching `ops`.
    let (custom_bytes, bsize_32, bsize_64) =
        unsafe { intext::run_custom_serialize_hook(ser_fn, blk.raw().cast_signed()) };
    if enc.options.compat == MarshalCompatMode::Compat32 && bsize_32 > u64::from(u32::MAX) {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("Marshal.Compat_32: custom bsize_32 {bsize_32} overflows 32 bits"),
        });
    }
    let max_bytes_u64 = u64::try_from(MAX_MARSHAL_DATA_BYTES).unwrap_or(0);
    let wire_u64 = u64::try_from(custom_bytes.len()).unwrap_or(u64::MAX);
    if bsize_64.max(wire_u64) > max_bytes_u64 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: custom block exceeds MAX_MARSHAL_DATA_BYTES"),
        });
    }
    // SAFETY: `ops` was verified non-null.
    let fixed_ptr = unsafe { (*ops).fixed_length };
    if fixed_ptr.is_null() {
        let wire_len_u32 = u32::try_from(custom_bytes.len()).unwrap_or(0);
        enc.payload.push(CODE_CUSTOM_LEN);
        enc.payload.extend_from_slice(id_bytes);
        enc.payload.push(0);
        enc.payload.extend_from_slice(&wire_len_u32.to_be_bytes());
        enc.payload.extend_from_slice(&wire_u64.to_be_bytes());
    } else {
        // SAFETY: `fixed_ptr` is non-null.
        let fixed_b64 = unsafe { (*fixed_ptr).bsize_64 };
        if usize::try_from(fixed_b64) != Ok(custom_bytes.len()) {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("Marshal: custom serialize length mismatches fixed_length"),
            });
        }
        enc.payload.push(CODE_CUSTOM_FIXED);
        enc.payload.extend_from_slice(id_bytes);
        enc.payload.push(0);
    }
    enc.payload.extend_from_slice(&custom_bytes);
    Ok(())
}

/// Encodes a single `Custom_tag` (`255`) block (`_i`, `_j`, `_n`, or user `CustomOperations`) into `enc`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ops` or `identifier` is null, `Compat_32` overflows, or serializer is absent.
///
/// # Safety
/// Caller must ensure `blk` is a live `Custom_tag` block with a valid `CustomOperations` pointer.
unsafe fn encode_custom_block(enc: &mut EncoderState, blk: RuntimeValue) -> OlangResult<()> {
    let ptr = blk.as_block_ptr()?;
    // SAFETY: Word 0 of `Custom_tag` holds `*const CustomOperations`.
    let ops = AbiPtr64::<CustomOperations>::from_raw_u64(unsafe { ptr.read() }).as_const_ptr();
    if ops.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: Custom_tag block has null custom_operations"),
        });
    }
    // SAFETY: `ops` is non-null.
    let id_ptr = unsafe { (*ops).identifier };
    if id_ptr.is_null() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: custom_operations has null identifier"),
        });
    }
    // SAFETY: `id_ptr` is a valid NUL-terminated C identifier string.
    let id_bytes = unsafe { CStr::from_ptr(id_ptr).to_bytes() };
    match id_bytes {
        b"_i" => {
            // SAFETY: `_i` stores a 4-byte `i32` at `Field(blk, 1)`.
            let v = unsafe { ptr.add(1).cast::<i32>().read_unaligned() };
            enc.payload.push(CODE_CUSTOM_FIXED);
            enc.payload.extend_from_slice(b"_i\0");
            enc.payload.extend_from_slice(&v.to_be_bytes());
        }
        b"_j" => {
            // SAFETY: `_j` stores an 8-byte `i64` at `Field(blk, 1)`.
            let v = unsafe { ptr.add(1).cast::<i64>().read_unaligned() };
            enc.payload.push(CODE_CUSTOM_FIXED);
            enc.payload.extend_from_slice(b"_j\0");
            enc.payload.extend_from_slice(&v.to_be_bytes());
        }
        b"_n" => {
            // SAFETY: `_n` stores a signed 64-bit native integer at `Field(blk, 1)`.
            let v = unsafe { ptr.add(1).cast::<i64>().read_unaligned() };
            if enc.options.compat == MarshalCompatMode::Compat32 && i32::try_from(v).is_err() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!("Marshal.Compat_32: nativeint {v} overflows 32 bits"),
                });
            }
            enc.payload.push(CODE_CUSTOM_FIXED);
            enc.payload.extend_from_slice(b"_n\0");
            if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v) {
                let v32 = i32::try_from(v).unwrap_or(0);
                enc.payload.push(1);
                enc.payload.extend_from_slice(&v32.to_be_bytes());
            } else {
                enc.payload.push(2);
                enc.payload.extend_from_slice(&v.to_be_bytes());
            }
        }
        other => {
            // SAFETY: `blk` and `ops` were validated above.
            unsafe { encode_user_custom_block(enc, blk, ops, other)? };
        }
    }
    Ok(())
}

/// Emits an ASLR-safe `CODE_CODEPOINTER` token (`8`B deterministic index/offset + `16`B [`MarshalCodeDigest`]).
///
/// Automatically registers `code_addr` in [`MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE`] if not yet
/// present in an explicit unit table or code range, ensuring zero raw virtual addresses hit the wire.
///
/// # Arguments
/// * `payload` - Output wire byte buffer.
/// * `code_addr` - Non-zero runtime function entry address.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `code_addr == 0`.
fn emit_code_pointer(payload: &mut Vec<u8>, code_addr: u64) -> OlangResult<()> {
    if code_addr == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: Closure_tag / Infix_tag has null code pointer"),
        });
    }
    let (digest, ofs) = resolve_code_pointer_to_digest_offset(code_addr).unwrap_or_else(|| {
        register_code_pointer(code_addr);
        resolve_code_pointer_to_digest_offset(code_addr)
            .unwrap_or((MarshalCodeDigest::DEFAULT_DYNAMIC_TABLE, 0))
    });
    payload.push(CODE_CODEPOINTER);
    payload.extend_from_slice(&ofs.to_be_bytes());
    payload.extend_from_slice(digest.as_bytes());
    Ok(())
}

/// Encodes a `Closure_tag` (`247`) block (single-entry or multi-entry with embedded `Infix_tag` headers)
/// using `CODE_BLOCK32/64` + ASLR-safe `CODE_CODEPOINTER` tokens.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Closure_tag` [`RuntimeValue`].
/// * `wosize_words` - Header word size of `blk`.
/// * `work` - Preorder DFS stack receiving captured environment fields.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if closures are forbidden, `wosize_words < 2`, or any code/arity word is zero.
///
/// # Safety
/// Caller must ensure `blk` is a live `Closure_tag` block with `wosize_words` payload words.
unsafe fn encode_closure_block(
    enc: &mut EncoderState,
    blk: RuntimeValue,
    wosize_words: u64,
    work: &mut Vec<RuntimeValue>,
) -> OlangResult<()> {
    if enc.options.closures == MarshalClosureMode::ForbidClosures {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: functional value (Closures flag not set)"),
        });
    }
    if wosize_words < 2 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: malformed Closure_tag wosize < 2"),
        });
    }
    let wosize_usize = usize::try_from(wosize_words).unwrap_or(2);
    let ptr = blk.as_block_ptr()?;
    // SAFETY: `wosize_words >= 2` verified above.
    let code_word = unsafe { ptr.read() };
    // SAFETY: `wosize_words >= 2` verified above.
    let arity_word = unsafe { ptr.add(1).read() };
    if code_word == 0 || arity_word == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: Closure_tag block has zero code or arity word"),
        });
    }
    emit_block_header(&mut enc.payload, wosize_words, CLOSURE_TAG_BYTE);
    emit_code_pointer(&mut enc.payload, code_word)?;
    enc.payload.extend_from_slice(&arity_word.to_be_bytes());

    let raw_info = arity_word >> 1;
    let packed_env_start = usize::try_from((raw_info >> 32) & 0x1FFF_FFFF).unwrap_or(0);
    let env_start = if packed_env_start >= 2 && packed_env_start <= wosize_usize {
        packed_env_start
    } else {
        2
    };
    let mut prev_was_infix_hdr = false;
    for idx in 2..env_start {
        // SAFETY: `idx < env_start <= wosize_usize`.
        let prefix_entry = unsafe { ptr.add(idx).read() };
        if prev_was_infix_hdr {
            emit_code_pointer(&mut enc.payload, prefix_entry)?;
            prev_was_infix_hdr = false;
        } else {
            if DecodedHeader::from_raw(prefix_entry).tag == BlockTag::Infix {
                prev_was_infix_hdr = true;
            }
            enc.payload.extend_from_slice(&prefix_entry.to_be_bytes());
        }
    }
    if prev_was_infix_hdr {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: dangling embedded Infix_tag header without code word"),
        });
    }
    push_fields_reverse(blk, wosize_words, env_start, work)
}

/// Encodes one non-immediate heap block into `enc`, pushing any child values onto `work` in reverse order.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live heap block [`RuntimeValue`].
/// * `work` - Preorder DFS stack of remaining values to serialize.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional/abstract values or `Compat_32` overflow.
///
/// # Safety
/// Caller must ensure `blk` and its reachable fields are valid live [`RuntimeValue`]s.
unsafe fn encode_heap_block(
    enc: &mut EncoderState,
    blk: RuntimeValue,
    work: &mut Vec<RuntimeValue>,
) -> OlangResult<()> {
    // SAFETY: `blk` is a live heap block.
    let hdr = unsafe { blk.read_header()? };
    if hdr.wosize_words == 0 {
        if let BlockTag::Structured(tag_byte) = hdr.tag
            && tag_byte < CONT_TAG_BYTE
        {
            emit_block_header(&mut enc.payload, 0, tag_byte);
            return Ok(());
        }
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal: invalid zero-sized block tag {}",
                hdr.tag.to_byte()
            ),
        });
    }
    if enc.options.compat == MarshalCompatMode::Compat32 && hdr.wosize_words > COMPAT32_MAX_WOSIZE {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal.Compat_32: wosize {} exceeds 22-bit limit",
                hdr.wosize_words
            ),
        });
    }
    if hdr.tag != BlockTag::Forward
        && hdr.tag != BlockTag::Infix
        && let Some(rel_ofs) = enc.check_or_record_object(blk.raw(), hdr.wosize_words)
    {
        emit_shared_backref(&mut enc.payload, rel_ofs);
        return Ok(());
    }
    // SAFETY: `blk` is a live non-empty heap block with header `hdr`.
    unsafe { dispatch_non_empty_heap_block(enc, blk, hdr, work) }
}

/// Dispatches tag-specific wire encoding for a first-visit non-empty heap block `blk`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live non-empty heap block [`RuntimeValue`].
/// * `hdr` - Decoded header of `blk` (`wosize_words >= 1`).
/// * `work` - Preorder DFS worklist stack.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional, continuation, abstract, or lazy blocks.
///
/// # Safety
/// Caller must ensure `blk` and its reachable fields are valid live [`RuntimeValue`]s matching `hdr`.
unsafe fn dispatch_non_empty_heap_block(
    enc: &mut EncoderState,
    blk: RuntimeValue,
    hdr: DecodedHeader,
    work: &mut Vec<RuntimeValue>,
) -> OlangResult<()> {
    match hdr.tag {
        BlockTag::Forward => {
            // SAFETY: `blk` is a live `Forward_tag` block (`wosize >= 1`).
            work.push(unsafe { blk.shortcut_forward()? });
        }
        BlockTag::String => {
            // SAFETY: `blk` has `String_tag`.
            let bytes = unsafe { blk.string_bytes()? };
            encode_string_payload(&mut enc.payload, bytes);
        }
        BlockTag::Double => {
            // SAFETY: `blk` has `Double_tag`.
            let d = unsafe { blk.read_double()? };
            enc.payload.push(CODE_DOUBLE_NATIVE);
            enc.payload.extend_from_slice(&d.to_bits().to_ne_bytes());
        }
        BlockTag::DoubleArray => {
            // SAFETY: `blk` has `Double_array_tag` with `hdr.wosize_words >= 1`.
            unsafe { encode_double_array_block(&mut enc.payload, blk, hdr.wosize_words)? };
        }
        BlockTag::Custom => {
            // SAFETY: `blk` has `Custom_tag`.
            unsafe { encode_custom_block(enc, blk)? };
        }
        BlockTag::Object => {
            emit_block_header(&mut enc.payload, hdr.wosize_words, OBJECT_TAG_BYTE);
            push_fields_reverse(blk, hdr.wosize_words, 0, work)?;
        }
        BlockTag::Closure => {
            // SAFETY: `blk` has `Closure_tag`.
            unsafe { encode_closure_block(enc, blk, hdr.wosize_words, work)? };
        }
        BlockTag::Infix => {
            // SAFETY: `blk` is a live `Infix_tag` block.
            unsafe { encode_infix_block(enc, blk, hdr.wosize_words, work)? };
        }
        BlockTag::Structured(CONT_TAG_BYTE) => {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("Marshal: unsupported continuation value"),
            });
        }
        BlockTag::AbstractNoScan | BlockTag::Lazy => {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("Marshal: abstract or unforced lazy value"),
            });
        }
        BlockTag::Structured(tag_byte) => {
            emit_block_header(&mut enc.payload, hdr.wosize_words, tag_byte);
            push_fields_reverse(blk, hdr.wosize_words, 0, work)?;
        }
    }
    Ok(())
}

/// Encodes an interior `Infix_tag` (`249`) closure pointer via `CODE_INFIXPOINTER` + word offset + enclosing `Closure_tag`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Infix_tag` [`RuntimeValue`].
/// * `offset_words` - Header `wosize` word offset from the enclosing `Closure_tag` block.
/// * `work` - Preorder DFS stack receiving the enclosing `Closure_tag` block.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if closures are forbidden or `blk` is not embedded inside a `Closure_tag`.
///
/// # Safety
/// Caller must ensure `blk` is a live `Infix_tag` block.
unsafe fn encode_infix_block(
    enc: &mut EncoderState,
    blk: RuntimeValue,
    offset_words: u64,
    work: &mut Vec<RuntimeValue>,
) -> OlangResult<()> {
    if enc.options.closures == MarshalClosureMode::ForbidClosures {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal: functional value (Closures flag not set)"),
        });
    }
    // SAFETY: `blk` is a live `Infix_tag` block; `resolve_enclosing_closure` validates parent `Closure_tag`.
    let enclosing = unsafe { blk.resolve_enclosing_closure()? };
    let ofs_u32 = u32::try_from(offset_words).unwrap_or(0);
    enc.payload.push(CODE_INFIXPOINTER);
    enc.payload.extend_from_slice(&ofs_u32.to_be_bytes());
    work.push(enclosing);
    Ok(())
}

/// Pushes fields `start_idx .. wosize_words` of `blk` onto `work` in reverse order for preorder DFS.
///
/// # Arguments
/// * `blk` - Live structured/object/closure block.
/// * `wosize_words` - Total word count of `blk`.
/// * `start_idx` - First scanned field index (`0` for blocks/objects, `env_start` for closures).
/// * `work` - DFS worklist stack.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid field reads.
fn push_fields_reverse(
    blk: RuntimeValue,
    wosize_words: u64,
    start_idx: usize,
    work: &mut Vec<RuntimeValue>,
) -> OlangResult<()> {
    let mut idx = usize::try_from(wosize_words).unwrap_or(0);
    while idx > start_idx {
        idx = idx.saturating_sub(1);
        // SAFETY: Caller verified `blk` is live with `idx < wosize_words`.
        let child = unsafe { blk.read_field(idx)? };
        work.push(child);
    }
    Ok(())
}

/// Serializes `root` into a complete 20-byte-prefixed binary `Marshal` frame (`to_bytes` / `to_string`).
///
/// # Arguments
/// * `root` - Root [`RuntimeValue`] to serialize.
/// * `options` - [`MarshalOptions`] (`No_sharing`, `Closures`, `Compat_32`).
///
/// # Returns
/// Newly encoded frame buffer (`MARSHAL_HEADER_BYTES + data_len` bytes).
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on functional/abstract values, `Compat_32` overflow, or size limits.
///
/// # Safety
/// Caller must ensure `root` and all reachable heap blocks are valid live [`RuntimeValue`]s.
pub unsafe fn marshal_to_vec(root: RuntimeValue, options: MarshalOptions) -> OlangResult<Vec<u8>> {
    let mut enc = EncoderState {
        options,
        payload: Vec::with_capacity(64),
        seen_blocks: BTreeMap::new(),
        num_objects: 0,
        whsize_64: 0,
    };
    let mut work: Vec<RuntimeValue> = vec![root];

    while let Some(v) = work.pop() {
        if v.is_immediate() {
            encode_immediate(&mut enc, v.to_int63()?.raw())?;
            continue;
        }
        // SAFETY: `v` is a live heap block.
        unsafe { encode_heap_block(&mut enc, v, &mut work)? };
    }

    let dlen32 = u32::try_from(enc.payload.len()).unwrap_or(u32::MAX);
    let wh32 = u32::try_from(enc.whsize_64).unwrap_or(u32::MAX);
    let hdr = encode_small_header(dlen32, enc.num_objects, wh32, wh32);
    let mut out = Vec::with_capacity(MARSHAL_HEADER_BYTES.saturating_add(enc.payload.len()));
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&enc.payload);
    Ok(out)
}

/// Serializes `root` directly into `dst[ofs .. ofs + len]` (`Marshal.to_buffer`).
///
/// # Arguments
/// * `dst` - Destination mutable byte buffer.
/// * `ofs` - Start offset inside `dst`.
/// * `len` - Maximum writable slice length.
/// * `root` - Root [`RuntimeValue`] to serialize.
/// * `options` - [`MarshalOptions`].
///
/// # Returns
/// Number of bytes written into `dst`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ofs + len > dst.len()`, the encoded frame exceeds `len`,
/// or `marshal_to_vec` fails.
///
/// # Safety
/// Caller must ensure `root` and all reachable heap blocks are valid live [`RuntimeValue`]s.
pub unsafe fn marshal_to_buffer(
    dst: &mut [u8],
    ofs: usize,
    len: usize,
    root: RuntimeValue,
    options: MarshalOptions,
) -> OlangResult<usize> {
    let slice_end = ofs
        .checked_add(len)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal.to_buffer: slice offset overflow"),
        })?;
    let window = dst
        .get_mut(ofs..slice_end)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal.to_buffer: substring out of bounds"),
        })?;
    // SAFETY: Caller guarantees `root` and reachable blocks are live.
    let encoded = unsafe { marshal_to_vec(root, options)? };
    let target_slice = window
        .get_mut(..encoded.len())
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal.to_buffer: buffer overflow"),
        })?;
    target_slice.copy_from_slice(&encoded);
    Ok(encoded.len())
}

/// Wire byte-order policy for IEEE-754 `f64` scalars and `Double_array_tag` arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WireFloatEndian {
    /// Big-endian IEEE-754 representation (`CODE_DOUBLE_BIG`, `CODE_DOUBLE_ARRAY*_BIG`).
    Big,
    /// Little-endian IEEE-754 representation (`CODE_DOUBLE_LITTLE`, `CODE_DOUBLE_ARRAY*_LITTLE`).
    Little,
}

/// Field store policy when populating decoded compound block slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotRefreshPolicy {
    /// Store the decoded child [`RuntimeValue`] directly.
    PreserveDecoded,
    /// Refresh `Field(obj, 1)` of an `Object_tag` (`248`) instance with [`fresh_oo_id`].
    RefreshObjectOid,
}

/// Wire slice mode for user-registered `CustomOperations::deserialize` execution.
#[derive(Clone, Copy)]
enum CustomWireInput<'a> {
    /// Exact byte slice bounded by `CODE_CUSTOM_LEN` or `CODE_CUSTOM_FIXED`.
    Bounded(&'a [u8]),
    /// Legacy unprefixed stream (`CODE_CUSTOM`) advancing `dec.cursor` by consumed bytes.
    Streaming,
}

/// Pending child slot inside an already-allocated parent block during iterative deserialization.
#[derive(Clone, Copy)]
struct PendingSlot {
    /// Parent heap block awaiting field initialization.
    parent: RuntimeValue,
    /// Raw word index inside `parent` (`0..wosize`).
    word_index: usize,
    /// Whether this slot refreshes `Oo.id` (`Field(obj, 1)` of `Object_tag = 248`) or preserves `child`.
    policy: SlotRefreshPolicy,
}

/// Mutable bounds-checked reader and object back-reference table for `OSEC-2026-23` deserialization.
struct DecoderState<'a> {
    /// Frame payload slice (`buf[ofs + 20 .. ofs + 20 + data_len]`).
    payload: &'a [u8],
    /// Current byte cursor inside `payload`.
    cursor: usize,
    /// Declared `num_objects` from the validated 20-byte header.
    declared_objects: usize,
    /// Declared 64-bit `whsize_words` estimate from the 20-byte header.
    whsize_words: usize,
    /// Sequential table of allocated heap objects in allocation order.
    objects: Vec<RuntimeValue>,
}

impl<'a> DecoderState<'a> {
    /// Reads one byte from `payload`, advancing `cursor`.
    ///
    /// # Returns
    /// Next byte from `payload`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on unexpected EOF (`OSEC-2026-23`).
    fn read_u8(&mut self) -> OlangResult<u8> {
        let Some(&b) = self.payload.get(self.cursor) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("unexpected EOF in Marshal payload (OSEC-2026-23)"),
            });
        };
        self.cursor = self.cursor.saturating_add(1);
        Ok(b)
    }

    /// Reads a big-endian `u16` from `payload`, advancing `cursor` by 2.
    ///
    /// # Returns
    /// Decoded `u16` halfword.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on truncated input (`OSEC-2026-23`).
    fn next_u16(&mut self) -> OlangResult<u16> {
        let v = read_be_u16(self.payload, self.cursor)?;
        self.cursor = self.cursor.saturating_add(2);
        Ok(v)
    }

    /// Reads a big-endian `u32` from `payload`, advancing `cursor` by 4.
    ///
    /// # Returns
    /// Decoded `u32` word.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on truncated input (`OSEC-2026-23`).
    fn next_u32(&mut self) -> OlangResult<u32> {
        let v = read_be_u32(self.payload, self.cursor)?;
        self.cursor = self.cursor.saturating_add(4);
        Ok(v)
    }

    /// Reads a big-endian `u64` from `payload`, advancing `cursor` by 8.
    ///
    /// # Returns
    /// Decoded `u64` word.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] on truncated input (`OSEC-2026-23`).
    fn next_u64(&mut self) -> OlangResult<u64> {
        let v = read_be_u64(self.payload, self.cursor)?;
        self.cursor = self.cursor.saturating_add(8);
        Ok(v)
    }

    /// Reads an exact subslice of `len` bytes from `payload`, verifying `cursor + len <= payload.len()`
    /// BEFORE returning (`OSEC-2026-23`).
    ///
    /// # Arguments
    /// * `len` - Exact number of payload bytes to consume.
    ///
    /// # Returns
    /// Borrowed slice of `len` bytes.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `len` exceeds remaining payload bytes.
    fn next_bytes(&mut self, len: usize) -> OlangResult<&'a [u8]> {
        let end = self.cursor.saturating_add(len);
        let Some(sub) = self.payload.get(self.cursor..end) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!(
                    "Marshal string/array length {len} exceeds remaining payload {} (OSEC-2026-23)",
                    self.payload.len().saturating_sub(self.cursor)
                ),
            });
        };
        self.cursor = end;
        Ok(sub)
    }

    /// Reads a NUL-terminated custom identifier string (`<= 65_535` bytes), consuming the trailing NUL.
    ///
    /// # Returns
    /// Borrowed custom identifier bytes excluding the NUL terminator.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if NUL is absent within `65_536` bytes or payload ends early.
    fn read_nul_terminated_id(&mut self) -> OlangResult<&'a [u8]> {
        let tail = self.payload.get(self.cursor..).unwrap_or(&[]);
        let scan_window = tail.get(..65_536).unwrap_or(tail);
        let Some(nul_rel) = scan_window.iter().position(|&b| b == 0) else {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from(
                    "missing or oversized NUL-terminated custom identifier (OSEC-2026-23)",
                ),
            });
        };
        let id = scan_window.get(..nul_rel).unwrap_or(&[]);
        self.cursor = self.cursor.saturating_add(nul_rel).saturating_add(1);
        Ok(id)
    }

    /// Verifies that another heap object is permitted by `declared_objects` BEFORE allocating (`OSEC-2026-23`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `objects.len() >= declared_objects`.
    fn ensure_object_budget(&self) -> OlangResult<()> {
        if self.objects.len() >= self.declared_objects {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!(
                    "Marshal payload allocates more objects than header num_objects={} (OSEC-2026-23)",
                    self.declared_objects
                ),
            });
        }
        Ok(())
    }

    /// Records a newly allocated heap object into `objects`.
    ///
    /// # Arguments
    /// * `val` - Newly allocated [`RuntimeValue`].
    fn push_object(&mut self, val: RuntimeValue) {
        self.objects.push(val);
    }

    /// Resolves a relative back-reference offset `rel` (`1 <= rel <= objects.len()`) against `objects`.
    ///
    /// # Arguments
    /// * `rel` - Positive relative distance back from `objects.len()`.
    ///
    /// # Returns
    /// Previously allocated [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `rel == 0` or `rel > objects.len()` (`OSEC-2026-23`).
    fn lookup_backref(&self, rel: usize) -> OlangResult<RuntimeValue> {
        (rel >= 1)
            .then(|| self.objects.len().checked_sub(rel))
            .flatten()
            .and_then(|idx| self.objects.get(idx).copied())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!(
                    "Marshal out-of-bounds back-reference rel={rel} with {} live objects (OSEC-2026-23)",
                    self.objects.len()
                ),
            })
    }
}

/// Decodes a single wire item from `dec`, allocating into `heap` only after all `OSEC-2026-23`
/// bounds checks succeed, and pushing any child [`PendingSlot`]s onto `pending`.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - Stack of [`PendingSlot`]s to populate in preorder DFS.
///
/// # Returns
/// Decoded [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on any malformed tag, length, or back-reference (`OSEC-2026-23`).
fn decode_one_item<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    let mut total_infix_offset = 0_usize;
    let mut op = dec.read_u8()?;
    while op == CODE_INFIXPOINTER {
        let ofs = usize::try_from(dec.next_u32()?).unwrap_or(0);
        if !(3..=MAX_MARSHAL_BLOCK_WOSIZE).contains(&ofs) {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("invalid Marshal Infix_tag word offset {ofs} (OSEC-2026-23)"),
            });
        }
        total_infix_offset = total_infix_offset.saturating_add(ofs);
        if total_infix_offset > MAX_MARSHAL_BLOCK_WOSIZE {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: String::from("Marshal Infix_tag cumulative offset overflow (OSEC-2026-23)"),
            });
        }
        op = dec.read_u8()?;
    }
    let base_val = decode_non_infix_item(op, dec, heap, pending)?;
    if total_infix_offset == 0 {
        return Ok(base_val);
    }
    resolve_decoded_infix_pointer(base_val, total_infix_offset)
}

/// Validates and offsets a decoded enclosing `Closure_tag` block by `infix_offset` words into an interior `Infix_tag` [`RuntimeValue`].
///
/// # Arguments
/// * `base_val` - Enclosing `Closure_tag` block [`RuntimeValue`].
/// * `infix_offset` - Non-zero word offset (`>= 3`) from `base_val` field 0.
///
/// # Returns
/// Interior `Infix_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `base_val` is not a `Closure_tag` block or lacks a matching embedded `Infix_tag` header.
fn resolve_decoded_infix_pointer(
    base_val: RuntimeValue,
    infix_offset: usize,
) -> OlangResult<RuntimeValue> {
    if base_val.is_immediate() {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from(
                "Marshal CODE_INFIXPOINTER target is immediate, expected Closure_tag",
            ),
        });
    }
    // SAFETY: `base_val` was just allocated or looked up in `dec.objects` inside `MajorHeap`.
    let base_hdr = unsafe { base_val.read_header()? };
    let base_wosize = usize::try_from(base_hdr.wosize_words).unwrap_or(0);
    if base_hdr.tag != BlockTag::Closure || infix_offset.saturating_add(1) >= base_wosize {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from(
                "Marshal CODE_INFIXPOINTER target out of bounds of Closure_tag block",
            ),
        });
    }
    let base_ptr = base_val.as_block_ptr()?;
    // SAFETY: `infix_offset - 1 < base_wosize` verified above.
    let raw_infix_hdr = unsafe { base_ptr.add(infix_offset.saturating_sub(1)).read() };
    let infix_hdr = DecodedHeader::from_raw(raw_infix_hdr);
    if infix_hdr.tag != BlockTag::Infix
        || usize::try_from(infix_hdr.wosize_words).unwrap_or(0) != infix_offset
    {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from(
                "Marshal CODE_INFIXPOINTER embedded header mismatch (OSEC-2026-23)",
            ),
        });
    }
    // SAFETY: `infix_offset < base_wosize` points to field 0 of the embedded `Infix_tag` closure.
    RuntimeValue::from_block_ptr(unsafe { base_ptr.add(infix_offset) })
}

/// Decodes a non-`CODE_INFIXPOINTER` `<caml/intext.h>` wire byte from `dec` into `heap`.
///
/// # Arguments
/// * `op` - Non-infix wire prefix or opcode byte.
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - DFS slot stack.
///
/// # Returns
/// Decoded [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on any malformed wire frame (`OSEC-2026-23`).
fn decode_non_infix_item<M: OsMemoryPort>(
    op: u8,
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    match op {
        0x80..=0xFF => {
            let wosize_words = u64::from((op >> 4) & 0x07);
            let tag_byte = op & 0x0F;
            decode_block_header(wosize_words, tag_byte, dec, heap, pending)
        }
        0x40..=0x7F => Ok(RuntimeValue::from_i64_wrapping(i64::from(op & 0x3F))),
        0x20..=0x3F => decode_string_with_len(dec, heap, usize::from(op & 0x1F)),
        CODE_INT8 => Ok(RuntimeValue::from_i64_wrapping(i64::from(
            dec.read_u8()?.cast_signed(),
        ))),
        CODE_INT16 => Ok(RuntimeValue::from_i64_wrapping(i64::from(
            dec.next_u16()?.cast_signed(),
        ))),
        CODE_INT32 => Ok(RuntimeValue::from_i64_wrapping(i64::from(
            dec.next_u32()?.cast_signed(),
        ))),
        CODE_INT64 => {
            let raw_i64 = dec.next_u64()?.cast_signed();
            let int63 = OcamlInt63::new(raw_i64).map_err(|_| OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("immediate {raw_i64} out of 63-bit OCaml int range (OSEC-2026-23)"),
            })?;
            Ok(RuntimeValue::from_int63(int63))
        }
        CODE_SHARED8 => {
            let rel = usize::from(dec.read_u8()?);
            dec.lookup_backref(rel)
        }
        CODE_SHARED16 => {
            let rel = usize::from(dec.next_u16()?);
            dec.lookup_backref(rel)
        }
        CODE_SHARED32 => {
            let rel = usize::try_from(dec.next_u32()?).unwrap_or(usize::MAX);
            dec.lookup_backref(rel)
        }
        CODE_SHARED64 => {
            let rel = usize::try_from(dec.next_u64()?).unwrap_or(usize::MAX);
            dec.lookup_backref(rel)
        }
        CODE_BLOCK32 => {
            let raw32 = u64::from(dec.next_u32()?);
            let [tag_byte, ..] = raw32.to_le_bytes();
            decode_block_header(raw32 >> 10, tag_byte, dec, heap, pending)
        }
        CODE_BLOCK64 => {
            let raw64 = dec.next_u64()?;
            let [tag_byte, ..] = raw64.to_le_bytes();
            decode_block_header(raw64 >> 10, tag_byte, dec, heap, pending)
        }
        CODE_STRING8 => {
            let len = usize::from(dec.read_u8()?);
            decode_string_with_len(dec, heap, len)
        }
        CODE_STRING32 => {
            let len = usize::try_from(dec.next_u32()?).unwrap_or(usize::MAX);
            decode_string_with_len(dec, heap, len)
        }
        CODE_STRING64 => {
            let len = usize::try_from(dec.next_u64()?).unwrap_or(usize::MAX);
            decode_string_with_len(dec, heap, len)
        }
        other => decode_float_or_custom_opcode(other, dec, heap),
    }
}

/// Decodes IEEE-754 float scalar/array and `Custom_tag` `<caml/intext.h>` opcodes from `dec` into `heap`.
///
/// # Arguments
/// * `op` - Opcode byte not handled by immediate/block/string/shared arms.
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Decoded [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown opcodes or `OSEC-2026-23` bounds failures.
fn decode_float_or_custom_opcode<M: OsMemoryPort>(
    op: u8,
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    match op {
        CODE_DOUBLE_BIG => decode_double_scalar(dec, heap, WireFloatEndian::Big),
        CODE_DOUBLE_LITTLE => decode_double_scalar(dec, heap, WireFloatEndian::Little),
        CODE_DOUBLE_ARRAY8_BIG => {
            let count = usize::from(dec.read_u8()?);
            decode_double_array(dec, heap, count, WireFloatEndian::Big)
        }
        CODE_DOUBLE_ARRAY8_LITTLE => {
            let count = usize::from(dec.read_u8()?);
            decode_double_array(dec, heap, count, WireFloatEndian::Little)
        }
        CODE_DOUBLE_ARRAY32_BIG => {
            let count = usize::try_from(dec.next_u32()?).unwrap_or(usize::MAX);
            decode_double_array(dec, heap, count, WireFloatEndian::Big)
        }
        CODE_DOUBLE_ARRAY32_LITTLE => {
            let count = usize::try_from(dec.next_u32()?).unwrap_or(usize::MAX);
            decode_double_array(dec, heap, count, WireFloatEndian::Little)
        }
        CODE_DOUBLE_ARRAY64_BIG => {
            let count = usize::try_from(dec.next_u64()?).unwrap_or(usize::MAX);
            decode_double_array(dec, heap, count, WireFloatEndian::Big)
        }
        CODE_DOUBLE_ARRAY64_LITTLE => {
            let count = usize::try_from(dec.next_u64()?).unwrap_or(usize::MAX);
            decode_double_array(dec, heap, count, WireFloatEndian::Little)
        }
        CODE_CUSTOM_FIXED => decode_custom_fixed(dec, heap),
        CODE_CUSTOM_LEN => decode_custom_len(dec, heap),
        CODE_CUSTOM => decode_custom_legacy(dec, heap),
        other => Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "unknown or misplaced Marshal wire opcode 0x{other:02x} (OSEC-2026-23)"
            ),
        }),
    }
}

/// Decodes a `String_tag` (`252`) payload of `byte_len` bytes after `OSEC-2026-23` slice and budget validation.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `byte_len` - Logical string byte length.
///
/// # Returns
/// Allocated `String_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on overflowing length, exhausted object budget, or truncated payload.
fn decode_string_with_len<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    byte_len: usize,
) -> OlangResult<RuntimeValue> {
    let bytes = dec.next_bytes(byte_len)?;
    let _ = compute_string_layout(byte_len)?;
    dec.ensure_object_budget()?;
    let s = heap.alloc_string(bytes)?;
    dec.push_object(s);
    Ok(s)
}

/// Decodes an 8-byte IEEE-754 `Double_tag` (`253`) scalar in `endian` byte order.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `endian` - Wire byte order ([`WireFloatEndian::Big`] or [`WireFloatEndian::Little`]).
///
/// # Returns
/// Allocated `Double_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on exhausted object budget or truncated 8-byte payload.
fn decode_double_scalar<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    endian: WireFloatEndian,
) -> OlangResult<RuntimeValue> {
    dec.ensure_object_budget()?;
    let raw = dec.next_bytes(8)?;
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(raw);
    let bits = match endian {
        WireFloatEndian::Big => u64::from_be_bytes(arr),
        WireFloatEndian::Little => u64::from_le_bytes(arr),
    };
    let d = heap.alloc_double(f64::from_bits(bits))?;
    dec.push_object(d);
    Ok(d)
}

/// Decodes a `Double_array_tag` (`254`) block of `count` elements in `endian` byte order (`OSEC-2026-23`).
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `count` - Number of `f64` elements (`1..=MAX_MARSHAL_BLOCK_WOSIZE`).
/// * `endian` - Wire byte order ([`WireFloatEndian::Big`] or [`WireFloatEndian::Little`]).
///
/// # Returns
/// Allocated `Double_array_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on zero/overflowing count, exhausted object budget, or truncated payload.
fn decode_double_array<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    count: usize,
    endian: WireFloatEndian,
) -> OlangResult<RuntimeValue> {
    if count == 0 || count > MAX_MARSHAL_BLOCK_WOSIZE {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("invalid Double_array count {count} (OSEC-2026-23)"),
        });
    }
    let byte_span = count.saturating_mul(8);
    dec.ensure_object_budget()?;
    let raw_bytes = dec.next_bytes(byte_span)?;
    let wosize = Wosize::new(u64::try_from(count).unwrap_or(0))?;
    let arr = heap.alloc_shr(wosize, BlockTag::DoubleArray, 0, None)?;
    let (chunks, _) = raw_bytes.as_chunks::<8>();
    for (idx, &chunk) in chunks.iter().enumerate() {
        let bits = match endian {
            WireFloatEndian::Big => u64::from_be_bytes(chunk),
            WireFloatEndian::Little => u64::from_le_bytes(chunk),
        };
        // SAFETY: `arr` was just allocated with `count == chunks.len()` `Double_array_tag` words.
        unsafe { arr.write_double_field(idx, f64::from_bits(bits))? };
    }
    dec.push_object(arr);
    Ok(arr)
}

/// Decodes a `PREFIX_SMALL_BLOCK`, `CODE_BLOCK32`, or `CODE_BLOCK64` header `(wosize_words, tag_byte)`.
///
/// Handles zero-word atoms (`wosize == 0`, `tag < Cont_tag`, consuming zero object-table slots),
/// structured blocks (`tag < Cont_tag`), `Object_tag` (`248`, refreshing `Field(obj, 1)` with [`fresh_oo_id`]),
/// and `Closure_tag` (`247`, resolving ASLR-safe `CODE_CODEPOINTER` digests).
///
/// # Arguments
/// * `wosize_words` - Decoded header `wosize`.
/// * `tag_byte` - Decoded 8-bit OCaml tag.
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - DFS slot stack receiving child field slots.
///
/// # Returns
/// Atom or newly allocated heap block [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on illegal tag, excessive `wosize`, or exhausted object budget.
fn decode_block_header<M: OsMemoryPort>(
    wosize_words: u64,
    tag_byte: u8,
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    if wosize_words == 0 {
        if tag_byte >= CONT_TAG_BYTE {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("invalid Marshal atom tag {tag_byte} (OSEC-2026-23)"),
            });
        }
        return Ok(RuntimeValue::atom(BlockTag::from_byte(tag_byte)));
    }
    let count = usize::try_from(wosize_words).unwrap_or(usize::MAX);
    if count > MAX_MARSHAL_BLOCK_WOSIZE {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("Marshal block wosize {count} exceeds limit (OSEC-2026-23)"),
        });
    }
    if tag_byte < CONT_TAG_BYTE {
        dec.ensure_object_budget()?;
        let wosize = Wosize::new(wosize_words)?;
        let blk = heap.alloc_shr(
            wosize,
            BlockTag::from_byte(tag_byte),
            RuntimeValue::UNIT.raw(),
            None,
        )?;
        dec.push_object(blk);
        enqueue_pending_slots(blk, 0, count, SlotRefreshPolicy::PreserveDecoded, pending);
        Ok(blk)
    } else if tag_byte == OBJECT_TAG_BYTE {
        if count < 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("invalid Marshal Object_tag wosize={count} (OSEC-2026-23)"),
            });
        }
        dec.ensure_object_budget()?;
        let wosize = Wosize::new(wosize_words)?;
        let blk = heap.alloc_shr(wosize, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
        dec.push_object(blk);
        enqueue_pending_slots(blk, 0, count, SlotRefreshPolicy::RefreshObjectOid, pending);
        Ok(blk)
    } else if tag_byte == CLOSURE_TAG_BYTE {
        decode_closure_body(count, dec, heap, pending)
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("illegal Marshal block tag {tag_byte} (OSEC-2026-23)"),
        })
    }
}

/// Reads and resolves one `CODE_CODEPOINTER` (`0x10`) token into a validated runtime closure entry address.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
///
/// # Returns
/// Resolved non-zero runtime code entry address.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if the opcode is not `CODE_CODEPOINTER`, truncated, or unregistered.
fn decode_code_pointer_token(dec: &mut DecoderState<'_>) -> OlangResult<u64> {
    let op = dec.read_u8()?;
    if op != CODE_CODEPOINTER {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "expected CODE_CODEPOINTER (0x10) in Closure_tag, found 0x{op:02x} (OSEC-2026-23)"
            ),
        });
    }
    let offset_or_index = dec.next_u64()?;
    let digest_slice = dec.next_bytes(MarshalCodeDigest::BYTE_LEN)?;
    let mut digest_arr = [0_u8; MarshalCodeDigest::BYTE_LEN];
    digest_arr.copy_from_slice(digest_slice);
    let digest = MarshalCodeDigest::new(digest_arr);
    resolve_digest_offset_to_code_pointer(digest, offset_or_index).ok_or_else(|| {
        OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from(
                "unregistered or mismatched MarshalCodeDigest in Closure_tag (OSEC-2026-23)",
            ),
        }
    })
}

/// Decodes the body of a `Closure_tag` (`247`) block of `count` words (`1..=MAX_MARSHAL_BLOCK_WOSIZE`).
///
/// Resolves all primary and embedded `Infix_tag` `CODE_CODEPOINTER` entries prior to allocation (`OSEC-2026-23`).
///
/// # Arguments
/// * `count` - Total `wosize` words declared by the enclosing `CODE_BLOCK32`/`CODE_BLOCK64` header.
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - DFS slot stack receiving captured environment slots (`env_start .. count`).
///
/// # Returns
/// Newly allocated `Closure_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on `count < 2`, zero arity, dangling `Infix_tag`, or unregistered code digest.
fn decode_closure_body<M: OsMemoryPort>(
    count: usize,
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    if count < 2 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("invalid Closure_tag wosize={count} < 2 (OSEC-2026-23)"),
        });
    }
    let code_0 = decode_code_pointer_token(dec)?;
    let arity_word = dec.next_u64()?;
    if arity_word == 0 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("invalid zero arity word in Closure_tag (OSEC-2026-23)"),
        });
    }
    let raw_info = arity_word >> 1;
    let packed_env_start = usize::try_from((raw_info >> 32) & 0x1FFF_FFFF).unwrap_or(0);
    let env_start = if packed_env_start >= 2 && packed_env_start <= count {
        packed_env_start
    } else {
        2
    };
    let mut prefix = Vec::with_capacity(env_start);
    prefix.push(code_0);
    prefix.push(arity_word);
    let mut prev_was_infix_hdr = false;
    for _ in 2..env_start {
        if prev_was_infix_hdr {
            prefix.push(decode_code_pointer_token(dec)?);
            prev_was_infix_hdr = false;
        } else {
            let meta = dec.next_u64()?;
            if DecodedHeader::from_raw(meta).tag == BlockTag::Infix {
                prev_was_infix_hdr = true;
            }
            prefix.push(meta);
        }
    }
    if prev_was_infix_hdr {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from(
                "dangling embedded Infix_tag header in Closure_tag (OSEC-2026-23)",
            ),
        });
    }
    dec.ensure_object_budget()?;
    let wosize = Wosize::new(u64::try_from(count).unwrap_or(2))?;
    let blk = heap.alloc_shr(wosize, BlockTag::Closure, RuntimeValue::UNIT.raw(), None)?;
    let ptr = blk.as_block_ptr()?;
    for (idx, &word) in prefix.iter().enumerate() {
        // SAFETY: `idx < env_start <= count`.
        unsafe { ptr.add(idx).write(word) };
    }
    dec.push_object(blk);
    enqueue_pending_slots(
        blk,
        env_start,
        count,
        SlotRefreshPolicy::PreserveDecoded,
        pending,
    );
    Ok(blk)
}

/// Looks up a registered [`CustomOperations`] vtable and its mandatory `deserialize` callback by `id_bytes`.
///
/// # Arguments
/// * `id_bytes` - Custom identifier bytes (without trailing NUL).
///
/// # Returns
/// Pair `(ops_ptr, deserialize_fn)`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `id_bytes` is unregistered or lacks a `deserialize` hook.
fn lookup_deserializable_custom_ops(
    id_bytes: &[u8],
) -> OlangResult<(
    *const CustomOperations,
    unsafe extern "C" fn(*mut c_void) -> u64,
)> {
    let Some(ops_ptr) = lookup_custom_operations_by_id(id_bytes) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal: unknown custom identifier '{}'",
                String::from_utf8_lossy(id_bytes)
            ),
        });
    };
    // SAFETY: `ops_ptr` was registered from a static `CustomOperations` table.
    let Some(deser_fn) = (unsafe { (*ops_ptr).deserialize }) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal: custom identifier '{}' lacks deserialize hook",
                String::from_utf8_lossy(id_bytes)
            ),
        });
    };
    Ok((ops_ptr, deser_fn))
}

/// Executes `deser_fn` into an aligned scratch buffer, validates the reported in-memory size, and allocates
/// the resulting `Custom_tag` block in `heap`.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `ops_ptr` - Registered `*const CustomOperations` vtable pointer.
/// * `deser_fn` - Registered `CustomOperations::deserialize` hook.
/// * `input` - Bounded wire slice or streaming cursor mode.
///
/// # Returns
/// Newly allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `deser_fn` errors, truncates, leaves trailing bytes, or exceeds capacity.
fn alloc_and_finish_user_custom<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    ops_ptr: *const CustomOperations,
    deser_fn: unsafe extern "C" fn(*mut c_void) -> u64,
    input: CustomWireInput<'_>,
) -> OlangResult<RuntimeValue> {
    let rem_bytes = match input {
        CustomWireInput::Bounded(s) => s.len(),
        CustomWireInput::Streaming => dec.payload.len().saturating_sub(dec.cursor),
    };
    let wire_words = rem_bytes.saturating_add(7) >> 3;
    let scratch_words = dec
        .whsize_words
        .max(wire_words.saturating_add(256))
        .min(MAX_MARSHAL_BLOCK_WOSIZE);
    let mut scratch = vec![0_u64; scratch_words];
    let scratch_cap_bytes = u64::try_from(scratch_words.saturating_mul(8)).unwrap_or(0);
    let dst_ptr = scratch.as_mut_ptr().cast::<c_void>();
    let reported_bsize = match input {
        CustomWireInput::Bounded(custom_wire) => {
            // SAFETY: `dst_ptr` points to `scratch_cap_bytes` writable 8-byte-aligned bytes.
            unsafe { intext::run_custom_deserialize_hook(deser_fn, custom_wire, dst_ptr)? }
        }
        CustomWireInput::Streaming => {
            let tail = dec.payload.get(dec.cursor..).unwrap_or(&[]);
            // SAFETY: `dst_ptr` points to `scratch_cap_bytes` writable 8-byte-aligned bytes.
            let (sz, consumed) =
                unsafe { intext::run_custom_deserialize_streaming(deser_fn, tail, dst_ptr)? };
            dec.cursor = dec.cursor.saturating_add(consumed);
            sz
        }
    };
    if reported_bsize > scratch_cap_bytes {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "custom deserialize reported {reported_bsize} bytes > capacity {scratch_cap_bytes} (OSEC-2026-23)"
            ),
        });
    }
    let payload_bytes = usize::try_from(reported_bsize).unwrap_or(0);
    let payload_words = payload_bytes.saturating_add(7) >> 3;
    let total_words = payload_words.saturating_add(1);
    let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(1))?;
    let blk = heap.alloc_shr(wosize, BlockTag::Custom, 0, None)?;
    let ptr = blk.as_block_ptr()?;
    let ops_raw = u64::try_from(ops_ptr.expose_provenance()).unwrap_or(0);
    // SAFETY: `blk` was allocated with `1 + payload_words` words and `payload_words <= scratch.len()`.
    unsafe {
        ptr.write(ops_raw);
        for (idx, &word) in scratch.iter().take(payload_words).enumerate() {
            ptr.add(idx.saturating_add(1)).write(word);
        }
    }
    dec.push_object(blk);
    Ok(blk)
}

/// Decodes a `CODE_CUSTOM_FIXED` (`0x19`) block (`_i`, `_j`, `_n`, or fixed-length user `CustomOperations`).
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Newly allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown identifier, missing `fixed_length`, or `OSEC-2026-23` truncation.
fn decode_custom_fixed<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let id_bytes = dec.read_nul_terminated_id()?;
    match id_bytes {
        b"_i" => {
            dec.ensure_object_budget()?;
            let n = dec.next_u32()?.cast_signed();
            let b = alloc_boxed_int32(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        b"_j" => {
            dec.ensure_object_budget()?;
            let n = dec.next_u64()?.cast_signed();
            let b = alloc_boxed_int64(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        b"_n" => {
            let sub = dec.read_u8()?;
            let n = match sub {
                1 => i64::from(dec.next_u32()?.cast_signed()),
                2 => dec.next_u64()?.cast_signed(),
                bad => {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "marshal",
                        reason: format!("invalid nativeint custom subcode {bad} (OSEC-2026-23)"),
                    });
                }
            };
            dec.ensure_object_budget()?;
            let b = alloc_boxed_nativeint(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        other => {
            let (ops_ptr, deser_fn) = lookup_deserializable_custom_ops(other)?;
            // SAFETY: `ops_ptr` was validated by `lookup_deserializable_custom_ops`.
            let fixed_ptr = unsafe { (*ops_ptr).fixed_length };
            if fixed_ptr.is_null() {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: String::from(
                        "CODE_CUSTOM_FIXED used for custom ops lacking fixed_length (OSEC-2026-23)",
                    ),
                });
            }
            // SAFETY: `fixed_ptr` is non-null.
            let fixed_b64 = unsafe { (*fixed_ptr).bsize_64 };
            let Ok(wire_len) = usize::try_from(fixed_b64) else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: String::from("negative custom fixed_length.bsize_64 (OSEC-2026-23)"),
                });
            };
            dec.ensure_object_budget()?;
            let custom_wire = dec.next_bytes(wire_len)?;
            alloc_and_finish_user_custom(
                dec,
                heap,
                ops_ptr,
                deser_fn,
                CustomWireInput::Bounded(custom_wire),
            )
        }
    }
}

/// Decodes a `CODE_CUSTOM_LEN` (`0x18`) variable-length custom block via `CustomOperations::deserialize`.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Newly allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown identifier, missing `deserialize`, or `OSEC-2026-23` truncation.
fn decode_custom_len<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let id_bytes = dec.read_nul_terminated_id()?;
    let _wire_len_32 = dec.next_u32()?;
    let wire_len_64 = dec.next_u64()?;
    let wire_len = usize::try_from(wire_len_64).unwrap_or(usize::MAX);
    let (ops_ptr, deser_fn) = lookup_deserializable_custom_ops(id_bytes)?;
    dec.ensure_object_budget()?;
    let custom_wire = dec.next_bytes(wire_len)?;
    alloc_and_finish_user_custom(
        dec,
        heap,
        ops_ptr,
        deser_fn,
        CustomWireInput::Bounded(custom_wire),
    )
}

/// Decodes a legacy `CODE_CUSTOM` (`0x12`) unprefixed custom block via streaming `CustomOperations::deserialize`.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Newly allocated `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown identifier, missing `deserialize`, or stream EOF.
fn decode_custom_legacy<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let id_bytes = dec.read_nul_terminated_id()?;
    let (ops_ptr, deser_fn) = lookup_deserializable_custom_ops(id_bytes)?;
    dec.ensure_object_budget()?;
    alloc_and_finish_user_custom(dec, heap, ops_ptr, deser_fn, CustomWireInput::Streaming)
}

/// Pushes child slots `start .. end` onto `pending` in reverse order so slot `start` is decoded first.
///
/// # Arguments
/// * `parent` - Newly allocated compound block [`RuntimeValue`].
/// * `start` - First child word index (`0` or `env_start`).
/// * `end` - Exclusive upper child word index (`wosize`).
/// * `object_policy` - [`SlotRefreshPolicy::RefreshObjectOid`] for `Object_tag` (`248`), else [`SlotRefreshPolicy::PreserveDecoded`].
/// * `pending` - Destination DFS slot stack.
fn enqueue_pending_slots(
    parent: RuntimeValue,
    start: usize,
    end: usize,
    object_policy: SlotRefreshPolicy,
    pending: &mut Vec<PendingSlot>,
) {
    let mut idx = end;
    while idx > start {
        idx = idx.saturating_sub(1);
        let policy = if object_policy == SlotRefreshPolicy::RefreshObjectOid && idx == 1 {
            SlotRefreshPolicy::RefreshObjectOid
        } else {
            SlotRefreshPolicy::PreserveDecoded
        };
        pending.push(PendingSlot {
            parent,
            word_index: idx,
            policy,
        });
    }
}

/// Deserializes a value from `buf[ofs ..]` into `heap` under **OCaml 5.5.2 `OSEC-2026-23`** validation.
///
/// Enforces all header, payload, object-count, string/array length, and back-reference bounds checks prior to allocation.
///
/// # Arguments
/// * `buf` - Source byte slice containing header + payload starting at `ofs`.
/// * `ofs` - Byte offset of the 20-byte `Marshal` header.
/// * `heap` - Destination [`MajorHeap`] receiving reconstructed blocks.
///
/// # Returns
/// Reconstructed root [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if any header field, payload slice, opcode, length, object count,
/// or back-reference violates `OSEC-2026-23` invariants.
pub fn unmarshal_from_slice<M: OsMemoryPort>(
    buf: &[u8],
    ofs: usize,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let hdr = parse_header(buf, ofs)?;
    let payload_start = ofs.saturating_add(MARSHAL_HEADER_BYTES);
    let payload_end = payload_start.saturating_add(hdr.data_len);
    let Some(payload) = buf.get(payload_start..payload_end) else {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "truncated Marshal frame payload: expected {} bytes after header (OSEC-2026-23)",
                hdr.data_len
            ),
        });
    };

    let mut dec = DecoderState {
        payload,
        cursor: 0,
        declared_objects: hdr.num_objects,
        whsize_words: hdr.whsize_words,
        objects: Vec::with_capacity(hdr.num_objects.min(1024)),
    };
    let mut pending: Vec<PendingSlot> = Vec::new();
    let root = decode_one_item(&mut dec, heap, &mut pending)?;

    while let Some(slot) = pending.pop() {
        let child = decode_one_item(&mut dec, heap, &mut pending)?;
        let stored = match slot.policy {
            SlotRefreshPolicy::RefreshObjectOid => RuntimeValue::from_i64_wrapping(fresh_oo_id()),
            SlotRefreshPolicy::PreserveDecoded => child,
        };
        let ptr = slot.parent.as_block_ptr()?;
        // SAFETY: `slot.parent` was freshly allocated in `heap` with `slot.word_index < wosize`.
        unsafe { ptr.add(slot.word_index).write(stored.raw()) };
    }

    if dec.cursor != dec.payload.len() || dec.objects.len() != dec.declared_objects {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "Marshal frame trailing/count mismatch: cursor={}/{} objects={}/{} (OSEC-2026-23)",
                dec.cursor,
                dec.payload.len(),
                dec.objects.len(),
                dec.declared_objects
            ),
        });
    }
    Ok(root)
}
