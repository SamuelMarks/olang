// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room `Marshal` serializer and `OSEC-2026-23`-hardened deserializer.
//!
//! Enforces strict header magic, object count, string/block length, and relative
//! back-reference bounds verification prior to any heap or table allocation.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};

use crate::compare::{CustomFixedLength, CustomOperations};
use crate::domain::AbiPtr64;
use crate::gc_major::MajorHeap;
use crate::ports::OsMemoryPort;
use crate::value::{CONT_TAG_BYTE, DecodedHeader, RuntimeValue, compute_string_layout};

/// Clean-room `<caml/intext.h>` custom serialization/deserialization cursor, `Oo.id` minting, and code table.
pub mod intext;
pub use intext::{
    caml_deserialize_block_1, caml_deserialize_block_2, caml_deserialize_block_4,
    caml_deserialize_block_8, caml_deserialize_block_float_8, caml_deserialize_error,
    caml_deserialize_float_4, caml_deserialize_float_8, caml_deserialize_sint_1,
    caml_deserialize_sint_2, caml_deserialize_sint_4, caml_deserialize_sint_8,
    caml_deserialize_uint_1, caml_deserialize_uint_2, caml_deserialize_uint_4,
    caml_deserialize_uint_8, caml_fresh_oo_id, caml_serialize_block_1, caml_serialize_block_2,
    caml_serialize_block_4, caml_serialize_block_8, caml_serialize_block_float_8,
    caml_serialize_float_4, caml_serialize_float_8, caml_serialize_int_1, caml_serialize_int_2,
    caml_serialize_int_4, caml_serialize_int_8, caml_set_oo_id, clear_code_ranges, fresh_oo_id,
    is_registered_code_pointer, lookup_custom_operations_by_id, register_code_pointer,
    register_code_range, register_custom_operations_table, unregister_code_pointer,
    unregister_custom_operations_by_id,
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

/// Minimum signed 31-bit OCaml `int` under `Marshal.Compat_32`.
const COMPAT32_MIN_INT: i64 = -(1_i64 << 30);

/// Maximum signed 31-bit OCaml `int` under `Marshal.Compat_32`.
const COMPAT32_MAX_INT: i64 = (1_i64 << 30) - 1;

/// Maximum 22-bit `wosize` representable on 32-bit targets under `Marshal.Compat_32`.
const COMPAT32_MAX_WOSIZE: u64 = (1_u64 << 22) - 1;

/// Wire opcode for a signed 63-bit tagged immediate (`8`B big-endian `i64`).
const OP_IMM63: u8 = 0x01;
/// Wire opcode for a zero-word structured atom (`1`B tag in `0..=244`).
const OP_ATOM: u8 = 0x02;
/// Wire opcode for a non-empty structured block (`1`B tag + `4`B `wosize` + children).
const OP_BLOCK: u8 = 0x03;
/// Wire opcode for a `String_tag` (`252`) byte payload (`4`B `len` + `len` bytes).
const OP_STRING: u8 = 0x04;
/// Wire opcode for a boxed `Double_tag` (`253`) float (`8`B IEEE-754 big-endian).
const OP_DOUBLE: u8 = 0x05;
/// Wire opcode for an unboxed `Double_array_tag` (`254`) float array (`4`B `count` + `8 * count`B).
const OP_DOUBLE_ARRAY: u8 = 0x06;
/// Wire opcode for an `Object_tag` (`248`) instance (`4`B `wosize` + `wosize` fields).
const OP_OBJECT: u8 = 0x07;
/// Wire opcode for a `Closure_tag` (`247`) block (`8`B `code` + `8`B `arity` + `4`B `env_len` + env).
const OP_CLOSURE: u8 = 0x08;
/// Wire opcode for a standard `_i` boxed `int32` custom block (`4`B big-endian `i32`).
const OP_CUSTOM_INT32: u8 = 0x09;
/// Wire opcode for a standard `_j` boxed `int64` custom block (`8`B big-endian `i64`).
const OP_CUSTOM_INT64: u8 = 0x0A;
/// Wire opcode for a standard `_n` boxed `nativeint` custom block (`8`B big-endian `i64`).
const OP_CUSTOM_NATIVEINT: u8 = 0x0B;
/// Wire opcode for a relative shared-object back-reference (`4`B `rel_ofs` in `1..=objects.len()`).
const OP_BACKREF: u8 = 0x0C;
/// Wire opcode for a registered `CustomOperations` block (`2`B `id_len` + `id` + `8`B `b32` + `8`B `b64` + `4`B `len` + bytes).
const OP_CUSTOM_GENERIC: u8 = 0x0D;
/// Wire opcode for an interior `Infix_tag` (`249`) pointer (`4`B word offset + enclosing `Closure_tag` item).
const OP_INFIX: u8 = 0x0E;
/// Wire opcode for a multi-entry `Closure_tag` (`247`) block with embedded `Infix_tag` headers (`4`B `prefix_words` + raw prefix + `4`B `env_len` + env).
const OP_CLOSURE_MULTI: u8 = 0x0F;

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
#[unsafe(export_name = "olang_custom_int32_ops")]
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
#[unsafe(export_name = "olang_custom_int64_ops")]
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
#[unsafe(export_name = "olang_custom_nativeint_ops")]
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
    /// Default DAG/cycle sharing mode recording visited heap blocks (`OP_BACKREF`).
    TrackSharing,
    /// `Marshal.No_sharing` tree-expansion mode omitting back-reference tables.
    NoSharing,
}

/// Closure code-pointer serialization policy for [`MarshalOptions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarshalClosureMode {
    /// Default mode rejecting `Closure_tag` / `Infix_tag` with `Invalid_argument`.
    ForbidClosures,
    /// `Marshal.Closures` mode serializing code pointer, arity, and environment words.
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
    let m = MARSHAL_MAGIC_BIG.to_be_bytes();
    let d = data_len.to_be_bytes();
    let n = num_objects.to_be_bytes();
    [
        m[0], m[1], m[2], m[3], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], n[0], n[1], n[2],
        n[3], n[4], n[5], n[6], n[7],
    ]
}

/// Parses and validates a 20-byte `Marshal` header at `buf[ofs .. ofs + 20]` (`OSEC-2026-23`).
///
/// Verifies header bounds, magic number, maximum payload byte limit, maximum object count,
/// and object-count-vs-payload-byte feasibility (`2 * num_objects <= data_len`) BEFORE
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
    // Every distinct serialized heap object requires at least 5 wire bytes (`opcode + u32/payload`),
    // so `num_objects * 2 > data_len` is provably impossible and rejected pre-allocation!
    if num_objects > MAX_MARSHAL_OBJECTS || num_objects.saturating_mul(2) > data_len {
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
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if object count exceeds `MAX_MARSHAL_OBJECTS`.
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

/// Encodes a single `Custom_tag` (`255`) block (`_i`, `_j`, or `_n`) into `enc`.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `ops` is null or lacks built-in serializer support.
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
            enc.payload.push(OP_CUSTOM_INT32);
            enc.payload.extend_from_slice(&v.to_be_bytes());
        }
        b"_j" => {
            // SAFETY: `_j` stores an 8-byte `i64` at `Field(blk, 1)`.
            let v = unsafe { ptr.add(1).cast::<i64>().read_unaligned() };
            enc.payload.push(OP_CUSTOM_INT64);
            enc.payload.extend_from_slice(&v.to_be_bytes());
        }
        b"_n" => {
            // SAFETY: `_n` stores a signed 64-bit native integer at `Field(blk, 1)`.
            let v = unsafe { ptr.add(1).cast::<i64>().read_unaligned() };
            if enc.options.compat == MarshalCompatMode::Compat32
                && !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&v)
            {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!("Marshal.Compat_32: nativeint {v} overflows 32 bits"),
                });
            }
            enc.payload.push(OP_CUSTOM_NATIVEINT);
            enc.payload.extend_from_slice(&v.to_be_bytes());
        }
        other => {
            // SAFETY: `ops` was checked non-null.
            let Some(ser_fn) = (unsafe { (*ops).serialize }) else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!(
                        "Marshal: unsupported custom block '{}'",
                        String::from_utf8_lossy(other)
                    ),
                });
            };
            let Ok(id_len_u16) = u16::try_from(other.len()) else {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: String::from("Marshal: custom identifier exceeds 65535 bytes"),
                });
            };
            // SAFETY: `ops` is a live `CustomOperations` table with valid NUL-terminated `identifier`.
            unsafe { register_custom_operations_table(ops) };
            // SAFETY: `blk` is a live `Custom_tag` block matching `ops`.
            let (custom_bytes, bsize_32, bsize_64) =
                unsafe { intext::run_custom_serialize_hook(ser_fn, blk.raw().cast_signed()) };
            if enc.options.compat == MarshalCompatMode::Compat32 && bsize_32 > u64::from(u32::MAX) {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!(
                        "Marshal.Compat_32: custom bsize_32 {bsize_32} overflows 32 bits"
                    ),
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
            let wire_len_u32 = u32::try_from(custom_bytes.len()).unwrap_or(0);
            enc.payload.push(OP_CUSTOM_GENERIC);
            enc.payload.extend_from_slice(&id_len_u16.to_be_bytes());
            enc.payload.extend_from_slice(other);
            enc.payload.extend_from_slice(&bsize_32.to_be_bytes());
            enc.payload.extend_from_slice(&bsize_64.to_be_bytes());
            enc.payload.extend_from_slice(&wire_len_u32.to_be_bytes());
            enc.payload.extend_from_slice(&custom_bytes);
        }
    }
    Ok(())
}

/// Encodes a `Closure_tag` (`247`) block when `MarshalClosureMode::AllowClosures` is active.
///
/// # Arguments
/// * `enc` - Active [`EncoderState`].
/// * `blk` - Live `Closure_tag` [`RuntimeValue`].
/// * `wosize_words` - Header word size of `blk`.
/// * `work` - Preorder DFS stack.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if closures are forbidden or `wosize_words < 2`.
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
    let wosize_u32 = u32::try_from(wosize_words).unwrap_or(2);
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
    register_code_pointer(code_word);
    let raw_info = arity_word >> 1;
    let packed_env_start = usize::try_from(raw_info >> 32).unwrap_or(0);
    let env_start = if packed_env_start >= 2 && packed_env_start <= wosize_usize {
        packed_env_start
    } else {
        2
    };
    if env_start == 2 {
        let env_len = wosize_u32.saturating_sub(2);
        enc.payload.push(OP_CLOSURE);
        enc.payload.extend_from_slice(&code_word.to_be_bytes());
        enc.payload.extend_from_slice(&arity_word.to_be_bytes());
        enc.payload.extend_from_slice(&env_len.to_be_bytes());
        push_fields_reverse(blk, wosize_words, 2, work)
    } else {
        let prefix_u32 = u32::try_from(env_start).unwrap_or(2);
        let env_len_u32 = u32::try_from(wosize_usize.saturating_sub(env_start)).unwrap_or(0);
        enc.payload.push(OP_CLOSURE_MULTI);
        enc.payload.extend_from_slice(&prefix_u32.to_be_bytes());
        let mut prev_was_infix_hdr = false;
        for idx in 0..env_start {
            // SAFETY: `idx < env_start <= wosize_usize`.
            let prefix_entry = unsafe { ptr.add(idx).read() };
            if prev_was_infix_hdr {
                if prefix_entry == 0 {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "marshal",
                        reason: String::from("Marshal: embedded Infix_tag has null code pointer"),
                    });
                }
                register_code_pointer(prefix_entry);
                prev_was_infix_hdr = false;
            } else if idx >= 2 && DecodedHeader::from_raw(prefix_entry).tag == BlockTag::Infix {
                prev_was_infix_hdr = true;
            }
            enc.payload.extend_from_slice(&prefix_entry.to_be_bytes());
        }
        enc.payload.extend_from_slice(&env_len_u32.to_be_bytes());
        push_fields_reverse(blk, wosize_words, env_start, work)
    }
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
            enc.payload.push(OP_ATOM);
            enc.payload.push(tag_byte);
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
        enc.payload.push(OP_BACKREF);
        enc.payload.extend_from_slice(&rel_ofs.to_be_bytes());
        return Ok(());
    }
    let wosize_u32 = u32::try_from(hdr.wosize_words).unwrap_or(u32::MAX);
    match hdr.tag {
        BlockTag::Forward => {
            // SAFETY: `blk` is a live `Forward_tag` block (`wosize >= 1`).
            work.push(unsafe { blk.shortcut_forward()? });
        }
        BlockTag::String => {
            // SAFETY: `blk` has `String_tag`.
            let bytes = unsafe { blk.string_bytes()? };
            let len_u32 = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            enc.payload.push(OP_STRING);
            enc.payload.extend_from_slice(&len_u32.to_be_bytes());
            enc.payload.extend_from_slice(bytes);
        }
        BlockTag::Double => {
            // SAFETY: `blk` has `Double_tag`.
            let d = unsafe { blk.read_double()? };
            enc.payload.push(OP_DOUBLE);
            enc.payload.extend_from_slice(&d.to_bits().to_be_bytes());
        }
        BlockTag::DoubleArray => {
            enc.payload.push(OP_DOUBLE_ARRAY);
            enc.payload.extend_from_slice(&wosize_u32.to_be_bytes());
            let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
            let mut idx = 0_usize;
            while idx < len {
                // SAFETY: `idx < len` on `Double_array_tag` block `blk`.
                let d = unsafe { blk.read_double_field(idx)? };
                enc.payload.extend_from_slice(&d.to_bits().to_be_bytes());
                idx = idx.saturating_add(1);
            }
        }
        BlockTag::Custom => {
            // SAFETY: `blk` has `Custom_tag`.
            unsafe { encode_custom_block(enc, blk)? };
        }
        BlockTag::Object => {
            enc.payload.push(OP_OBJECT);
            enc.payload.extend_from_slice(&wosize_u32.to_be_bytes());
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
            enc.payload.push(OP_BLOCK);
            enc.payload.push(tag_byte);
            enc.payload.extend_from_slice(&wosize_u32.to_be_bytes());
            push_fields_reverse(blk, hdr.wosize_words, 0, work)?;
        }
    }
    Ok(())
}

/// Encodes an interior `Infix_tag` (`249`) closure pointer by emitting `OP_INFIX` + word offset + enclosing `Closure_tag`.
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
    enc.payload.push(OP_INFIX);
    enc.payload.extend_from_slice(&ofs_u32.to_be_bytes());
    work.push(enclosing);
    Ok(())
}

/// Pushes fields `start_idx .. wosize_words` of `blk` onto `work` in reverse order for preorder DFS.
///
/// # Arguments
/// * `blk` - Live structured/object/closure block.
/// * `wosize_words` - Total word count of `blk`.
/// * `start_idx` - First scanned field index (`0` for blocks/objects, `2` for closures).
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
            let imm = v.to_int63()?.raw();
            if enc.options.compat == MarshalCompatMode::Compat32
                && !(COMPAT32_MIN_INT..=COMPAT32_MAX_INT).contains(&imm)
            {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!("Marshal.Compat_32: immediate {imm} overflows 31-bit int"),
                });
            }
            enc.payload.push(OP_IMM63);
            enc.payload.extend_from_slice(&imm.to_be_bytes());
            continue;
        }
        // SAFETY: `v` is a live heap block.
        unsafe { encode_heap_block(&mut enc, v, &mut work)? };
    }

    let dlen32 = u32::try_from(enc.payload.len()).unwrap_or(u32::MAX);
    let wh32 = u32::try_from(enc.whsize_64).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(MARSHAL_HEADER_BYTES.saturating_add(enc.payload.len()));
    out.extend_from_slice(&MARSHAL_MAGIC_SMALL.to_be_bytes());
    out.extend_from_slice(&dlen32.to_be_bytes());
    out.extend_from_slice(&enc.num_objects.to_be_bytes());
    out.extend_from_slice(&wh32.to_be_bytes());
    out.extend_from_slice(&wh32.to_be_bytes());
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

/// Pending child slot inside an already-allocated parent block during iterative deserialization.
#[derive(Clone, Copy)]
struct PendingSlot {
    /// Parent heap block awaiting field initialization.
    parent: RuntimeValue,
    /// Raw word index inside `parent` (`0..wosize`).
    word_index: usize,
    /// When `true` (`Field(obj, 1)` of `Object_tag = 248`), replaces the serialized `oid` with [`fresh_oo_id`].
    refresh_oo_id: bool,
}

/// Mutable bounds-checked reader and object back-reference table for `OSEC-2026-23` deserialization.
struct DecoderState<'a> {
    /// Frame payload slice (`buf[ofs + 20 .. ofs + 20 + data_len]`).
    payload: &'a [u8],
    /// Current byte cursor inside `payload`.
    cursor: usize,
    /// Declared `num_objects` from the validated 20-byte header.
    declared_objects: usize,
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
    while op == OP_INFIX {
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
            reason: String::from("Marshal OP_INFIX target is immediate, expected Closure_tag"),
        });
    }
    // SAFETY: `base_val` was just allocated or looked up in `dec.objects` inside `MajorHeap`.
    let base_hdr = unsafe { base_val.read_header()? };
    let base_wosize = usize::try_from(base_hdr.wosize_words).unwrap_or(0);
    if base_hdr.tag != BlockTag::Closure || infix_offset.saturating_add(1) >= base_wosize {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("Marshal OP_INFIX target out of bounds of Closure_tag block"),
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
            reason: String::from("Marshal OP_INFIX embedded header mismatch (OSEC-2026-23)"),
        });
    }
    // SAFETY: `infix_offset < base_wosize` points to field 0 of the embedded `Infix_tag` closure.
    RuntimeValue::from_block_ptr(unsafe { base_ptr.add(infix_offset) })
}

/// Decodes a non-`OP_INFIX` wire opcode from `dec` into `heap`.
///
/// # Arguments
/// * `op` - Non-infix wire opcode byte.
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
        OP_IMM63 => {
            let raw_i64 = dec.next_u64()?.cast_signed();
            let int63 = OcamlInt63::new(raw_i64).map_err(|_| OlangError::RuntimeFault {
                subsystem: "marshal",
                reason: format!("immediate {raw_i64} out of 63-bit OCaml int range (OSEC-2026-23)"),
            })?;
            Ok(RuntimeValue::from_int63(int63))
        }
        OP_ATOM => {
            let tag_byte = dec.read_u8()?;
            if tag_byte >= CONT_TAG_BYTE {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!("invalid Marshal atom tag {tag_byte} (OSEC-2026-23)"),
                });
            }
            Ok(RuntimeValue::atom(BlockTag::from_byte(tag_byte)))
        }
        OP_STRING => {
            let byte_len = usize::try_from(dec.next_u32()?).unwrap_or(0);
            let _ = compute_string_layout(byte_len)?;
            dec.ensure_object_budget()?;
            let bytes = dec.next_bytes(byte_len)?;
            let s = heap.alloc_string(bytes)?;
            dec.push_object(s);
            Ok(s)
        }
        OP_DOUBLE => {
            dec.ensure_object_budget()?;
            let bits = dec.next_u64()?;
            let d = heap.alloc_double(f64::from_bits(bits))?;
            dec.push_object(d);
            Ok(d)
        }
        OP_DOUBLE_ARRAY => decode_double_array(dec, heap),
        OP_CUSTOM_INT32 => {
            dec.ensure_object_budget()?;
            let n = dec.next_u32()?.cast_signed();
            let b = alloc_boxed_int32(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        OP_CUSTOM_INT64 => {
            dec.ensure_object_budget()?;
            let n = dec.next_u64()?.cast_signed();
            let b = alloc_boxed_int64(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        OP_CUSTOM_NATIVEINT => {
            dec.ensure_object_budget()?;
            let n = dec.next_u64()?.cast_signed();
            let b = alloc_boxed_nativeint(heap, n)?;
            dec.push_object(b);
            Ok(b)
        }
        OP_CUSTOM_GENERIC => decode_custom_generic(dec, heap),
        OP_BACKREF => {
            let rel = usize::try_from(dec.next_u32()?).unwrap_or(0);
            (rel >= 1)
                .then(|| dec.objects.len().checked_sub(rel))
                .flatten()
                .and_then(|idx| dec.objects.get(idx).copied())
                .ok_or_else(|| OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!(
                        "Marshal out-of-bounds back-reference rel={rel} with {} live objects (OSEC-2026-23)",
                        dec.objects.len()
                    ),
                })
        }
        OP_BLOCK | OP_OBJECT | OP_CLOSURE | OP_CLOSURE_MULTI => {
            decode_compound_block(op, dec, heap, pending)
        }
        other => Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("unknown Marshal wire opcode 0x{other:02x} (OSEC-2026-23)"),
        }),
    }
}

/// Decodes a user-registered `Custom_tag` block (`OP_CUSTOM_GENERIC`) via `CustomOperations::deserialize`.
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Newly allocated and deserialized `Custom_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on unknown custom identifier, missing `deserialize`, size mismatch,
/// or `OSEC-2026-23` truncation.
fn decode_custom_generic<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let id_hi = dec.read_u8()?;
    let id_lo = dec.read_u8()?;
    let id_len = usize::from(u16::from_be_bytes([id_hi, id_lo]));
    let id_bytes = dec.next_bytes(id_len)?;
    let _bsize_32 = dec.next_u64()?;
    let bsize_64 = dec.next_u64()?;
    let wire_len = usize::try_from(dec.next_u32()?).unwrap_or(0);
    let max_u64 = u64::try_from(MAX_MARSHAL_DATA_BYTES).unwrap_or(0);
    if bsize_64 > max_u64 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("custom block bsize_64={bsize_64} exceeds MAX_MARSHAL_DATA_BYTES"),
        });
    }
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
    dec.ensure_object_budget()?;
    let custom_wire = dec.next_bytes(wire_len)?;
    let payload_bytes = usize::try_from(bsize_64).unwrap_or(0);
    let payload_words = payload_bytes.saturating_add(7) / 8;
    let total_words = payload_words.saturating_add(1);
    let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(1))?;
    let blk = heap.alloc_shr(wosize, BlockTag::Custom, 0, None)?;
    let ptr = blk.as_block_ptr()?;
    let ops_raw = u64::try_from(ops_ptr.expose_provenance()).unwrap_or(0);
    // SAFETY: `blk` was allocated with `1 + payload_words` zeroed 64-bit words.
    let reported_bsize = unsafe {
        ptr.write(ops_raw);
        intext::run_custom_deserialize_hook(deser_fn, custom_wire, ptr.add(1).cast::<c_void>())?
    };
    if reported_bsize > bsize_64 {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!(
                "custom deserialize wrote {reported_bsize} bytes into bsize_64={bsize_64} (OSEC-2026-23)"
            ),
        });
    }
    dec.push_object(blk);
    Ok(blk)
}

/// Decodes a `Double_array_tag` (`254`) block after verifying `count * 8 <= remaining_bytes` (`OSEC-2026-23`).
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
///
/// # Returns
/// Allocated `Double_array_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on zero/overflowing count or truncated payload.
fn decode_double_array<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
) -> OlangResult<RuntimeValue> {
    let count = usize::try_from(dec.next_u32()?).unwrap_or(0);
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
        let d = f64::from_bits(u64::from_be_bytes(chunk));
        // SAFETY: `arr` was just allocated with `count == chunks.len()` `Double_array_tag` words.
        unsafe { arr.write_double_field(idx, d)? };
    }
    dec.push_object(arr);
    Ok(arr)
}

/// Decodes `OP_BLOCK`, `OP_OBJECT`, or `OP_CLOSURE`, pre-validating `wosize` and `num_objects` (`OSEC-2026-23`).
///
/// # Arguments
/// * `op` - Compound opcode (`OP_BLOCK`, `OP_OBJECT`, or `OP_CLOSURE`).
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - DFS slot stack receiving child field slots in reverse order.
///
/// # Returns
/// Newly allocated compound [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid tag, zero/excessive `wosize`, or exhausted object budget.
fn decode_compound_block<M: OsMemoryPort>(
    op: u8,
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    match op {
        OP_BLOCK => {
            let tag_byte = dec.read_u8()?;
            let count = usize::try_from(dec.next_u32()?).unwrap_or(0);
            if tag_byte >= CONT_TAG_BYTE || count == 0 || count > MAX_MARSHAL_BLOCK_WOSIZE {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!(
                        "invalid Marshal block tag={tag_byte} wosize={count} (OSEC-2026-23)"
                    ),
                });
            }
            dec.ensure_object_budget()?;
            let wosize = Wosize::new(u64::try_from(count).unwrap_or(0))?;
            let blk = heap.alloc_shr(
                wosize,
                BlockTag::from_byte(tag_byte),
                RuntimeValue::UNIT.raw(),
                None,
            )?;
            dec.push_object(blk);
            enqueue_pending_slots(blk, 0, count, false, pending);
            Ok(blk)
        }
        OP_OBJECT => {
            let count = usize::try_from(dec.next_u32()?).unwrap_or(0);
            if !(2..=MAX_MARSHAL_BLOCK_WOSIZE).contains(&count) {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: format!("invalid Marshal Object_tag wosize={count} (OSEC-2026-23)"),
                });
            }
            dec.ensure_object_budget()?;
            let wosize = Wosize::new(u64::try_from(count).unwrap_or(0))?;
            let blk = heap.alloc_shr(wosize, BlockTag::Object, RuntimeValue::UNIT.raw(), None)?;
            dec.push_object(blk);
            enqueue_pending_slots(blk, 0, count, true, pending);
            Ok(blk)
        }
        OP_CLOSURE => {
            let code_word = dec.next_u64()?;
            let arity_word = dec.next_u64()?;
            let env_len = usize::try_from(dec.next_u32()?).unwrap_or(0);
            if !is_registered_code_pointer(code_word)
                || arity_word == 0
                || env_len > MAX_MARSHAL_BLOCK_WOSIZE
            {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: String::from(
                        "invalid or unregistered Marshal Closure_tag header (OSEC-2026-23)",
                    ),
                });
            }
            dec.ensure_object_budget()?;
            let total_words = env_len.saturating_add(2);
            let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(2))?;
            let blk = heap.alloc_shr(wosize, BlockTag::Closure, RuntimeValue::UNIT.raw(), None)?;
            let ptr = blk.as_block_ptr()?;
            // SAFETY: `blk` has `total_words >= 2` words.
            unsafe {
                ptr.write(code_word);
                ptr.add(1).write(arity_word);
            }
            dec.push_object(blk);
            enqueue_pending_slots(blk, 2, total_words, false, pending);
            Ok(blk)
        }
        _ => decode_multi_closure_block(dec, heap, pending),
    }
}

/// Decodes a multi-entry `Closure_tag` block containing embedded `Infix_tag` headers (`OP_CLOSURE_MULTI`),
/// validating every code pointer against the registered code table prior to allocation (`OSEC-2026-23`).
///
/// # Arguments
/// * `dec` - Active [`DecoderState`].
/// * `heap` - Target [`MajorHeap`].
/// * `pending` - DFS slot stack receiving captured environment slots.
///
/// # Returns
/// Newly allocated multi-entry `Closure_tag` [`RuntimeValue`].
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] on invalid prefix/environment sizes or unregistered code pointers.
fn decode_multi_closure_block<M: OsMemoryPort>(
    dec: &mut DecoderState<'_>,
    heap: &mut MajorHeap<M>,
    pending: &mut Vec<PendingSlot>,
) -> OlangResult<RuntimeValue> {
    let prefix_words = usize::try_from(dec.next_u32()?).unwrap_or(0);
    if !(3..=MAX_MARSHAL_BLOCK_WOSIZE).contains(&prefix_words) {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: format!("invalid multi-closure prefix_words={prefix_words} (OSEC-2026-23)"),
        });
    }
    let prefix_bytes = dec.next_bytes(prefix_words.saturating_mul(8))?;
    let env_len = usize::try_from(dec.next_u32()?).unwrap_or(0);
    if env_len > MAX_MARSHAL_BLOCK_WOSIZE {
        return Err(OlangError::RuntimeFault {
            subsystem: "marshal",
            reason: String::from("multi-closure env_len exceeds MAX_MARSHAL_BLOCK_WOSIZE"),
        });
    }
    let (chunks, _) = prefix_bytes.as_chunks::<8>();
    let mut prev_was_infix_hdr = false;
    for (idx, &chunk) in chunks.iter().enumerate() {
        let word = u64::from_be_bytes(chunk);
        if idx == 0 || prev_was_infix_hdr {
            if !is_registered_code_pointer(word) {
                return Err(OlangError::RuntimeFault {
                    subsystem: "marshal",
                    reason: String::from(
                        "unregistered code pointer in multi-entry Closure_tag (OSEC-2026-23)",
                    ),
                });
            }
            prev_was_infix_hdr = false;
        } else if idx >= 2 && DecodedHeader::from_raw(word).tag == BlockTag::Infix {
            prev_was_infix_hdr = true;
        }
    }
    dec.ensure_object_budget()?;
    let total_words = prefix_words.saturating_add(env_len);
    let wosize = Wosize::new(u64::try_from(total_words).unwrap_or(3))?;
    let blk = heap.alloc_shr(wosize, BlockTag::Closure, RuntimeValue::UNIT.raw(), None)?;
    let ptr = blk.as_block_ptr()?;
    for (idx, &chunk) in chunks.iter().enumerate() {
        // SAFETY: `idx < prefix_words <= total_words`.
        unsafe { ptr.add(idx).write(u64::from_be_bytes(chunk)) };
    }
    dec.push_object(blk);
    enqueue_pending_slots(blk, prefix_words, total_words, false, pending);
    Ok(blk)
}

/// Pushes child slots `start .. end` onto `pending` in reverse order so slot `start` is decoded first.
///
/// # Arguments
/// * `parent` - Newly allocated compound block [`RuntimeValue`].
/// * `start` - First child word index (`0`, `2`, or `prefix_words`).
/// * `end` - Exclusive upper child word index (`wosize`).
/// * `is_object` - `true` when `parent` has `Object_tag` (`248`) so `Field(parent, 1)` receives [`fresh_oo_id`].
/// * `pending` - Destination DFS slot stack.
fn enqueue_pending_slots(
    parent: RuntimeValue,
    start: usize,
    end: usize,
    is_object: bool,
    pending: &mut Vec<PendingSlot>,
) {
    let mut idx = end;
    while idx > start {
        idx = idx.saturating_sub(1);
        pending.push(PendingSlot {
            parent,
            word_index: idx,
            refresh_oo_id: is_object && idx == 1,
        });
    }
}

/// Deserializes a value from `buf[ofs ..]` into `heap`, enforcing all **OCaml 5.5.2 `OSEC-2026-23`**
/// header, payload, object-count, string/array length, and back-reference bounds checks prior to allocation.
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
        objects: Vec::with_capacity(hdr.num_objects.min(1024)),
    };
    let mut pending: Vec<PendingSlot> = Vec::new();
    let root = decode_one_item(&mut dec, heap, &mut pending)?;

    while let Some(slot) = pending.pop() {
        let child = decode_one_item(&mut dec, heap, &mut pending)?;
        let stored = if slot.refresh_oo_id {
            RuntimeValue::from_i64_wrapping(fresh_oo_id())
        } else {
            child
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
