// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Sharing-aware prefix-compressed `intext` `Marshal` graph encoder (`marshal_to_vec`, `marshal_to_buffer`).

use super::{
    CODE_BLOCK32, CODE_BLOCK64, CODE_CODEPOINTER, CODE_CUSTOM_FIXED, CODE_CUSTOM_LEN,
    CODE_DOUBLE_ARRAY8_NATIVE, CODE_DOUBLE_ARRAY32_NATIVE, CODE_DOUBLE_NATIVE, CODE_INFIXPOINTER,
    CODE_INT8, CODE_INT16, CODE_INT32, CODE_INT64, CODE_SHARED8, CODE_SHARED16, CODE_SHARED32,
    CODE_STRING8, CODE_STRING32, COMPAT32_MAX_INT, COMPAT32_MAX_WOSIZE, COMPAT32_MIN_INT,
    MARSHAL_HEADER_BYTES, MAX_MARSHAL_DATA_BYTES, MarshalClosureMode, MarshalCodeDigest,
    MarshalCompatMode, MarshalOptions, MarshalSharingMode, PREFIX_SMALL_BLOCK, PREFIX_SMALL_INT,
    PREFIX_SMALL_STRING, encode_small_header, intext, register_code_pointer,
    register_custom_operations_table, resolve_code_pointer_to_digest_offset,
};
use crate::compare::CustomOperations;
use crate::domain::AbiPtr64;
use crate::value::{CLOSURE_TAG_BYTE, CONT_TAG_BYTE, DecodedHeader, OBJECT_TAG_BYTE, RuntimeValue};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::BlockTag;
use std::collections::BTreeMap;
use std::ffi::CStr;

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
            // SAFETY: `_i` stores its `i32` payload in the low-order 32 bits of `Field(blk, 1)`.
            let v = unsafe { super::read_boxed_int32_payload(ptr) };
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
