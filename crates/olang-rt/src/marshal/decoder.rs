// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `OSEC-2026-23`-hardened iterative explicit-stack `Marshal` graph decoder (`unmarshal_from_slice`).

use super::{
    CODE_BLOCK32, CODE_BLOCK64, CODE_CODEPOINTER, CODE_CUSTOM, CODE_CUSTOM_FIXED, CODE_CUSTOM_LEN,
    CODE_DOUBLE_ARRAY8_BIG, CODE_DOUBLE_ARRAY8_LITTLE, CODE_DOUBLE_ARRAY32_BIG,
    CODE_DOUBLE_ARRAY32_LITTLE, CODE_DOUBLE_ARRAY64_BIG, CODE_DOUBLE_ARRAY64_LITTLE,
    CODE_DOUBLE_BIG, CODE_DOUBLE_LITTLE, CODE_INFIXPOINTER, CODE_INT8, CODE_INT16, CODE_INT32,
    CODE_INT64, CODE_SHARED8, CODE_SHARED16, CODE_SHARED32, CODE_SHARED64, CODE_STRING8,
    CODE_STRING32, CODE_STRING64, MARSHAL_HEADER_BYTES, MAX_MARSHAL_BLOCK_WOSIZE,
    MarshalCodeDigest, alloc_boxed_int32, alloc_boxed_int64, alloc_boxed_nativeint, fresh_oo_id,
    intext, lookup_custom_operations_by_id, parse_header, read_be_u16, read_be_u32, read_be_u64,
    resolve_digest_offset_to_code_pointer,
};
use crate::compare::CustomOperations;
use crate::gc_major::MajorHeap;
use crate::ports::OsMemoryPort;
use crate::value::{
    CLOSURE_TAG_BYTE, CONT_TAG_BYTE, DecodedHeader, OBJECT_TAG_BYTE, RuntimeValue,
    compute_string_layout,
};
use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{BlockTag, OcamlInt63, Wosize};
use std::ffi::c_void;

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
