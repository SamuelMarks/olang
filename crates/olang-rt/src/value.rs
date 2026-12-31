// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Uniform 64-bit OCaml 5.5.2 runtime value kernel (`RuntimeValue`).
//!
//! Wraps [`OcamlInt63`], [`GcHeaderWord`], [`BlockTag`], [`GcColor`], [`Wosize`],
//! [`ClosureArity`], and [`PolyVariantTagHash`] with validated header/field helpers for
//! structured blocks (`0..=245`), `Lazy_tag` (`246`), `Closure_tag` (`247`), `Object_tag` (`248`),
//! `Infix_tag` (`249`), `Forward_tag` (`250`), `Abstract_tag` (`251`), `String_tag` (`252`),
//! `Double_tag` (`253`), `Double_array_tag` (`254`), and `Custom_tag` (`255`).

use std::sync::OnceLock;

use olang_error::{OlangError, OlangResult};
use olang_types::ocaml_abi::{
    BlockTag, ClosureArity, GcColor, GcHeaderWord, OcamlInt63, PolyVariantTagHash, Wosize,
};

/// Structured block tag marking an in-flight or failed `Lazy.t` suspension (`Forcing_tag = 244`).
pub const FORCING_TAG_BYTE: u8 = 244;
/// Continuation fiber block tag (`Cont_tag = 245`).
pub const CONT_TAG_BYTE: u8 = 245;
/// Unevaluated lazy thunk block tag (`Lazy_tag = 246`).
pub const LAZY_TAG_BYTE: u8 = 246;
/// Function closure block tag (`Closure_tag = 247`).
pub const CLOSURE_TAG_BYTE: u8 = 247;
/// Object instance block tag (`Object_tag = 248`).
pub const OBJECT_TAG_BYTE: u8 = 248;
/// Mutually recursive interior closure block tag (`Infix_tag = 249`).
pub const INFIX_TAG_BYTE: u8 = 249;
/// Forced lazy forwarding pointer block tag (`Forward_tag = 250`).
pub const FORWARD_TAG_BYTE: u8 = 250;
/// Unscanned abstract payload block tag (`Abstract_tag = No_scan_tag = 251`).
pub const NO_SCAN_TAG_BYTE: u8 = 251;
/// Padded byte/string payload block tag (`String_tag = 252`).
pub const STRING_TAG_BYTE: u8 = 252;
/// Boxed 64-bit IEEE-754 float block tag (`Double_tag = 253`).
pub const DOUBLE_TAG_BYTE: u8 = 253;
/// Unboxed flat float array block tag (`Double_array_tag = 254`).
pub const DOUBLE_ARRAY_TAG_BYTE: u8 = 254;
/// Custom operations block tag (`Custom_tag = 255`).
pub const CUSTOM_TAG_BYTE: u8 = 255;

/// Preallocated zero-length `Atom(tag)` table (`257` words so `&table[tag + 1]` has header at `ptr[-1]`).
static ATOM_WORDS: OnceLock<[u64; 257]> = OnceLock::new();

/// Private static 2-word `[header, field0]` sentinel atom (`GcColor::Three`, `wosize = 0`, `AbstractNoScan`)
/// representing an empty inline `Weak` or `Ephemeron` slot (`caml_ephe_none`), distinct from every
/// user-constructible immediate or `Atom(tag)` value.
static EPHE_NONE_ATOM: [u64; 2] = [(3_u64 << 8) | 0x00FB_u64, 0_u64];

/// Returns the collision-free raw 64-bit word marking an empty inline `Weak` or `Ephemeron` slot.
///
/// # Returns
/// Raw 64-bit pointer to `EPHE_NONE_ATOM[1]` (`LSB == 0`, never allocated or returned by `RuntimeValue::atom`).
#[must_use]
pub fn ephe_none_sentinel_raw() -> u64 {
    // SAFETY: `EPHE_NONE_ATOM` has 2 static `u64` elements; `as_ptr().add(1)` points to `EPHE_NONE_ATOM[1]`.
    let ptr = unsafe { EPHE_NONE_ATOM.as_ptr().add(1) };
    u64::try_from(ptr.addr()).unwrap_or(0)
}

/// Returns a reference to the initialized 257-word static `Atom` table.
///
/// # Returns
/// Reference to `[u64; 257]` where index `t` (`0..=255`) holds header `(color = Three, wosize = 0, tag = t)`.
fn atom_table() -> &'static [u64; 257] {
    ATOM_WORDS.get_or_init(|| {
        std::array::from_fn(|idx| {
            u8::try_from(idx).map_or(0_u64, |tag_byte| {
                (GcColor::Three.to_bits() << 8) | u64::from(tag_byte)
            })
        })
    })
}

/// Decoded 64-bit OCaml heap block header components (`[wosize:54 | color:2 | tag:8]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedHeader {
    /// Payload word count (`0..=(1 << 54) - 1`).
    pub wosize_words: u64,
    /// 2-bit GC mark/generation color.
    pub color: GcColor,
    /// 8-bit [`BlockTag`].
    pub tag: BlockTag,
}

impl DecodedHeader {
    /// Decodes a raw 64-bit header word stored at `block_ptr[-1]`.
    ///
    /// # Arguments
    /// * `raw` - Packed 64-bit header word.
    ///
    /// # Returns
    /// Unpacked [`DecodedHeader`].
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        let wosize_words = raw >> 10;
        let [tag_byte, color_byte, ..] = raw.to_le_bytes();
        Self {
            wosize_words,
            color: GcColor::from_low_two_bits(color_byte),
            tag: BlockTag::from_byte(tag_byte),
        }
    }

    /// Re-encodes this header with a new [`GcColor`] while preserving `wosize_words` and `tag`.
    ///
    /// # Arguments
    /// * `new_color` - Replacement 2-bit GC color.
    ///
    /// # Returns
    /// Packed 64-bit header word.
    #[must_use]
    pub fn with_color_raw(self, new_color: GcColor) -> u64 {
        (self.wosize_words << 10) | (new_color.to_bits() << 8) | u64::from(self.tag.to_byte())
    }

    /// Re-encodes this header with a new [`BlockTag`] while preserving `wosize_words` and `color`.
    ///
    /// # Arguments
    /// * `new_tag` - Replacement 8-bit [`BlockTag`].
    ///
    /// # Returns
    /// Packed 64-bit header word.
    #[must_use]
    pub fn with_tag_raw(self, new_tag: BlockTag) -> u64 {
        (self.wosize_words << 10) | (self.color.to_bits() << 8) | u64::from(new_tag.to_byte())
    }

    /// Returns whether this block contains GC-scanned OCaml `RuntimeValue` fields (`tag < 251`).
    ///
    /// # Returns
    /// `true` if `tag.to_byte() < NO_SCAN_TAG_BYTE`.
    #[must_use]
    pub const fn is_scannable(self) -> bool {
        self.tag.to_byte() < NO_SCAN_TAG_BYTE
    }

    /// Computes the exclusive upper word index `[2 .. limit)` within which embedded `Infix_tag` (`249`)
    /// headers may appear inside a `Closure_tag` (`247`) block at `base_ptr`.
    ///
    /// Captured environment slots `[env_start .. wosize)` hold arbitrary OCaml [`RuntimeValue`]s
    /// (including negative immediates such as `Val_int(-4) = 0xFFFF_FFFF_FFFF_FFF9` whose low byte
    /// `0xF9 == 249` numerically matches `Infix_tag`) and must never be skipped as `Infix_tag` headers.
    ///
    /// # Arguments
    /// * `base_ptr` - Non-null field-0 pointer of the heap block described by `self`.
    ///
    /// # Returns
    /// Exclusive word-index upper bound (`0` when `self.tag != BlockTag::Closure` or `wosize < 4`).
    ///
    /// # Safety
    /// Caller must ensure `base_ptr` points to at least `self.wosize_words` readable `u64` words
    /// whenever `self.tag == BlockTag::Closure && self.wosize_words >= 4`.
    #[must_use]
    #[inline]
    pub unsafe fn closure_infix_scan_limit(self, base_ptr: *const u64) -> usize {
        let len = usize::try_from(self.wosize_words).unwrap_or(0);
        if self.tag != BlockTag::Closure || len < 4 {
            return 0;
        }
        // SAFETY: `self.tag == BlockTag::Closure` and `len >= 4`, so `base_ptr.add(1)` (`closinfo`) is readable.
        let closinfo = unsafe { base_ptr.add(1).read() };
        let packed_env_start = usize::try_from(((closinfo >> 1) >> 32) & 0x1FFF_FFFF).unwrap_or(0);
        if (2..=len).contains(&packed_env_start) {
            packed_env_start
        } else if (closinfo & (1_u64 << 62)) != 0 {
            2
        } else {
            len.saturating_sub(1)
        }
    }

    /// Tests whether `raw_word` at `idx` inside a `Closure_tag` block of payload length `len`
    /// (`infix_limit` from [`Self::closure_infix_scan_limit`]) is an embedded `Infix_tag` (`249`) header.
    ///
    /// # Arguments
    /// * `raw_word` - Candidate 64-bit word read from `base_ptr.add(idx)`.
    /// * `idx` - Zero-based payload word index inside the `Closure_tag` block.
    /// * `len` - Payload `wosize` word count of the enclosing `Closure_tag` block.
    /// * `infix_limit` - Exclusive upper word index returned by [`Self::closure_infix_scan_limit`].
    ///
    /// # Returns
    /// `true` iff `idx` lies in `2..infix_limit` and `raw_word` is a `GcColor::Zero` `Infix_tag` header
    /// with `1 <= wosize <= len`.
    #[must_use]
    #[inline]
    pub fn is_embedded_infix_header_at(
        raw_word: u64,
        idx: usize,
        len: usize,
        infix_limit: usize,
    ) -> bool {
        if !(2..infix_limit).contains(&idx) {
            return false;
        }
        let sub = Self::from_raw(raw_word);
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        sub.tag == BlockTag::Infix
            && sub.color == GcColor::Zero
            && (1..=len_u64).contains(&sub.wosize_words)
    }
}

/// Computes the word count (`wosize`) and trailing pad byte required for an OCaml `String_tag` of `byte_len` bytes.
///
/// Per `specs/08-runtime-representation-and-ffi.md`, a string of `L` bytes occupies
/// `wosize = (L + 8) / 8` 64-bit words (`>= 1`), with the final byte storing `wosize * 8 - 1 - L`.
///
/// # Arguments
/// * `byte_len` - Exact logical string byte length.
///
/// # Returns
/// Tuple `(Wosize, pad_byte)` where `pad_byte` lies in `0..=7`.
///
/// # Errors
/// Returns [`OlangError::IntegerOutOfRange`] if `byte_len` overflows [`Wosize::MAX`].
pub fn compute_string_layout(byte_len: usize) -> OlangResult<(Wosize, u8)> {
    let len_u64 = u64::try_from(byte_len).unwrap_or(u64::MAX);
    let total_with_nul = len_u64
        .checked_add(8)
        .ok_or_else(|| OlangError::IntegerOutOfRange {
            value_repr: byte_len.to_string(),
            bounds: "string byte_len + 8 <= u64::MAX",
        })?;
    let wosize_words = total_with_nul / 8;
    let wosize = Wosize::new(wosize_words)?;
    let total_cap = wosize_words.saturating_mul(8);
    let pad_u64 = total_cap.saturating_sub(1).saturating_sub(len_u64);
    let [pad_byte, ..] = pad_u64.to_le_bytes();
    Ok((wosize, pad_byte))
}

/// Uniform 64-bit OCaml 5 runtime value: LSB `1` for tagged immediates, LSB `0` for heap block pointers.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RuntimeValue(u64);

impl RuntimeValue {
    /// OCaml `()` unit / `false` / `[]` / `None` immediate constant (`Val_int(0) == 1`).
    pub const UNIT: Self = Self(1);
    /// OCaml `false` boolean immediate (`Val_int(0) == 1`).
    pub const FALSE: Self = Self(1);
    /// OCaml `true` boolean immediate (`Val_int(1) == 3`).
    pub const TRUE: Self = Self(3);
    /// OCaml empty list `[]` immediate (`Val_int(0) == 1`).
    pub const EMPTY_LIST: Self = Self(1);
    /// OCaml `None` option immediate (`Val_int(0) == 1`).
    pub const NONE: Self = Self(1);

    /// Wraps a raw 64-bit word directly as a [`RuntimeValue`].
    ///
    /// # Arguments
    /// * `raw` - Raw 64-bit OCaml word.
    ///
    /// # Returns
    /// Corresponding [`RuntimeValue`].
    #[must_use]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the underlying 64-bit word.
    ///
    /// # Returns
    /// Raw 64-bit word.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Encodes a validated 63-bit signed integer [`OcamlInt63`] into a tagged [`RuntimeValue`].
    ///
    /// # Arguments
    /// * `val` - Validated 63-bit OCaml integer.
    ///
    /// # Returns
    /// Tagged immediate `((val << 1) | 1)`.
    #[must_use]
    pub const fn from_int63(val: OcamlInt63) -> Self {
        Self(val.encode_tagged_word())
    }

    /// Encodes a signed `i64` by wrapping to 63 bits (`((n << 1) | 1)`).
    ///
    /// # Arguments
    /// * `val` - Signed 64-bit integer wrapped modulo `2^63`.
    ///
    /// # Returns
    /// Tagged immediate [`RuntimeValue`].
    #[must_use]
    pub const fn from_i64_wrapping(val: i64) -> Self {
        Self::from_int63(OcamlInt63::from_wrapping_i64(val))
    }

    /// Encodes a nullary polymorphic variant constructor hash into a tagged [`RuntimeValue`].
    ///
    /// # Arguments
    /// * `hash` - 31-bit [`PolyVariantTagHash`].
    ///
    /// # Returns
    /// Tagged immediate [`RuntimeValue`].
    #[must_use]
    pub fn from_poly_variant_hash(hash: PolyVariantTagHash) -> Self {
        Self(hash.to_tagged_word())
    }

    /// Encodes a boolean predicate into [`Self::TRUE`] or [`Self::FALSE`].
    ///
    /// # Arguments
    /// * `flag` - Boolean value to encode.
    ///
    /// # Returns
    /// [`Self::TRUE`] (`3`) or [`Self::FALSE`] (`1`).
    #[must_use]
    pub const fn from_bool(flag: bool) -> Self {
        if flag { Self::TRUE } else { Self::FALSE }
    }

    /// Returns the static zero-sized `Atom(tag)` block value for `wosize == 0` allocations.
    ///
    /// # Arguments
    /// * `tag` - 8-bit [`BlockTag`].
    ///
    /// # Returns
    /// Word-aligned pointer to the static zero-word atom for `tag`.
    #[must_use]
    pub fn atom(tag: BlockTag) -> Self {
        let tbl = atom_table();
        let idx = usize::from(tag.to_byte()).saturating_add(1);
        // SAFETY: `idx` is in `1..=256`, strictly within the 257-element static `ATOM_WORDS` array,
        // and `tbl[idx - 1]` holds the static `GcColor::Three` zero-size header word for `tag`.
        let field0_ptr = unsafe { tbl.as_ptr().add(idx) };
        Self(u64::try_from(field0_ptr.addr()).unwrap_or(0))
    }

    /// Constructs a heap-block [`RuntimeValue`] from a non-null 8-byte-aligned field-0 word pointer.
    ///
    /// # Arguments
    /// * `field0_ptr` - Pointer to `Field(block, 0)` (immediately preceded by header at `field0_ptr[-1]`).
    ///
    /// # Returns
    /// Block [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `field0_ptr` is null or not 8-byte aligned.
    pub fn from_block_ptr(field0_ptr: *mut u64) -> OlangResult<Self> {
        let addr = field0_ptr.addr();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "invalid heap block pointer 0x{addr:016x} (must be non-null and 8-byte aligned)"
                ),
            });
        }
        Ok(Self(u64::try_from(addr).unwrap_or(0)))
    }

    /// Tests whether this value is a tagged immediate (`LSB == 1`).
    ///
    /// # Returns
    /// `true` if `LSB == 1`.
    #[must_use]
    pub const fn is_immediate(self) -> bool {
        (self.0 & 1) != 0
    }

    /// Tests whether this value is a non-null word-aligned heap block pointer (`LSB == 0` and `!= 0`).
    ///
    /// # Returns
    /// `true` if `LSB == 0` and non-null.
    #[must_use]
    pub const fn is_block(self) -> bool {
        self.0 != 0 && self.0.trailing_zeros() >= 3
    }

    /// Decodes a tagged immediate [`RuntimeValue`] into [`OcamlInt63`].
    ///
    /// # Returns
    /// Validated [`OcamlInt63`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `self` is a heap block (`LSB == 0`).
    pub fn to_int63(self) -> OlangResult<OcamlInt63> {
        OcamlInt63::decode_tagged_word(self.0)
    }

    /// Returns the mutable field-0 `u64` pointer for a heap block [`RuntimeValue`].
    ///
    /// # Returns
    /// Validated `*mut u64` pointing to field 0.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is an immediate, null, or misaligned.
    pub fn as_block_ptr(self) -> OlangResult<*mut u64> {
        if !self.is_block() {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected aligned heap block pointer, found 0x{:016x}",
                    self.0
                ),
            });
        }
        let addr = usize::try_from(self.0).unwrap_or(0);
        Ok(std::ptr::with_exposed_provenance_mut::<u64>(addr))
    }

    /// Reads and decodes the 64-bit header word at `block_ptr[-1]`.
    ///
    /// # Returns
    /// [`DecodedHeader`] of this heap block.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a valid block pointer.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live OCaml heap block or static atom with a valid
    /// header word at `field0_ptr.sub(1)`.
    pub unsafe fn read_header(self) -> OlangResult<DecodedHeader> {
        let ptr = self.as_block_ptr()?;
        // SAFETY: Caller guarantees `ptr` is a live heap block field-0 pointer with header at `ptr[-1]`.
        let raw_hdr = unsafe { ptr.sub(1).read() };
        Ok(DecodedHeader::from_raw(raw_hdr))
    }

    /// Overwrites the 64-bit header word at `block_ptr[-1]`.
    ///
    /// # Arguments
    /// * `raw_hdr` - Packed 64-bit header word (e.g. from [`GcHeaderWord::raw`] or [`DecodedHeader`]).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a valid block pointer.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a mutable heap block (not a read-only static atom)
    /// and exclusive/synchronized header access is held.
    pub unsafe fn write_raw_header(self, raw_hdr: u64) -> OlangResult<()> {
        let ptr = self.as_block_ptr()?;
        // SAFETY: Caller guarantees `ptr[-1]` is a writable heap block header slot.
        unsafe { ptr.sub(1).write(raw_hdr) };
        Ok(())
    }

    /// Initializes a raw memory slice of `(wosize + 1)` 64-bit words starting at `header_ptr` as an OCaml block.
    ///
    /// # Arguments
    /// * `header_ptr` - 8-byte-aligned pointer to the header word (`field0_ptr` will be `header_ptr.add(1)`).
    /// * `header` - Packed [`GcHeaderWord`] encoding `(wosize, color, tag)`.
    /// * `fill_word` - Initial 64-bit word written to all `wosize` payload slots (`RuntimeValue::UNIT.raw()` for scannable blocks).
    ///
    /// # Returns
    /// [`RuntimeValue`] pointing to field 0 (`header_ptr.add(1)`).
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `header_ptr` is null or misaligned.
    ///
    /// # Safety
    /// Caller must ensure `header_ptr` points to a writable allocation of at least `(wosize + 1)` `u64` words.
    pub unsafe fn init_block_at(
        header_ptr: *mut u64,
        header: GcHeaderWord,
        fill_word: u64,
    ) -> OlangResult<Self> {
        let addr = header_ptr.addr();
        if addr == 0 || (addr & 7) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("invalid block header address 0x{addr:016x}"),
            });
        }
        let (wosize, _, _) = header.decode();
        let words_usize = usize::try_from(wosize.words()).unwrap_or(0);
        // SAFETY: Caller guarantees `header_ptr` has capacity for `1 + words_usize` 64-bit words.
        unsafe {
            header_ptr.write(header.raw());
            let field0 = header_ptr.add(1);
            let mut idx = 0_usize;
            while idx < words_usize {
                field0.add(idx).write(fill_word);
                idx = idx.saturating_add(1);
            }
            Self::from_block_ptr(field0)
        }
    }

    /// Reads field `index` of a heap block with bounds checking against header `wosize`.
    ///
    /// # Arguments
    /// * `index` - Zero-based word field offset (`0..wosize`).
    ///
    /// # Returns
    /// [`RuntimeValue`] stored at `Field(self, index)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a block or `index >= wosize`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block.
    pub unsafe fn read_field(self, index: usize) -> OlangResult<Self> {
        // SAFETY: Caller guarantees `self` is a live block.
        let hdr = unsafe { self.read_header()? };
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        if index >= len {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("field read index {index} out of bounds for wosize {len}"),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: `index < len` verified against block header `wosize`.
        let word = unsafe { ptr.add(index).read() };
        Ok(Self(word))
    }

    /// Performs an initializing (barrier-free) store into field `index` of a heap block.
    ///
    /// # Arguments
    /// * `index` - Zero-based word field offset (`0..wosize`).
    /// * `val` - [`RuntimeValue`] to write.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a block or `index >= wosize`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a mutable live heap block and that generational write-barrier
    /// invariants allow an initializing store (or use `caml_modify` for mutations of major blocks).
    pub unsafe fn write_field_init(self, index: usize, val: Self) -> OlangResult<()> {
        // SAFETY: Caller guarantees `self` is a live mutable block.
        let hdr = unsafe { self.read_header()? };
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        if index >= len {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("field write index {index} out of bounds for wosize {len}"),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: `index < len` verified against block header `wosize`.
        unsafe { ptr.add(index).write(val.0) };
        Ok(())
    }

    /// Reads the unboxed `f64` from a `Double_tag` (`253`) block.
    ///
    /// # Returns
    /// Unboxed IEEE-754 `f64`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a `Double_tag` block with `wosize == 1`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block when `is_block()`.
    pub unsafe fn read_double(self) -> OlangResult<f64> {
        // SAFETY: Caller guarantees `self` is a live block if `is_block()`.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::Double || hdr.wosize_words != 1 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Double_tag (253) wosize=1 block, found tag={} wosize={}",
                    hdr.tag.to_byte(),
                    hdr.wosize_words
                ),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: Verified `wosize == 1` at `ptr`.
        let bits = unsafe { ptr.read() };
        Ok(f64::from_bits(bits))
    }

    /// Writes `val` into a `Double_tag` (`253`) block.
    ///
    /// # Arguments
    /// * `val` - IEEE-754 `f64` to store.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a `Double_tag` block with `wosize == 1`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a mutable live heap block.
    pub unsafe fn write_double(self, val: f64) -> OlangResult<()> {
        // SAFETY: Caller guarantees `self` is a live mutable block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::Double || hdr.wosize_words != 1 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Double_tag (253) wosize=1 block, found tag={} wosize={}",
                    hdr.tag.to_byte(),
                    hdr.wosize_words
                ),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: Verified `wosize == 1` at `ptr`.
        unsafe { ptr.write(val.to_bits()) };
        Ok(())
    }

    /// Reads unboxed element `index` from a `Double_array_tag` (`254`) flat float array.
    ///
    /// # Arguments
    /// * `index` - Zero-based float element index (`0..wosize`).
    ///
    /// # Returns
    /// Unboxed IEEE-754 `f64` at `index`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a `Double_array_tag` block or `index >= wosize`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block.
    pub unsafe fn read_double_field(self, index: usize) -> OlangResult<f64> {
        // SAFETY: Caller guarantees `self` is a live block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::DoubleArray {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Double_array_tag (254), found tag={}",
                    hdr.tag.to_byte()
                ),
            });
        }
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        if index >= len {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("double array read index {index} out of bounds for length {len}"),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: `index < len` verified against `wosize`.
        let bits = unsafe { ptr.add(index).read() };
        Ok(f64::from_bits(bits))
    }

    /// Writes unboxed `val` into element `index` of a `Double_array_tag` (`254`) flat float array.
    ///
    /// # Arguments
    /// * `index` - Zero-based float element index (`0..wosize`).
    /// * `val` - IEEE-754 `f64` value to write.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a `Double_array_tag` block or `index >= wosize`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a mutable live heap block.
    pub unsafe fn write_double_field(self, index: usize, val: f64) -> OlangResult<()> {
        // SAFETY: Caller guarantees `self` is a live mutable block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::DoubleArray {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Double_array_tag (254), found tag={}",
                    hdr.tag.to_byte()
                ),
            });
        }
        let len = usize::try_from(hdr.wosize_words).unwrap_or(0);
        if index >= len {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("double array write index {index} out of bounds for length {len}"),
            });
        }
        let ptr = self.as_block_ptr()?;
        // SAFETY: `index < len` verified against `wosize`.
        unsafe { ptr.add(index).write(val.to_bits()) };
        Ok(())
    }

    /// Formats and writes `bytes` plus trailing OCaml padding metadata into an allocated `String_tag` (`252`) block.
    ///
    /// # Arguments
    /// * `bytes` - Source byte slice whose length matches [`compute_string_layout`] for `self`'s `wosize`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a `String_tag` block or `wosize` mismatches `bytes.len()`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a mutable live `String_tag` block.
    pub unsafe fn init_string_bytes(self, bytes: &[u8]) -> OlangResult<()> {
        // SAFETY: Caller guarantees `self` is a live mutable block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::String || hdr.wosize_words == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected non-empty String_tag (252) block, found tag={} wosize={}",
                    hdr.tag.to_byte(),
                    hdr.wosize_words
                ),
            });
        }
        let (expected_wosize, pad_byte) = compute_string_layout(bytes.len())?;
        if hdr.wosize_words != expected_wosize.words() {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "string wosize {} does not match expected {} for {} bytes",
                    hdr.wosize_words,
                    expected_wosize.words(),
                    bytes.len()
                ),
            });
        }
        let word_ptr = self.as_block_ptr()?;
        let total_bytes = usize::try_from(hdr.wosize_words.saturating_mul(8)).unwrap_or(0);
        // Zero the final word first so padding and trailing NUL bytes are deterministic.
        let last_word_idx = usize::try_from(hdr.wosize_words.saturating_sub(1)).unwrap_or(0);
        // SAFETY: `last_word_idx < wosize` and `bytes.len() < total_bytes` (`total_bytes >= bytes.len() + 1`).
        unsafe {
            word_ptr.add(last_word_idx).write(0_u64);
            let dst_u8 = word_ptr.cast::<u8>();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_u8, bytes.len());
            dst_u8.add(total_bytes.saturating_sub(1)).write(pad_byte);
        }
        Ok(())
    }

    /// Computes the exact byte length of an OCaml `String_tag` (`252`) block (`wosize * 8 - 1 - last_byte`).
    ///
    /// # Returns
    /// Exact byte length excluding NUL padding.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a valid `String_tag` block or has corrupted padding.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block.
    pub unsafe fn string_len(self) -> OlangResult<usize> {
        // SAFETY: Caller guarantees `self` is a live block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::String || hdr.wosize_words == 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected non-zero String_tag (252) block, found tag={} wosize={}",
                    hdr.tag.to_byte(),
                    hdr.wosize_words
                ),
            });
        }
        let total_bytes = usize::try_from(hdr.wosize_words.saturating_mul(8)).unwrap_or(0);
        let u8_ptr = self.as_block_ptr()?.cast::<u8>();
        // SAFETY: `total_bytes >= 8` sits inside the live `String_tag` block.
        let pad_byte = unsafe { u8_ptr.add(total_bytes.saturating_sub(1)).read() };
        if pad_byte > 7 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!("corrupted String_tag trailing pad byte {pad_byte} (> 7)"),
            });
        }
        Ok(total_bytes
            .saturating_sub(1)
            .saturating_sub(usize::from(pad_byte)))
    }

    /// Borrows the exact byte payload of an OCaml `String_tag` (`252`) block.
    ///
    /// # Returns
    /// Immutable byte slice `&[u8]` of length [`Self::string_len`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is not a valid `String_tag` block.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live `String_tag` block that is not concurrently mutated
    /// or relocated for the duration of the returned borrow `'a`.
    pub unsafe fn string_bytes<'a>(self) -> OlangResult<&'a [u8]> {
        // SAFETY: Caller guarantees `self` is a live unmutated `String_tag` block.
        let len = unsafe { self.string_len()? };
        let u8_ptr = self.as_block_ptr()?.cast::<u8>();
        // SAFETY: `len` was validated against `wosize * 8` in `string_len`.
        Ok(unsafe { core::slice::from_raw_parts(u8_ptr, len) })
    }

    /// Encodes an OCaml 5 closure info word (`(arity << 56) | (env_start_word << 1) | 1`).
    ///
    /// Marking bit `0 == 1` ensures the GC treats the closure metadata word as an immediate scalar
    /// while scanning captured environment slots starting at `env_start_word`.
    ///
    /// # Arguments
    /// * `arity` - Validated [`ClosureArity`] (`1..=255`).
    /// * `env_start_word` - Word index where GC-traced environment variables begin (`>= 2`).
    ///
    /// # Returns
    /// Tagged [`RuntimeValue`] metadata word.
    #[must_use]
    pub fn encode_closure_info(arity: ClosureArity, env_start_word: u32) -> Self {
        let word = (u64::from(arity.get()) << 56) | (u64::from(env_start_word) << 1) | 1_u64;
        Self(word)
    }

    /// Decodes `(ClosureArity, env_start_word)` from a closure metadata word created by [`Self::encode_closure_info`].
    ///
    /// # Returns
    /// Tuple `(ClosureArity, env_start_word)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] or [`OlangError::InvalidDomainValue`] if `self` is not an immediate or `arity == 0`.
    pub fn decode_closure_info(self) -> OlangResult<(ClosureArity, usize)> {
        if !self.is_immediate() {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: String::from("closure info word must have immediate tag bit set"),
            });
        }
        let [.., arity_byte] = self.0.to_le_bytes();
        let arity = ClosureArity::new(arity_byte)?;
        let env_mask = (1_u64 << 55) - 1;
        let env_start = usize::try_from((self.0 >> 1) & env_mask).unwrap_or(2);
        Ok((arity, env_start))
    }

    /// Resolves an interior `Infix_tag` (`249`) closure pointer back to its enclosing `Closure_tag` (`247`) block.
    ///
    /// Per `specs/08-runtime-representation-and-ffi.md`, an `Infix_tag` header stores the word offset `d`
    /// from the enclosing `Closure_tag` field-0 pointer in its `wosize` field (`enclosing_ptr = infix_ptr - d`).
    /// If `self` is already a `Closure_tag` block, returns `self` unchanged.
    ///
    /// # Returns
    /// Enclosing `Closure_tag` [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `self` is neither `Closure_tag` nor a valid `Infix_tag` inside a `Closure_tag`.
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block.
    pub unsafe fn resolve_enclosing_closure(self) -> OlangResult<Self> {
        // SAFETY: Caller guarantees `self` is a live block.
        let hdr = unsafe { self.read_header()? };
        match hdr.tag {
            BlockTag::Closure => Ok(self),
            BlockTag::Infix => {
                let offset_words = usize::try_from(hdr.wosize_words).unwrap_or(0);
                if offset_words == 0 {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "value",
                        reason: String::from(
                            "Infix_tag (249) header must have non-zero word offset",
                        ),
                    });
                }
                let infix_ptr = self.as_block_ptr()?;
                // SAFETY: Valid `Infix_tag` sits `offset_words` inside its enclosing `Closure_tag` block.
                let parent_ptr = unsafe { infix_ptr.sub(offset_words) };
                let parent = Self::from_block_ptr(parent_ptr)?;
                // SAFETY: `parent` points to field 0 of the enclosing block.
                let parent_hdr = unsafe { parent.read_header()? };
                if parent_hdr.tag != BlockTag::Closure {
                    return Err(OlangError::RuntimeFault {
                        subsystem: "value",
                        reason: format!(
                            "Infix_tag parent has tag {}, expected Closure_tag (247)",
                            parent_hdr.tag.to_byte()
                        ),
                    });
                }
                Ok(parent)
            }
            BlockTag::Structured(_)
            | BlockTag::Lazy
            | BlockTag::Object
            | BlockTag::Forward
            | BlockTag::AbstractNoScan
            | BlockTag::String
            | BlockTag::Double
            | BlockTag::DoubleArray
            | BlockTag::Custom => Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Closure_tag (247) or Infix_tag (249), found tag={}",
                    hdr.tag.to_byte()
                ),
            }),
        }
    }

    /// Reads `(method_table, object_id)` from an `Object_tag` (`248`) instance (`Field 0` and `Field 1`).
    ///
    /// # Returns
    /// Tuple `(method_table_block, oid_int63)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] or [`OlangError::InvalidDomainValue`] if `self` is not a valid `Object_tag` block (`wosize >= 2`).
    ///
    /// # Safety
    /// Caller must ensure `self` points to a live heap block.
    pub unsafe fn read_object_header_fields(self) -> OlangResult<(Self, OcamlInt63)> {
        // SAFETY: Caller guarantees `self` is a live block.
        let hdr = unsafe { self.read_header()? };
        if hdr.tag != BlockTag::Object || hdr.wosize_words < 2 {
            return Err(OlangError::RuntimeFault {
                subsystem: "value",
                reason: format!(
                    "expected Object_tag (248) with wosize >= 2, found tag={} wosize={}",
                    hdr.tag.to_byte(),
                    hdr.wosize_words
                ),
            });
        }
        // SAFETY: `wosize >= 2` verified above.
        let meths = unsafe { self.read_field(0)? };
        // SAFETY: `wosize >= 2` verified above.
        let oid_val = unsafe { self.read_field(1)? };
        Ok((meths, oid_val.to_int63()?))
    }

    /// Follows a chain of `Forward_tag` (`250`) blocks to the underlying target [`RuntimeValue`].
    ///
    /// Per `specs/08-runtime-representation-and-ffi.md`, GC and runtime operations shortcut `Forward_tag`
    /// indirections unless the target is itself `Lazy_tag`, `Forward_tag` (kept chasing up to bounded steps),
    /// `Double_tag`, or `Infix_tag` when float-array ambiguity applies; this helper resolves all `Forward_tag`
    /// hops cleanly up to `64` steps (preventing non-termination on malformed cycles).
    ///
    /// # Returns
    /// Shortcut target [`RuntimeValue`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if a `Forward_tag` block has `wosize == 0` or forms a cycle (`> 64` hops).
    ///
    /// # Safety
    /// Caller must ensure `self` and any reachable `Forward_tag` targets are live blocks.
    pub unsafe fn shortcut_forward(self) -> OlangResult<Self> {
        let mut cur = self;
        let mut steps = 0_u32;
        while cur.is_block() {
            // SAFETY: Caller guarantees reachable blocks are live.
            let hdr = unsafe { cur.read_header()? };
            if hdr.tag != BlockTag::Forward {
                return Ok(cur);
            }
            if hdr.wosize_words == 0 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "value",
                    reason: String::from("Forward_tag (250) block must have wosize >= 1"),
                });
            }
            steps = steps.saturating_add(1);
            if steps > 64 {
                return Err(OlangError::RuntimeFault {
                    subsystem: "value",
                    reason: String::from("Forward_tag (250) cycle exceeded 64 hops"),
                });
            }
            // SAFETY: Verified `hdr.wosize_words >= 1`.
            cur = unsafe { cur.read_field(0)? };
        }
        Ok(cur)
    }
}
