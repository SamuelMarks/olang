// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5 runtime ABI types: 63-bit tagged integers, block tags, GC headers, and variant hashes.

use std::num::NonZeroU8;

use olang_error::{OlangError, OlangResult};

use crate::paths::NonEmptyText;

/// Signed 63-bit OCaml `int` value (`[-2^62, 2^62 - 1]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OcamlInt63(i64);

impl OcamlInt63 {
    /// Minimum representable 63-bit signed OCaml `int` (`-4_611_686_018_427_387_904`).
    pub const MIN: i64 = -(1_i64 << 62);
    /// Maximum representable 63-bit signed OCaml `int` (`4_611_686_018_427_387_903`).
    pub const MAX: i64 = (1_i64 << 62) - 1;

    /// Validates that `value` fits in OCaml's 63-bit signed immediate range.
    ///
    /// # Arguments
    /// * `value` - Host 64-bit signed integer.
    ///
    /// # Returns
    /// Validated [`OcamlInt63`].
    ///
    /// # Errors
    /// Returns [`OlangError::IntegerOutOfRange`] if `value < Self::MIN` or `value > Self::MAX`.
    pub fn new(value: i64) -> OlangResult<Self> {
        if (Self::MIN..=Self::MAX).contains(&value) {
            Ok(Self(value))
        } else {
            Err(OlangError::IntegerOutOfRange {
                value_repr: value.to_string(),
                bounds: "[-4611686018427387904, 4611686018427387903]",
            })
        }
    }

    /// Sign-extends the lower 63 bits of `raw` to canonical 63-bit wraparound range.
    ///
    /// # Arguments
    /// * `raw` - Unmasked 64-bit two's-complement integer result.
    ///
    /// # Returns
    /// Canonical [`OcamlInt63`] wrapped modulo `2^63`.
    #[must_use]
    pub const fn from_wrapping_i64(raw: i64) -> Self {
        Self((raw << 1) >> 1)
    }

    /// Returns the untagged signed 64-bit host representation.
    ///
    /// # Returns
    /// Host `i64` in `[Self::MIN, Self::MAX]`.
    #[must_use]
    pub const fn raw(self) -> i64 {
        self.0
    }

    /// Encodes the 63-bit integer into an OCaml runtime word (`(v << 1) | 1`).
    ///
    /// # Returns
    /// 64-bit runtime word with least-significant tag bit set to `1`.
    #[must_use]
    pub const fn encode_tagged_word(self) -> u64 {
        (self.0.cast_unsigned() << 1) | 1_u64
    }

    /// Decodes an OCaml runtime word with LSB `1` back into an [`OcamlInt63`].
    ///
    /// # Arguments
    /// * `word` - Candidate 64-bit OCaml runtime word.
    ///
    /// # Returns
    /// Decoded [`OcamlInt63`] via arithmetic right shift.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `(word & 1) == 0` (heap pointer, not immediate).
    pub fn decode_tagged_word(word: u64) -> OlangResult<Self> {
        if (word & 1_u64) == 0 {
            return Err(OlangError::InvalidDomainValue {
                type_name: "OcamlInt63",
                rejected_value: format!("0x{word:016x}"),
                constraint: "tagged immediate word must have least-significant bit set to 1",
            });
        }
        Ok(Self(word.cast_signed() >> 1))
    }

    /// Performs 63-bit two's-complement wrapping addition (`+` in OCaml).
    ///
    /// # Arguments
    /// * `rhs` - Right-hand 63-bit operand.
    ///
    /// # Returns
    /// Wrapped [`OcamlInt63`] sum.
    #[must_use]
    pub const fn wrapping_add(self, rhs: Self) -> Self {
        Self::from_wrapping_i64(self.0.wrapping_add(rhs.0))
    }

    /// Performs 63-bit two's-complement wrapping subtraction (`-` in OCaml).
    ///
    /// # Arguments
    /// * `rhs` - Right-hand 63-bit operand.
    ///
    /// # Returns
    /// Wrapped [`OcamlInt63`] difference.
    #[must_use]
    pub const fn wrapping_sub(self, rhs: Self) -> Self {
        Self::from_wrapping_i64(self.0.wrapping_sub(rhs.0))
    }

    /// Performs 63-bit two's-complement wrapping multiplication (`*` in OCaml).
    ///
    /// # Arguments
    /// * `rhs` - Right-hand 63-bit operand.
    ///
    /// # Returns
    /// Wrapped [`OcamlInt63`] product.
    #[must_use]
    pub const fn wrapping_mul(self, rhs: Self) -> Self {
        Self::from_wrapping_i64(self.0.wrapping_mul(rhs.0))
    }
}

/// 8-bit OCaml heap block header tag (`0..=255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockTag {
    /// Structured GC-scanned constructor, tuple, record, or array block (`0..=245`).
    Structured(u8),
    /// Unevaluated lazy thunk (`Lazy_tag = 246`).
    Lazy,
    /// Function closure block (`Closure_tag = 247`).
    Closure,
    /// Caml object instance (`Object_tag = 248`).
    Object,
    /// Interior pointer header inside mutually recursive closure block (`Infix_tag = 249`).
    Infix,
    /// Forced lazy forwarding pointer (`Forward_tag = 250`).
    Forward,
    /// Unscanned abstract block (`Abstract_tag = No_scan_tag = 251`).
    AbstractNoScan,
    /// Byte/string payload block (`String_tag = 252`).
    String,
    /// Boxed 64-bit IEEE-754 float (`Double_tag = 253`).
    Double,
    /// Unboxed flat float array (`Double_array_tag = 254`).
    DoubleArray,
    /// Custom operations block such as `Int32`/`Int64`/`Bigarray` (`Custom_tag = 255`).
    Custom,
}

impl BlockTag {
    /// Decodes any `u8` tag byte into its strongly typed [`BlockTag`] classification.
    ///
    /// # Arguments
    /// * `raw` - Raw 8-bit block header tag byte.
    ///
    /// # Returns
    /// Corresponding [`BlockTag`] variant.
    #[must_use]
    pub const fn from_byte(raw: u8) -> Self {
        match raw {
            0..=245 => Self::Structured(raw),
            246 => Self::Lazy,
            247 => Self::Closure,
            248 => Self::Object,
            249 => Self::Infix,
            250 => Self::Forward,
            251 => Self::AbstractNoScan,
            252 => Self::String,
            253 => Self::Double,
            254 => Self::DoubleArray,
            255 => Self::Custom,
        }
    }

    /// Encodes this [`BlockTag`] into its canonical 8-bit header tag byte.
    ///
    /// # Returns
    /// Tag byte in `0..=255`.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        match self {
            Self::Structured(tag) => tag,
            Self::Lazy => 246,
            Self::Closure => 247,
            Self::Object => 248,
            Self::Infix => 249,
            Self::Forward => 250,
            Self::AbstractNoScan => 251,
            Self::String => 252,
            Self::Double => 253,
            Self::DoubleArray => 254,
            Self::Custom => 255,
        }
    }
}

/// 54-bit word size (`wosize`) stored in bits `[63:10]` of a 64-bit OCaml block header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wosize(u64);

impl Wosize {
    /// Maximum 54-bit word count (`(1 << 54) - 1`).
    pub const MAX: u64 = (1_u64 << 54) - 1;

    /// Validates that `words` fits within the 54-bit header `wosize` field.
    ///
    /// # Arguments
    /// * `words` - Number of 64-bit payload words in the heap block.
    ///
    /// # Returns
    /// Validated [`Wosize`].
    ///
    /// # Errors
    /// Returns [`OlangError::IntegerOutOfRange`] if `words > Self::MAX`.
    pub fn new(words: u64) -> OlangResult<Self> {
        if words <= Self::MAX {
            Ok(Self(words))
        } else {
            Err(OlangError::IntegerOutOfRange {
                value_repr: words.to_string(),
                bounds: "[0, 18014398509481983]",
            })
        }
    }

    /// Returns the payload word count.
    ///
    /// # Returns
    /// Word count in `0..=Self::MAX`.
    #[must_use]
    pub const fn words(self) -> u64 {
        self.0
    }
}

/// 2-bit GC mark/header status stored in bits `[9:8]` of a 64-bit OCaml block header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcColor {
    /// Unmarked / young header status (`0b00`).
    Zero,
    /// Mark state `0b01`.
    One,
    /// Mark state `0b10`.
    Two,
    /// Not-garbage / static state `0b11`.
    Three,
}

impl GcColor {
    /// Converts the 2-bit status integer (`0..=3`) to [`GcColor`].
    ///
    /// # Arguments
    /// * `bits` - Byte whose lowest two bits encode header color.
    ///
    /// # Returns
    /// Corresponding [`GcColor`].
    #[must_use]
    pub const fn from_low_two_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0 => Self::Zero,
            1 => Self::One,
            2 => Self::Two,
            _ => Self::Three,
        }
    }

    /// Returns the 2-bit integer (`0..=3`) for header packing.
    ///
    /// # Returns
    /// Value in `0..=3`.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
        }
    }
}

/// Packed 64-bit OCaml heap block header (`[wosize:54 | color:2 | tag:8]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GcHeaderWord(u64);

impl GcHeaderWord {
    /// Packs `wosize`, `color`, and `tag` into a 64-bit block header word.
    ///
    /// # Arguments
    /// * `wosize` - Validated 54-bit payload word size.
    /// * `color` - 2-bit GC mark status.
    /// * `tag` - 8-bit [`BlockTag`].
    ///
    /// # Returns
    /// Packed [`GcHeaderWord`].
    #[must_use]
    pub fn encode(wosize: Wosize, color: GcColor, tag: BlockTag) -> Self {
        let word = (wosize.words() << 10) | (color.to_bits() << 8) | u64::from(tag.to_byte());
        Self(word)
    }

    /// Returns the raw 64-bit header word.
    ///
    /// # Returns
    /// Packed `u64` header.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Unpacks the header word into its `(Wosize, GcColor, BlockTag)` components.
    ///
    /// # Returns
    /// Tuple of `(Wosize, GcColor, BlockTag)`.
    #[must_use]
    pub const fn decode(self) -> (Wosize, GcColor, BlockTag) {
        let wosize = Wosize(self.0 >> 10);
        let [tag_byte, color_byte, ..] = self.0.to_le_bytes();
        (
            wosize,
            GcColor::from_low_two_bits(color_byte),
            BlockTag::from_byte(tag_byte),
        )
    }
}

/// 31-bit OCaml polymorphic variant constructor hash (`(acc * 223 + byte) & 0x7fff_ffff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolyVariantTagHash(u32);

impl PolyVariantTagHash {
    /// Computes the 31-bit polymorphic variant tag hash for a constructor identifier.
    ///
    /// # Arguments
    /// * `name` - Non-empty variant constructor identifier (without leading backtick).
    ///
    /// # Returns
    /// Deterministic 31-bit [`PolyVariantTagHash`].
    #[must_use]
    pub fn from_tag_name(name: &NonEmptyText) -> Self {
        let mut acc: u32 = 0;
        for &byte in name.as_str().as_bytes() {
            acc = acc.wrapping_mul(223).wrapping_add(u32::from(byte));
        }
        Self(acc & 0x7FFF_FFFF)
    }

    /// Returns the untagged 31-bit hash integer.
    ///
    /// # Returns
    /// Hash value in `0..=0x7FFF_FFFF`.
    #[must_use]
    pub const fn raw_u31(self) -> u32 {
        self.0
    }

    /// Encodes a nullary polymorphic variant constructor as a tagged immediate word.
    ///
    /// # Returns
    /// 64-bit runtime word `((hash as u64) << 1) | 1`.
    #[must_use]
    pub fn to_tagged_word(self) -> u64 {
        (u64::from(self.0) << 1) | 1_u64
    }
}

/// Non-zero closure parameter arity (`1..=255`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosureArity(NonZeroU8);

impl ClosureArity {
    /// Validates that `arity >= 1`.
    ///
    /// # Arguments
    /// * `arity` - Number of parameters accepted by a closure code pointer.
    ///
    /// # Returns
    /// Validated [`ClosureArity`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `arity == 0`.
    pub fn new(arity: u8) -> OlangResult<Self> {
        NonZeroU8::new(arity)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "ClosureArity",
                rejected_value: arity.to_string(),
                constraint: "closure arity must be >= 1",
            })
    }

    /// Returns the non-zero parameter count.
    ///
    /// # Returns
    /// Closure arity in `1..=255`.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0.get()
    }
}

/// ABI-compatible `<caml/mlvalues.h>` C `tag_t` (`typedef unsigned int tag_t`) constrained to `0..=255`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CAbiBlockTag(u32);

impl CAbiBlockTag {
    /// Maximum legal 8-bit OCaml heap block tag (`255`, `Custom_tag`).
    pub const MAX_TAG: u32 = 255;

    /// Validates a C `unsigned int` `tag_t` argument (`0..=255`).
    ///
    /// # Arguments
    /// * `raw` - Raw 32-bit unsigned integer passed across the C FFI (`caml_alloc*`).
    ///
    /// # Returns
    /// Validated [`CAbiBlockTag`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw > 255`.
    pub fn new(raw: u32) -> OlangResult<Self> {
        if raw > Self::MAX_TAG {
            return Err(OlangError::InvalidDomainValue {
                type_name: "CAbiBlockTag",
                rejected_value: raw.to_string(),
                constraint: "C ABI tag_t must be in 0..=255",
            });
        }
        Ok(Self(raw))
    }

    /// Widens a typed [`BlockTag`] into its C ABI `tag_t` (`u32`) representation.
    ///
    /// # Arguments
    /// * `tag` - Typed OCaml [`BlockTag`].
    ///
    /// # Returns
    /// Corresponding [`CAbiBlockTag`].
    #[must_use]
    pub const fn from_block_tag(tag: BlockTag) -> Self {
        Self(u32::from_le_bytes([tag.to_byte(), 0, 0, 0]))
    }

    /// Converts this validated C ABI tag into a typed [`BlockTag`].
    ///
    /// # Returns
    /// Decoded [`BlockTag`].
    #[must_use]
    pub const fn to_block_tag(self) -> BlockTag {
        BlockTag::from_byte(self.to_byte())
    }

    /// Returns the 32-bit unsigned C `tag_t` value (`0..=255`).
    ///
    /// # Returns
    /// `u32` matching `core::ffi::c_uint`.
    #[must_use]
    pub const fn as_c_uint(self) -> u32 {
        self.0
    }

    /// Extracts the low 8-bit header tag byte (`0..=255`).
    ///
    /// # Returns
    /// `u8` tag byte.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        let [low_byte, ..] = self.0.to_le_bytes();
        low_byte
    }
}

/// Arbitrary-width GC frame root slot bitset supporting `>= 64` live stack roots without truncation.
///
/// Slots `0..64` reside inline in `inline_word0` with zero heap allocation; higher slots (`>= 64`)
/// spill dynamically into canonicalized 64-bit words (trailing zero words are always trimmed so
/// structural equality and hashing remain exact).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ArbitraryRootBitmap {
    /// Bitmask for root slots `0..64`.
    inline_word0: u64,
    /// Canonicalized spill words for slots `64..` (`spill_words[k]` covers `[64*(k+1), 64*(k+2))`).
    spill_words: Vec<u64>,
}

impl ArbitraryRootBitmap {
    /// Constructs an empty [`ArbitraryRootBitmap`] with zero live root slots marked.
    ///
    /// # Returns
    /// Empty [`ArbitraryRootBitmap`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs a canonicalized [`ArbitraryRootBitmap`] from little-endian 64-bit mask words.
    ///
    /// # Arguments
    /// * `words` - Slice of 64-bit root bitmask words (`words[0]` covers slots `0..64`, etc.).
    ///
    /// # Returns
    /// Canonicalized [`ArbitraryRootBitmap`].
    #[must_use]
    pub fn from_words_le(words: &[u64]) -> Self {
        let inline_word0 = words.first().copied().unwrap_or(0);
        let spill_words = words.get(1..).unwrap_or(&[]).to_vec();
        let mut bitmap = Self {
            inline_word0,
            spill_words,
        };
        bitmap.trim_trailing_zero_spills();
        bitmap
    }

    /// Marks root `slot` (`0..usize::MAX`) as live without shift overflow.
    ///
    /// # Arguments
    /// * `slot` - Zero-based GC frame slot index.
    pub fn set_slot(&mut self, slot: usize) {
        let (word_idx, mask) = Self::slot_coords(slot);
        if word_idx == 0 {
            self.inline_word0 |= mask;
        } else {
            let spill_idx = word_idx.saturating_sub(1);
            while self.spill_words.len() <= spill_idx {
                self.spill_words.push(0);
            }
            for (idx, word) in self.spill_words.iter_mut().enumerate() {
                if idx == spill_idx {
                    *word |= mask;
                }
            }
        }
    }

    /// Clears root `slot` and re-canonicalizes trailing zero spill words.
    ///
    /// # Arguments
    /// * `slot` - Zero-based GC frame slot index to clear.
    pub fn clear_slot(&mut self, slot: usize) {
        let (word_idx, mask) = Self::slot_coords(slot);
        if word_idx == 0 {
            self.inline_word0 &= !mask;
        } else {
            let spill_idx = word_idx.saturating_sub(1);
            if let Some(word) = self.spill_words.get_mut(spill_idx) {
                *word &= !mask;
            }
            self.trim_trailing_zero_spills();
        }
    }

    /// Queries whether root `slot` is currently marked live.
    ///
    /// # Arguments
    /// * `slot` - Zero-based GC frame slot index.
    ///
    /// # Returns
    /// `true` iff bit `slot` is set.
    #[must_use]
    pub fn contains_slot(&self, slot: usize) -> bool {
        let (word_idx, mask) = Self::slot_coords(slot);
        if word_idx == 0 {
            (self.inline_word0 & mask) != 0
        } else {
            self.spill_words
                .get(word_idx.saturating_sub(1))
                .is_some_and(|&word| (word & mask) != 0)
        }
    }

    /// Counts the total number of live root slots across inline and spilled words.
    ///
    /// # Returns
    /// Total set bit count (`u32`).
    #[must_use]
    pub fn count_ones(&self) -> u32 {
        let mut total = self.inline_word0.count_ones();
        for &word in &self.spill_words {
            total = total.saturating_add(word.count_ones());
        }
        total
    }

    /// Reports whether zero root slots are marked live.
    ///
    /// # Returns
    /// `true` iff no bits are set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inline_word0 == 0 && self.spill_words.is_empty()
    }

    /// Exports little-endian 64-bit words (`>= 1` word, starting with slots `0..64`).
    ///
    /// # Returns
    /// Vector of 64-bit bitmask words suitable for frametable/IR serialization.
    #[must_use]
    pub fn to_words_le(&self) -> Vec<u64> {
        let mut words = Vec::with_capacity(self.spill_words.len().saturating_add(1));
        words.push(self.inline_word0);
        words.extend_from_slice(&self.spill_words);
        words
    }

    /// Collects all marked root slot indices in ascending order.
    ///
    /// # Returns
    /// Sorted `Vec<usize>` of live root slot indices.
    #[must_use]
    pub fn set_slots(&self) -> Vec<usize> {
        let mut slots = Vec::new();
        Self::collect_word_bits(0, self.inline_word0, &mut slots);
        for (idx, &word) in self.spill_words.iter().enumerate() {
            let base = idx.saturating_add(1).saturating_mul(64);
            Self::collect_word_bits(base, word, &mut slots);
        }
        slots
    }

    /// Computes `(word_index, single_bit_u64_mask)` for `slot` without shift overflow.
    ///
    /// # Arguments
    /// * `slot` - Zero-based slot index.
    ///
    /// # Returns
    /// `(word_index, bit_mask)` pair.
    const fn slot_coords(slot: usize) -> (usize, u64) {
        let word_idx = slot >> 6;
        let [low_byte, ..] = slot.to_le_bytes();
        let bit_mask = 1_u64.wrapping_shl(u32::from_le_bytes([low_byte & 63, 0, 0, 0]));
        (word_idx, bit_mask)
    }

    /// Appends set bit positions in `word` offset by `base_slot` to `out`.
    ///
    /// # Arguments
    /// * `base_slot` - Starting slot index of `word`.
    /// * `word` - 64-bit mask word to scan.
    /// * `out` - Destination slot index buffer.
    fn collect_word_bits(base_slot: usize, mut word: u64, out: &mut Vec<usize>) {
        while word != 0 {
            let tz = usize::try_from(word.trailing_zeros()).unwrap_or(0);
            out.push(base_slot.saturating_add(tz));
            word &= word.wrapping_sub(1);
        }
    }

    /// Pops trailing zero words from `spill_words` to maintain canonical equality representation.
    fn trim_trailing_zero_spills(&mut self) {
        while self.spill_words.last().copied() == Some(0) {
            let _ = self.spill_words.pop();
        }
    }
}
