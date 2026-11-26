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
