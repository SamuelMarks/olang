(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Uchar] — 21-bit Unicode scalar values
    (`[U+0000..U+D7FF]` and `[U+E000..U+10FFFF]`), BOM/replacement constants, UTF-8/UTF-16
    encoded byte lengths, and unallocated immediate [utf_decode] results. *)

(** Unicode scalar value represented as an immediate integer in `[0x0000..0xD7FF]` or `[0xE000..0x10FFFF]`. *)
type t = int

(** Minimum Unicode scalar value (`U+0000`). *)
val min : t

(** Maximum Unicode scalar value (`U+10FFFF`). *)
val max : t

(** Byte Order Mark scalar value (`U+FEFF`). *)
val bom : t

(** Unicode replacement character (`U+FFFD`). *)
val rep : t

(** [succ u] returns the next valid Unicode scalar value after [u] (skipping the UTF-16 surrogate
    gap `0xD800..0xDFFF`), raising [Invalid_argument] when `u = max`.
    @param u input Unicode scalar value.
    @return next valid scalar value. *)
val succ : t -> t

(** [pred u] returns the previous valid Unicode scalar value before [u] (skipping `0xD800..0xDFFF`),
    raising [Invalid_argument] when `u = min`.
    @param u input Unicode scalar value.
    @return previous valid scalar value. *)
val pred : t -> t

(** [is_valid n] returns [true] iff [n] lies in `[0x0000..0xD7FF]` or `[0xE000..0x10FFFF]`.
    @param n candidate code point integer.
    @return [true] iff [n] is a Unicode scalar value. *)
val is_valid : int -> bool

(** [of_int n] validates [n] with {!is_valid} and returns it as {!t}, raising [Invalid_argument]
    if [n] is negative, a UTF-16 surrogate (`0xD800..0xDFFF`), or greater than `0x10FFFF`.
    @param n candidate code point integer.
    @return validated Unicode scalar value. *)
val of_int : int -> t

(** [unsafe_of_int n] coerces [n] to {!t} without validating scalar bounds.
    @param n valid Unicode scalar integer.
    @return Unicode scalar value. *)
val unsafe_of_int : int -> t

(** [to_int u] returns the integer code point of [u].
    @param u Unicode scalar value.
    @return code point in `[0x0000..0x10FFFF]`. *)
val to_int : t -> int

(** [is_char u] returns [true] iff [u] fits in Latin-1 `[U+0000..U+00FF]`.
    @param u Unicode scalar value.
    @return [true] iff `to_int u <= 0xFF`. *)
val is_char : t -> bool

(** [of_char c] widens Latin-1 character [c] (`0x00..0xFF`) into a Unicode scalar value.
    @param c Latin-1 character.
    @return Unicode scalar value `U+00XX`. *)
val of_char : char -> t

(** [to_char u] narrows [u] in `[U+0000..U+00FF]` to [char], raising [Invalid_argument] if `u > 0xFF`.
    @param u Unicode scalar value.
    @return Latin-1 [char]. *)
val to_char : t -> char

(** [unsafe_to_char u] narrows [u] to [char] without checking `u <= 0xFF`.
    @param u Unicode scalar value in `[U+0000..U+00FF]`.
    @return Latin-1 [char]. *)
val unsafe_to_char : t -> char

(** [equal u1 u2] returns [true] iff [u1] and [u2] represent the same Unicode scalar value. *)
val equal : t -> t -> bool

(** [compare u1 u2] compares [u1] and [u2] by code-point order. *)
val compare : t -> t -> int

(** [seeded_hash seed u] computes a 30-bit seeded hash of [u]. *)
val seeded_hash : int -> t -> int

(** [hash u] computes an unseeded non-negative hash of [u]. *)
val hash : t -> int

(** Unallocated immediate UTF decode result packing validity bit, consumed byte count (`1..4`),
    and decoded scalar value (or {!rep} `U+FFFD` on ill-formed sequences). *)
type utf_decode = int

(** [utf_decode_is_valid d] returns [true] iff [d] represents a well-formed UTF code unit sequence. *)
val utf_decode_is_valid : utf_decode -> bool

(** [utf_decode_uchar d] extracts the decoded scalar value from [d] ({!rep} `U+FFFD` if invalid). *)
val utf_decode_uchar : utf_decode -> t

(** [utf_decode_length d] returns the number of input bytes (`1..4`) consumed by [d]. *)
val utf_decode_length : utf_decode -> int

(** [utf_decode n u] constructs a valid {!utf_decode} consuming [n] bytes (`1..4`) and yielding [u].
    Raises [Invalid_argument] if `n < 1 || n > 4`. *)
val utf_decode : int -> t -> utf_decode

(** [utf_decode_invalid n] constructs an invalid {!utf_decode} consuming [n] bytes (`1..4`) and
    yielding {!rep} (`U+FFFD`). Raises [Invalid_argument] if `n < 1 || n > 4`. *)
val utf_decode_invalid : int -> utf_decode

(** [utf_8_byte_length u] returns the number of UTF-8 bytes (`1..4`) required to encode [u].
    @param u Unicode scalar value.
    @return `1`, `2`, `3`, or `4`. *)
val utf_8_byte_length : t -> int

(** [utf_16_byte_length u] returns the number of UTF-16 bytes (`2` or `4`) required to encode [u].
    @param u Unicode scalar value.
    @return `2` for BMP scalars (`<= U+FFFF`) or `4` for supplementary scalars (`>= U+10000`). *)
val utf_16_byte_length : t -> int
