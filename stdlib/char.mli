(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Char] — 8-bit character operations, lexical
    escaping, total ordering, hashing, and the OCaml 5.4/5.5 [Char.Ascii] submodule. *)

(** 8-bit character type alias (`0..255`). *)
type t = char

(** [code c] returns the unsigned byte value `[0..255]` of [c].
    @param c input character.
    @return integer byte code in `[0, 255]`. *)
val code : char -> int

(** [chr n] converts byte value [n] in `[0..255]` into its corresponding character, raising
    [Invalid_argument "Char.chr"] if [n < 0 || n > 255].
    @param n integer byte code.
    @return corresponding [char]. *)
val chr : int -> char

(** [unsafe_chr n] converts [n] into a character without bounds checking.
    @param n integer in `[0..255]`.
    @return corresponding [char]. *)
val unsafe_chr : int -> char

(** [escaped c] returns a printable OCaml literal escape sequence for [c] (backslash escapes for
    single quote, backslash, LF, TAB, CR, BS, 3-digit decimal codes for non-printable bytes, or
    the single printable ASCII character itself).
    @param c character to escape.
    @return escaped [string]. *)
val escaped : char -> string

(** [lowercase_ascii c] maps `'A'..'Z'` to `'a'..'z'`, leaving all other bytes unchanged.
    @param c input character.
    @return lowercased ASCII character. *)
val lowercase_ascii : char -> char

(** [uppercase_ascii c] maps `'a'..'z'` to `'A'..'Z'`, leaving all other bytes unchanged.
    @param c input character.
    @return uppercased ASCII character. *)
val uppercase_ascii : char -> char

(** [compare c1 c2] compares [c1] and [c2] by their unsigned byte codes.
    @param c1 first character.
    @param c2 second character.
    @return `code c1 - code c2`. *)
val compare : t -> t -> int

(** [equal c1 c2] returns [true] iff `code c1 = code c2`.
    @param c1 first character.
    @param c2 second character.
    @return equality result. *)
val equal : t -> t -> bool

(** [seeded_hash seed c] computes a 30-bit seeded hash of [c].
    @param seed integer hash seed.
    @param c character to hash.
    @return non-negative hash integer. *)
val seeded_hash : int -> t -> int

(** [hash c] computes an unseeded non-negative hash of [c].
    @param c character to hash.
    @return non-negative hash integer. *)
val hash : t -> int

(** OCaml 5.4/5.5 US-ASCII (`U+0000..U+007F`) character classification and digit conversion helpers. *)
module Ascii : sig
  (** Minimum US-ASCII character (`0x00`). *)
  val min : char

  (** Maximum US-ASCII character (`0x7F`). *)
  val max : char

  (** [is_valid c] returns [true] iff `code c <= 0x7f`. *)
  val is_valid : char -> bool

  (** [is_upper c] returns [true] for `'A'..'Z'`. *)
  val is_upper : char -> bool

  (** [is_lower c] returns [true] for `'a'..'z'`. *)
  val is_lower : char -> bool

  (** [is_letter c] returns [true] for `'A'..'Z'` or `'a'..'z'`. *)
  val is_letter : char -> bool

  (** [is_alphanum c] returns [true] for ASCII letters or `'0'..'9'`. *)
  val is_alphanum : char -> bool

  (** [is_white c] returns [true] for space (`0x20`) or ASCII whitespace (`0x09..0x0D`). *)
  val is_white : char -> bool

  (** [is_blank c] returns [true] for space (`0x20`) or horizontal tab (`0x09`). *)
  val is_blank : char -> bool

  (** [is_graphic c] returns [true] for `'!'..'~'` (`0x21..0x7e`). *)
  val is_graphic : char -> bool

  (** [is_print c] returns [true] for `' '..'~'` (`0x20..0x7e`). *)
  val is_print : char -> bool

  (** [is_control c] returns [true] for `0x00..0x1f` or `0x7f`. *)
  val is_control : char -> bool

  (** [is_digit c] returns [true] for `'0'..'9'`. *)
  val is_digit : char -> bool

  (** [digit_to_int c] converts `'0'..'9'` to `0..9`, raising [Invalid_argument] otherwise. *)
  val digit_to_int : char -> int

  (** [digit_of_int n] converts `0..9` to `'0'..'9'`, raising [Invalid_argument] outside `0..9`. *)
  val digit_of_int : int -> char

  (** [is_hex_digit c] returns [true] for `'0'..'9'`, `'a'..'f'`, or `'A'..'F'`. *)
  val is_hex_digit : char -> bool

  (** [hex_digit_to_int c] converts a hexadecimal ASCII digit to `0..15`, raising [Invalid_argument] otherwise. *)
  val hex_digit_to_int : char -> int

  (** [lower_hex_digit_of_int n] converts `0..15` to `'0'..'9'` / `'a'..'f'`, raising [Invalid_argument] outside `0..15`. *)
  val lower_hex_digit_of_int : int -> char

  (** [upper_hex_digit_of_int n] converts `0..15` to `'0'..'9'` / `'A'..'F'`, raising [Invalid_argument] outside `0..15`. *)
  val upper_hex_digit_of_int : int -> char

  (** [uppercase c] maps `'a'..'z'` to `'A'..'Z'`. *)
  val uppercase : char -> char

  (** [lowercase c] maps `'A'..'Z'` to `'a'..'z'`. *)
  val lowercase : char -> char

  (** Equality on characters. *)
  val equal : char -> char -> bool

  (** Byte-order comparison on characters. *)
  val compare : char -> char -> int
end
