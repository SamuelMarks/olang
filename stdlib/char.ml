(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Char] — 8-bit character operations, lexical
    escaping, total ordering, hashing, and [Char.Ascii]. *)

(** 8-bit character type alias (`0..255`). *)
type t = char

(** Returns the unsigned byte code `[0..255]` of [c]. *)
external code : char -> int = "%identity"

(** Unchecked integer-to-character conversion. *)
external unsafe_chr : int -> char = "%identity"

(** Allocates a mutable byte buffer of length [n]. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** Writes [c] at [idx] in [b] without bounds check. *)
external bytes_unsafe_set : bytes -> int -> char -> unit = "caml_bytes_unsafe_set"

(** Converts a freshly populated [bytes] buffer to an immutable [string]. *)
external bytes_to_string : bytes -> string = "caml_string_of_bytes"

(** Validated integer-to-character conversion in `[0..255]`. *)
let chr (n : int) : char =
  if n < 0 || n > 255 then invalid_arg "Char.chr" else unsafe_chr n

(** Maps `'A'..'Z'` (`65..90`) to `'a'..'z'` (`97..122`). *)
let lowercase_ascii (c : char) : char =
  let k = code c in
  if k >= 65 && k <= 90 then unsafe_chr (k + 32) else c

(** Maps `'a'..'z'` (`97..122`) to `'A'..'Z'` (`65..90`). *)
let uppercase_ascii (c : char) : char =
  let k = code c in
  if k >= 97 && k <= 122 then unsafe_chr (k - 32) else c

(** Builds a two-byte backslash escape sequence (`` followed by [tag]). *)
let two_byte_escape (tag : char) : string =
  let b = create_bytes 2 in
  bytes_unsafe_set b 0 (unsafe_chr 92);
  bytes_unsafe_set b 1 tag;
  bytes_to_string b

(** Escapes [c] into an OCaml literal representation. *)
let escaped (c : char) : string =
  let k = code c in
  if k = 39 then two_byte_escape (unsafe_chr 39)
  else if k = 92 then two_byte_escape (unsafe_chr 92)
  else if k = 10 then two_byte_escape 'n'
  else if k = 9 then two_byte_escape 't'
  else if k = 13 then two_byte_escape 'r'
  else if k = 8 then two_byte_escape 'b'
  else if k >= 32 && k <= 126 then (
    let b = create_bytes 1 in
    bytes_unsafe_set b 0 c;
    bytes_to_string b)
  else (
    let b = create_bytes 4 in
    bytes_unsafe_set b 0 (unsafe_chr 92);
    bytes_unsafe_set b 1 (unsafe_chr (48 + (k / 100)));
    bytes_unsafe_set b 2 (unsafe_chr (48 + ((k / 10) mod 10)));
    bytes_unsafe_set b 3 (unsafe_chr (48 + (k mod 10)));
    bytes_to_string b)

(** Compares [c1] and [c2] by unsigned byte code. *)
let compare (c1 : t) (c2 : t) : int = code c1 - code c2

(** Tests character equality. *)
let equal (c1 : t) (c2 : t) : bool = code c1 = code c2

(** Computes a 30-bit seeded hash of [c]. *)
let seeded_hash (seed : int) (c : t) : int =
  let x = (seed lxor (code c + 0x9e3779b9)) * 0x85ebca6b in
  (x lxor (x lsr 13)) land 0x3fffffff

(** Computes an unseeded 30-bit hash of [c]. *)
let hash (c : t) : int = seeded_hash 0 c

(** OCaml 5.4/5.5 US-ASCII (`U+0000..U+007F`) character classification and digit conversion helpers. *)
module Ascii = struct
  (** Minimum US-ASCII character (`0x00`). *)
  let min : char = unsafe_chr 0

  (** Maximum US-ASCII character (`0x7F`). *)
  let max : char = unsafe_chr 127

  (** Returns [true] iff `code c <= 0x7f`. *)
  let is_valid (c : char) : bool = code c <= 0x7f

  (** Returns [true] for `'A'..'Z'`. *)
  let is_upper (c : char) : bool =
    let k = code c in
    k >= 65 && k <= 90

  (** Returns [true] for `'a'..'z'`. *)
  let is_lower (c : char) : bool =
    let k = code c in
    k >= 97 && k <= 122

  (** Returns [true] for `'A'..'Z'` or `'a'..'z'`. *)
  let is_letter (c : char) : bool = is_upper c || is_lower c

  (** Returns [true] for `'0'..'9'`. *)
  let is_digit (c : char) : bool =
    let k = code c in
    k >= 48 && k <= 57

  (** Returns [true] for ASCII letters or digits. *)
  let is_alphanum (c : char) : bool = is_letter c || is_digit c

  (** Returns [true] for space (`32`) or ASCII whitespace (`9..13`). *)
  let is_white (c : char) : bool =
    let k = code c in
    k = 32 || (k >= 9 && k <= 13)

  (** Returns [true] for space (`32`) or horizontal tab (`9`). *)
  let is_blank (c : char) : bool =
    let k = code c in
    k = 32 || k = 9

  (** Returns [true] for `'!'..'~'` (`0x21..0x7e`). *)
  let is_graphic (c : char) : bool =
    let k = code c in
    k >= 0x21 && k <= 0x7e

  (** Returns [true] for `' '..'~'` (`0x20..0x7e`). *)
  let is_print (c : char) : bool =
    let k = code c in
    k >= 0x20 && k <= 0x7e

  (** Returns [true] for `0x00..0x1f` or `0x7f`. *)
  let is_control (c : char) : bool =
    let k = code c in
    k <= 0x1f || k = 0x7f

  (** Converts `'0'..'9'` to `0..9`, raising [Invalid_argument] otherwise. *)
  let digit_to_int (c : char) : int =
    let k = code c in
    if k >= 48 && k <= 57 then k - 48 else invalid_arg "Char.Ascii.digit_to_int"

  (** Converts `0..9` to `'0'..'9'`, raising [Invalid_argument] otherwise. *)
  let digit_of_int (n : int) : char =
    if n < 0 || n > 9 then invalid_arg "Char.Ascii.digit_of_int" else unsafe_chr (48 + n)

  (** Returns [true] for `'0'..'9'`, `'a'..'f'`, or `'A'..'F'`. *)
  let is_hex_digit (c : char) : bool =
    let k = code c in
    (k >= 48 && k <= 57) || (k >= 65 && k <= 70) || (k >= 97 && k <= 102)

  (** Converts a hex digit to `0..15`, raising [Invalid_argument] otherwise. *)
  let hex_digit_to_int (c : char) : int =
    let k = code c in
    if k >= 48 && k <= 57 then k - 48
    else if k >= 65 && k <= 70 then k - 55
    else if k >= 97 && k <= 102 then k - 87
    else invalid_arg "Char.Ascii.hex_digit_to_int"

  (** Converts `0..15` to lowercase hexadecimal digit `'0'..'9'` / `'a'..'f'`. *)
  let lower_hex_digit_of_int (n : int) : char =
    if n < 0 || n > 15 then invalid_arg "Char.Ascii.lower_hex_digit_of_int"
    else if n < 10 then unsafe_chr (48 + n)
    else unsafe_chr (87 + n)

  (** Converts `0..15` to uppercase hexadecimal digit `'0'..'9'` / `'A'..'F'`. *)
  let upper_hex_digit_of_int (n : int) : char =
    if n < 0 || n > 15 then invalid_arg "Char.Ascii.upper_hex_digit_of_int"
    else if n < 10 then unsafe_chr (48 + n)
    else unsafe_chr (55 + n)

  (** Maps `'a'..'z'` to `'A'..'Z'`. *)
  let uppercase (c : char) : char = uppercase_ascii c

  (** Maps `'A'..'Z'` to `'a'..'z'`. *)
  let lowercase (c : char) : char = lowercase_ascii c

  (** Equality on characters. *)
  let equal (c1 : char) (c2 : char) : bool = equal c1 c2

  (** Comparison on characters. *)
  let compare (c1 : char) (c2 : char) : int = compare c1 c2
end
