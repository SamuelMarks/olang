(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Uchar] — 21-bit Unicode scalar validation,
    surrogate-skipping navigation, UTF-8/UTF-16 byte length calculation, and unboxed [utf_decode]
    bit-packing. *)

(** Unicode scalar value represented as an immediate integer in `[0x0000..0xD7FF]` or `[0xE000..0x10FFFF]`. *)
type t = int

(** Converts a [char] to its unsigned byte code `[0..255]`. *)
external char_code : char -> int = "%identity"

(** Unchecked integer-to-char conversion. *)
external unsafe_chr : int -> char = "%identity"

(** Minimum Unicode scalar value (`U+0000`). *)
let min : t = 0x0000

(** Maximum Unicode scalar value (`U+10FFFF`). *)
let max : t = 0x10FFFF

(** Byte Order Mark (`U+FEFF`). *)
let bom : t = 0xFEFF

(** Replacement character (`U+FFFD`). *)
let rep : t = 0xFFFD

(** [is_valid n] checks `(0 <= n <= 0xD7FF) || (0xE000 <= n <= 0x10FFFF)`. *)
let is_valid (n : int) : bool =
  (n >= 0x0000 && n <= 0xD7FF) || (n >= 0xE000 && n <= 0x10FFFF)

(** [unsafe_of_int n] returns [n] without bounds checks. *)
let unsafe_of_int (n : int) : t = n

(** [of_int n] validates [n] and raises [Invalid_argument] on surrogates or out-of-range integers. *)
let of_int (n : int) : t =
  if is_valid n then n else invalid_arg "Uchar.of_int"

(** [to_int u] returns the scalar code point of [u]. *)
let to_int (u : t) : int = u

(** [succ u] advances to the next Unicode scalar value, jumping across `0xD800..0xDFFF`. *)
let succ (u : t) : t =
  if u = 0xD7FF then 0xE000
  else if u = 0x10FFFF then invalid_arg "Uchar.succ"
  else u + 1

(** [pred u] steps back to the previous Unicode scalar value, jumping across `0xD800..0xDFFF`. *)
let pred (u : t) : t =
  if u = 0xE000 then 0xD7FF
  else if u = 0x0000 then invalid_arg "Uchar.pred"
  else u - 1

(** [is_char u] returns [true] iff `u <= 0xFF`. *)
let is_char (u : t) : bool = u <= 0xFF

(** [of_char c] widens Latin-1 [c] to `U+00XX`. *)
let of_char (c : char) : t = char_code c

(** [unsafe_to_char u] narrows [u] to [char] without checking `u <= 0xFF`. *)
let unsafe_to_char (u : t) : char = unsafe_chr u

(** [to_char u] narrows [u] in `0..0xFF` to [char], raising [Invalid_argument] otherwise. *)
let to_char (u : t) : char =
  if u > 0xFF then invalid_arg "Uchar.to_char" else unsafe_chr u

(** Tests Unicode scalar equality. *)
let equal (u1 : t) (u2 : t) : bool = u1 = u2

(** Compares Unicode scalar values in code-point order. *)
let compare (u1 : t) (u2 : t) : int = u1 - u2

(** Computes a 30-bit seeded hash of [u]. *)
let seeded_hash (seed : int) (u : t) : int =
  let x = (seed lxor (u + 0x9e3779b9)) * 0x85ebca6b in
  (x lxor (x lsr 13)) land 0x3fffffff

(** Computes an unseeded 30-bit hash of [u]. *)
let hash (u : t) : int = seeded_hash 0 u

(** Unallocated immediate UTF decode result:
    bit 27 = valid (`1`) vs invalid (`0`);
    bits 24..26 = consumed byte count `1..4`;
    bits 0..20 = decoded scalar value (`0..0x10FFFF`). *)
type utf_decode = int

(** [utf_decode_is_valid d] inspects validity bit 27. *)
let utf_decode_is_valid (d : utf_decode) : bool = (d lsr 27) land 1 = 1

(** [utf_decode_uchar d] extracts bits `0..20`. *)
let utf_decode_uchar (d : utf_decode) : t = d land 0x1FFFFF

(** [utf_decode_length d] extracts consumed byte count in bits `24..26`. *)
let utf_decode_length (d : utf_decode) : int = (d lsr 24) land 7

(** [utf_decode n u] packs validity bit `1`, byte count [n] (`1..4`), and scalar [u]. *)
let utf_decode (n : int) (u : t) : utf_decode =
  if n < 1 || n > 4 then invalid_arg "Uchar.utf_decode"
  else (1 lsl 27) lor (n lsl 24) lor u

(** [utf_decode_invalid n] packs validity bit `0`, byte count [n] (`1..4`), and `U+FFFD`. *)
let utf_decode_invalid (n : int) : utf_decode =
  if n < 1 || n > 4 then invalid_arg "Uchar.utf_decode_invalid"
  else (n lsl 24) lor rep

(** [utf_8_byte_length u] returns the UTF-8 encoded length (`1..4`) of [u]. *)
let utf_8_byte_length (u : t) : int =
  if u <= 0x007F then 1
  else if u <= 0x07FF then 2
  else if u <= 0xFFFF then 3
  else 4

(** [utf_16_byte_length u] returns the UTF-16 encoded byte length (`2` or `4`) of [u]. *)
let utf_16_byte_length (u : t) : int = if u <= 0xFFFF then 2 else 4
