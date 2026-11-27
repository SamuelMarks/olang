(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int] — 63-bit signed integer arithmetic,
    Euclidean division/remainder, bitwise shifts, ordering, and hashing. *)

(** 63-bit signed integer type alias. *)
type t = int

(** Runtime integer formatting primitive. *)
external caml_format_int : string -> int -> string = "caml_format_int"

(** Integer-to-float primitive. *)
external to_float : int -> float = "%floatofint"

(** Float-to-integer truncation primitive. *)
external of_float : float -> int = "%intoffloat"

(** Additive identity `0`. *)
let zero : int = 0

(** Multiplicative identity `1`. *)
let one : int = 1

(** Constant `-1`. *)
let minus_one : int = -1

(** Least 63-bit signed integer (`1 lsl 62`). *)
let min_int : int = 1 lsl 62

(** Greatest 63-bit signed integer (`min_int - 1`). *)
let max_int : int = min_int - 1

(** Tagged integer bit width on 64-bit platforms. *)
let size : int = 63

(** Wrapping negation. *)
let neg (x : int) : int = -x

(** Wrapping addition. *)
let add (x : int) (y : int) : int = x + y

(** Wrapping subtraction. *)
let sub (x : int) (y : int) : int = x - y

(** Wrapping multiplication. *)
let mul (x : int) (y : int) : int = x * y

(** Truncating division. *)
let div (x : int) (y : int) : int = x / y

(** Truncating remainder. *)
let rem (x : int) (y : int) : int = x mod y

(** Euclidean division ensuring a non-negative remainder. *)
let ediv (x : int) (y : int) : int =
  let q = x / y in
  let r = x mod y in
  if r >= 0 then q else if y > 0 then q - 1 else q + 1

(** Non-negative Euclidean remainder in `[0, abs y)`. *)
let erem (x : int) (y : int) : int =
  let r = x mod y in
  if r >= 0 then r else if y > 0 then r + y else r - y

(** Successor `x + 1`. *)
let succ (x : int) : int = x + 1

(** Predecessor `x - 1`. *)
let pred (x : int) : int = x - 1

(** Absolute value. *)
let abs (x : int) : int = if x >= 0 then x else -x

(** Bitwise AND. *)
let logand (x : int) (y : int) : int = x land y

(** Bitwise OR. *)
let logor (x : int) (y : int) : int = x lor y

(** Bitwise XOR. *)
let logxor (x : int) (y : int) : int = x lxor y

(** Bitwise NOT. *)
let lognot (x : int) : int = x lxor -1

(** Logical shift left. *)
let shift_left (x : int) (k : int) : int = x lsl k

(** Arithmetic shift right. *)
let shift_right (x : int) (k : int) : int = x asr k

(** Logical shift right. *)
let shift_right_logical (x : int) (k : int) : int = x lsr k

(** Integer equality. *)
let equal (x : int) (y : int) : bool = x = y

(** Total signed comparison returning `-1`, `0`, or `1`. *)
let compare (x : int) (y : int) : int = if x < y then -1 else if x > y then 1 else 0

(** Unsigned 63-bit comparison via sign-bit flip (`x lxor min_int`). *)
let unsigned_compare (x : int) (y : int) : int = compare (x lxor min_int) (y lxor min_int)

(** Minimum of two integers. *)
let min (x : int) (y : int) : int = if x <= y then x else y

(** Maximum of two integers. *)
let max (x : int) (y : int) : int = if x >= y then x else y

(** Formats [x] in signed decimal. *)
let to_string (x : int) : string = caml_format_int "%d" x

(** Seeded 30-bit avalanching integer hash. *)
let seeded_hash (seed : int) (x : int) : int =
  let h = (seed lxor x) * 0x9e3779b1 in
  let h2 = (h lxor (h lsr 16)) * 0x85ebca6b in
  (h2 lxor (h2 lsr 13)) land 0x3fffffff

(** Unseeded 30-bit integer hash. *)
let hash (x : int) : int = seeded_hash 0 x
