(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int64] — 64-bit signed integers, Euclidean
    and Hacker's-Delight unsigned 64-bit division, IEEE-754 bit casts, ordering, and hashing. *)

(** 64-bit signed integer type alias. *)
type t = int64

(** 64-bit negation primitive. *)
external neg : int64 -> int64 = "%int64_neg"

(** 64-bit addition primitive. *)
external add : int64 -> int64 -> int64 = "%int64_add"

(** 64-bit subtraction primitive. *)
external sub : int64 -> int64 -> int64 = "%int64_sub"

(** 64-bit multiplication primitive. *)
external mul : int64 -> int64 -> int64 = "%int64_mul"

(** 64-bit signed division primitive. *)
external div : int64 -> int64 -> int64 = "%int64_div"

(** 64-bit signed remainder primitive. *)
external rem : int64 -> int64 -> int64 = "%int64_mod"

(** 64-bit bitwise AND primitive. *)
external logand : int64 -> int64 -> int64 = "%int64_and"

(** 64-bit bitwise OR primitive. *)
external logor : int64 -> int64 -> int64 = "%int64_or"

(** 64-bit bitwise XOR primitive. *)
external logxor : int64 -> int64 -> int64 = "%int64_xor"

(** 64-bit logical shift left primitive. *)
external shift_left : int64 -> int -> int64 = "%int64_lsl"

(** 64-bit arithmetic shift right primitive. *)
external shift_right : int64 -> int -> int64 = "%int64_asr"

(** 64-bit logical shift right primitive. *)
external shift_right_logical : int64 -> int -> int64 = "%int64_lsr"

(** Int-to-int64 widening primitive. *)
external of_int : int -> int64 = "%int64_of_int"

(** Int64-to-int narrowing primitive. *)
external to_int : int64 -> int = "%int64_to_int"

(** Int32-to-int64 sign-extending primitive. *)
external of_int32 : int32 -> int64 = "caml_int64_of_int32"

(** Int64-to-int32 narrowing primitive. *)
external to_int32 : int64 -> int32 = "caml_int64_to_int32"

(** Nativeint-to-int64 widening primitive. *)
external of_nativeint : nativeint -> int64 = "caml_int64_of_nativeint"

(** Int64-to-nativeint narrowing primitive. *)
external to_nativeint : int64 -> nativeint = "caml_int64_to_nativeint"

(** Int64-to-float conversion primitive. *)
external to_float : int64 -> float = "caml_int64_to_float"

(** Float-to-int64 truncation primitive. *)
external of_float : float -> int64 = "caml_int64_of_float"

(** Float64 IEEE-754 bit extraction primitive. *)
external bits_of_float : float -> int64 = "caml_int64_bits_of_float"

(** Float64 IEEE-754 bit reconstruction primitive. *)
external float_of_bits : int64 -> float = "caml_int64_float_of_bits"

(** Runtime int64 formatting primitive. *)
external caml_int64_format : string -> int64 -> string = "caml_int64_format"

(** Runtime int64 parsing primitive. *)
external of_string : string -> int64 = "caml_int64_of_string"

(** 64-bit zero (`0L`). *)
let zero : int64 = 0L

(** 64-bit one (`1L`). *)
let one : int64 = 1L

(** 64-bit minus one (`-1L`). *)
let minus_one : int64 = -1L

(** Least 64-bit signed integer (`shift_left 1L 63`). *)
let min_int : int64 = shift_left 1L 63

(** Greatest 64-bit signed integer (`sub min_int 1L`). *)
let max_int : int64 = sub min_int 1L

(** Bit width (`64`). *)
let size : int = 64

(** Wrapping successor. *)
let succ (x : int64) : int64 = add x 1L

(** Wrapping predecessor. *)
let pred (x : int64) : int64 = sub x 1L

(** Signed absolute value. *)
let abs (x : int64) : int64 = if x >= 0L then x else neg x

(** Bitwise complement. *)
let lognot (x : int64) : int64 = logxor x (-1L)

(** Equality on [int64]. *)
let equal (x : t) (y : t) : bool = x = y

(** Total signed comparison on [int64]. *)
let compare (x : t) (y : t) : int = if x < y then -1 else if x > y then 1 else 0

(** Unsigned 64-bit comparison via sign-bit flip. *)
let unsigned_compare (x : t) (y : t) : int = compare (logxor x min_int) (logxor y min_int)

(** Euclidean 64-bit division. *)
let ediv (x : int64) (y : int64) : int64 =
  let q = div x y in
  let r = rem x y in
  if r >= 0L then q else if y > 0L then sub q 1L else add q 1L

(** Non-negative Euclidean 64-bit remainder. *)
let erem (x : int64) (y : int64) : int64 =
  let r = rem x y in
  if r >= 0L then r else if y > 0L then add r y else sub r y

(** Unsigned 64-bit division via half-word reduction when MSB is set. *)
let unsigned_div (n : int64) (d : int64) : int64 =
  if d = 0L then raise Division_by_zero
  else if d < 0L then if unsigned_compare n d < 0 then 0L else 1L
  else (
    let q = shift_left (div (shift_right_logical n 1) d) 1 in
    let r = sub n (mul q d) in
    if unsigned_compare r d >= 0 then add q 1L else q)

(** Unsigned 64-bit remainder `n - unsigned_div n d * d`. *)
let unsigned_rem (n : int64) (d : int64) : int64 =
  sub n (mul (unsigned_div n d) d)

(** Converts unsigned [x] to `Some int` iff `0L <= x <= of_int max_int`. *)
let unsigned_to_int (x : int64) : int option =
  let max_i63 = shift_right_logical max_int 1 in
  if x >= 0L && x <= max_i63 then Some (to_int x) else None

(** Formats [x] in signed decimal. *)
let to_string (x : int64) : string = caml_int64_format "%d" x

(** Parses a 64-bit integer option without raising on malformed syntax. *)
let of_string_opt (s : string) : int64 option =
  try Some (of_string s) with Failure _ -> None

(** Minimum of two [int64] values. *)
let min (x : t) (y : t) : t = if x <= y then x else y

(** Maximum of two [int64] values. *)
let max (x : t) (y : t) : t = if x >= y then x else y

(** Seeded 30-bit hash folding both 32-bit halves of [x]. *)
let seeded_hash (seed : int) (x : t) : int =
  let lo = to_int (logand x 0xffffffffL) in
  let hi = to_int (shift_right_logical x 32) in
  let h1 = (seed lxor lo) * 0x9e3779b1 in
  let h2 = ((h1 lxor hi) lxor (h1 lsr 16)) * 0x85ebca6b in
  (h2 lxor (h2 lsr 13)) land 0x3fffffff

(** Unseeded 30-bit hash of [x]. *)
let hash (x : t) : int = seeded_hash 0 x
