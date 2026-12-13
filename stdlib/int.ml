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

(** Floor integer division rounding toward $-\infty$ (OCaml 5.5+). *)
let fdiv (x : int) (y : int) : int =
  let q = x / y in
  let r = x mod y in
  if r <> 0 && (x lxor y) < 0 then q - 1 else q

(** Ceiling integer division rounding toward $+\infty$ (OCaml 5.5+). *)
let cdiv (x : int) (y : int) : int =
  let q = x / y in
  let r = x mod y in
  if r <> 0 && (x lxor y) >= 0 then q + 1 else q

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

(** Counts set bits in a 32-bit unsigned integer chunk (`0 .. 0xffffffff`). *)
let pop32 (u0 : int) : int =
  let u1 = u0 - ((u0 lsr 1) land 0x55555555) in
  let u2 = (u1 land 0x33333333) + ((u1 lsr 2) land 0x33333333) in
  let u3 = (u2 + (u2 lsr 4)) land 0x0f0f0f0f in
  ((u3 * 0x01010101) lsr 24) land 0x3f

(** Counts leading zero bits in a 32-bit unsigned integer chunk (`0 .. 0xffffffff`). *)
let clz32 (u0 : int) : int =
  if u0 = 0 then
    32
  else
    let (u1, n1) = if u0 lsr 16 = 0 then (u0 lsl 16, 16) else (u0, 0) in
    let (u2, n2) = if u1 lsr 24 = 0 then (u1 lsl 8, n1 + 8) else (u1, n1) in
    let (u3, n3) = if u2 lsr 28 = 0 then (u2 lsl 4, n2 + 4) else (u2, n2) in
    let (u4, n4) = if u3 lsr 30 = 0 then (u3 lsl 2, n3 + 2) else (u3, n3) in
    if u4 lsr 31 = 0 then n4 + 1 else n4

(** Counts trailing zero bits in a non-zero 32-bit unsigned integer chunk. *)
let ctz32_nonzero (u0 : int) : int =
  let (u1, n1) = if u0 land 0xffff = 0 then (u0 lsr 16, 16) else (u0, 0) in
  let (u2, n2) = if u1 land 0xff = 0 then (u1 lsr 8, n1 + 8) else (u1, n1) in
  let (u3, n3) = if u2 land 0xf = 0 then (u2 lsr 4, n2 + 4) else (u2, n2) in
  let (u4, n4) = if u3 land 0x3 = 0 then (u3 lsr 2, n3 + 2) else (u3, n3) in
  if u4 land 0x1 = 0 then n4 + 1 else n4

(** Number of `1`-bits in the 63-bit binary representation of [x] (OCaml 5.5+). *)
let popcount (x : int) : int =
  pop32 (x land 0xffffffff) + pop32 ((x lsr 32) land 0x7fffffff)

(** Number of leading `0`-bits in the 63-bit binary representation of [x] (OCaml 5.5+). *)
let leading_zeros (x : int) : int =
  let hi = (x lsr 32) land 0x7fffffff in
  if hi <> 0 then clz32 hi - 1 else 31 + clz32 (x land 0xffffffff)

(** Number of trailing `0`-bits in the 63-bit binary representation of [x] (OCaml 5.5+). *)
let trailing_zeros (x : int) : int =
  let lo = x land 0xffffffff in
  if lo <> 0 then
    ctz32_nonzero lo
  else
    let hi = (x lsr 32) land 0x7fffffff in
    if hi <> 0 then 32 + ctz32_nonzero hi else 63

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
let leading_sign_bits (x : int) : int =
  if x >= 0 then leading_zeros x - 1 else leading_zeros (lognot x) - 1

(** Minimal two's-complement bit width (`1 .. 63`) needed to represent [x] (OCaml 5.5+). *)
let signed_bitsize (x : int) : int = size - leading_sign_bits x

(** Minimal unsigned 63-bit width (`0 .. 63`) needed to represent [x] (OCaml 5.5+). *)
let unsigned_bitsize (x : int) : int = size - leading_zeros x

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
