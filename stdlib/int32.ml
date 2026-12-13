(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int32] — 32-bit signed integers, Euclidean
    and unsigned division, IEEE-754 float32 bit casts, ordering, and hashing. *)

(** 32-bit signed integer type alias. *)
type t = int32

(** 32-bit negation primitive. *)
external neg : int32 -> int32 = "%int32_neg"

(** 32-bit addition primitive. *)
external add : int32 -> int32 -> int32 = "%int32_add"

(** 32-bit subtraction primitive. *)
external sub : int32 -> int32 -> int32 = "%int32_sub"

(** 32-bit multiplication primitive. *)
external mul : int32 -> int32 -> int32 = "%int32_mul"

(** 32-bit signed division primitive. *)
external div : int32 -> int32 -> int32 = "%int32_div"

(** 32-bit signed remainder primitive. *)
external rem : int32 -> int32 -> int32 = "%int32_mod"

(** 32-bit bitwise AND primitive. *)
external logand : int32 -> int32 -> int32 = "%int32_and"

(** 32-bit bitwise OR primitive. *)
external logor : int32 -> int32 -> int32 = "%int32_or"

(** 32-bit bitwise XOR primitive. *)
external logxor : int32 -> int32 -> int32 = "%int32_xor"

(** 32-bit logical shift left primitive. *)
external shift_left : int32 -> int -> int32 = "%int32_lsl"

(** 32-bit arithmetic shift right primitive. *)
external shift_right : int32 -> int -> int32 = "%int32_asr"

(** 32-bit logical shift right primitive. *)
external shift_right_logical : int32 -> int -> int32 = "%int32_lsr"

(** Int-to-int32 narrowing primitive. *)
external of_int : int -> int32 = "%int32_of_int"

(** Int32-to-int sign-extending primitive. *)
external to_int : int32 -> int = "%int32_to_int"

(** Int32-to-float conversion primitive. *)
external to_float : int32 -> float = "caml_int32_to_float"

(** Float-to-int32 truncation primitive. *)
external of_float : float -> int32 = "caml_int32_of_float"

(** Float32 bit reinterpretation primitive. *)
external bits_of_float : float -> int32 = "caml_int32_bits_of_float"

(** Float32 reconstruction primitive. *)
external float_of_bits : int32 -> float = "caml_int32_float_of_bits"

(** Runtime int32 formatting primitive. *)
external caml_int32_format : string -> int32 -> string = "caml_int32_format"

(** Runtime int32 parsing primitive. *)
external of_string : string -> int32 = "caml_int32_of_string"

(** 32-bit zero (`0l`). *)
let zero : int32 = 0l

(** 32-bit one (`1l`). *)
let one : int32 = 1l

(** 32-bit minus one (`-1l`). *)
let minus_one : int32 = -1l

(** Least 32-bit signed integer (`shift_left 1l 31`). *)
let min_int : int32 = shift_left 1l 31

(** Greatest 32-bit signed integer (`sub min_int 1l`). *)
let max_int : int32 = sub min_int 1l

(** Bit width (`32`). *)
let size : int = 32

(** Wrapping successor. *)
let succ (x : int32) : int32 = add x 1l

(** Wrapping predecessor. *)
let pred (x : int32) : int32 = sub x 1l

(** Signed absolute value. *)
let abs (x : int32) : int32 = if x >= 0l then x else neg x

(** Bitwise complement. *)
let lognot (x : int32) : int32 = logxor x (-1l)

(** Euclidean 32-bit division. *)
let ediv (x : int32) (y : int32) : int32 =
  let q = div x y in
  let r = rem x y in
  if r >= 0l then q else if y > 0l then sub q 1l else add q 1l

(** Euclidean 32-bit remainder. *)
let erem (x : int32) (y : int32) : int32 =
  let r = rem x y in
  if r >= 0l then r else if y > 0l then add r y else sub r y

(** Floor 32-bit signed division rounding toward $-\infty$ (OCaml 5.5+). *)
let fdiv (x : int32) (y : int32) : int32 =
  let q = div x y in
  let r = rem x y in
  if r <> 0l && logxor x y < 0l then sub q 1l else q

(** Ceiling 32-bit signed division rounding toward $+\infty$ (OCaml 5.5+). *)
let cdiv (x : int32) (y : int32) : int32 =
  let q = div x y in
  let r = rem x y in
  if r <> 0l && logxor x y >= 0l then add q 1l else q

(** Zero-extends [x] into a non-negative 63-bit OCaml [int]. *)
let to_uint63 (x : int32) : int = to_int x land 0xffffffff

(** Number of `1`-bits in the 32-bit binary representation of [x] (OCaml 5.5+). *)
let popcount (x : int32) : int =
  let u0 = to_uint63 x in
  let u1 = u0 - ((u0 lsr 1) land 0x55555555) in
  let u2 = (u1 land 0x33333333) + ((u1 lsr 2) land 0x33333333) in
  let u3 = (u2 + (u2 lsr 4)) land 0x0f0f0f0f in
  ((u3 * 0x01010101) lsr 24) land 0x3f

(** Number of leading `0`-bits in the 32-bit binary representation of [x] (OCaml 5.5+). *)
let leading_zeros (x : int32) : int =
  let u0 = to_uint63 x in
  if u0 = 0 then
    32
  else
    let (u1, n1) = if u0 lsr 16 = 0 then (u0 lsl 16, 16) else (u0, 0) in
    let (u2, n2) = if u1 lsr 24 = 0 then (u1 lsl 8, n1 + 8) else (u1, n1) in
    let (u3, n3) = if u2 lsr 28 = 0 then (u2 lsl 4, n2 + 4) else (u2, n2) in
    let (u4, n4) = if u3 lsr 30 = 0 then (u3 lsl 2, n3 + 2) else (u3, n3) in
    if u4 lsr 31 = 0 then n4 + 1 else n4

(** Number of trailing `0`-bits in the 32-bit binary representation of [x] (OCaml 5.5+). *)
let trailing_zeros (x : int32) : int =
  let u0 = to_uint63 x in
  if u0 = 0 then
    32
  else
    let (u1, n1) = if u0 land 0xffff = 0 then (u0 lsr 16, 16) else (u0, 0) in
    let (u2, n2) = if u1 land 0xff = 0 then (u1 lsr 8, n1 + 8) else (u1, n1) in
    let (u3, n3) = if u2 land 0xf = 0 then (u2 lsr 4, n2 + 4) else (u2, n2) in
    let (u4, n4) = if u3 land 0x3 = 0 then (u3 lsr 2, n3 + 2) else (u3, n3) in
    if u4 land 0x1 = 0 then n4 + 1 else n4

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
let leading_sign_bits (x : int32) : int =
  if x >= 0l then leading_zeros x - 1 else leading_zeros (lognot x) - 1

(** Minimal two's-complement bit width (`1 .. 32`) needed to represent [x] (OCaml 5.5+). *)
let signed_bitsize (x : int32) : int = size - leading_sign_bits x

(** Minimal unsigned 32-bit width (`0 .. 32`) needed to represent [x] (OCaml 5.5+). *)
let unsigned_bitsize (x : int32) : int = size - leading_zeros x

(** Unsigned 32-bit division via exact 63-bit unsigned arithmetic on 64-bit targets. *)
let unsigned_div (x : int32) (y : int32) : int32 =
  if y = 0l then raise Division_by_zero else of_int (to_uint63 x / to_uint63 y)

(** Unsigned 32-bit remainder via exact 63-bit unsigned arithmetic on 64-bit targets. *)
let unsigned_rem (x : int32) (y : int32) : int32 =
  if y = 0l then raise Division_by_zero else of_int (to_uint63 x mod to_uint63 y)

(** Zero-extends [x] to `Some [0 .. 2^32 - 1]`. *)
let unsigned_to_int (x : int32) : int option = Some (to_uint63 x)

(** Formats [x] in signed decimal. *)
let to_string (x : int32) : string = caml_int32_format "%d" x

(** Parses a 32-bit integer option without raising on malformed syntax. *)
let of_string_opt (s : string) : int32 option =
  try Some (of_string s) with Failure _ -> None

(** Equality on [int32]. *)
let equal (x : t) (y : t) : bool = x = y

(** Total signed comparison on [int32]. *)
let compare (x : t) (y : t) : int = if x < y then -1 else if x > y then 1 else 0

(** Unsigned 32-bit comparison via sign-bit flip. *)
let unsigned_compare (x : t) (y : t) : int = compare (logxor x min_int) (logxor y min_int)

(** Minimum of two [int32] values. *)
let min (x : t) (y : t) : t = if x <= y then x else y

(** Maximum of two [int32] values. *)
let max (x : t) (y : t) : t = if x >= y then x else y

(** Seeded 30-bit hash of [int32]. *)
let seeded_hash (seed : int) (x : t) : int =
  let h = (seed lxor to_uint63 x) * 0x9e3779b1 in
  let h2 = (h lxor (h lsr 16)) * 0x85ebca6b in
  (h2 lxor (h2 lsr 13)) land 0x3fffffff

(** Unseeded 30-bit hash of [int32]. *)
let hash (x : t) : int = seeded_hash 0 x
