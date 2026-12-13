(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Nativeint] — 64-bit native machine-word
    signed integers, Euclidean and unsigned division, ordering, and hashing. *)

(** Native machine-word signed integer type alias. *)
type t = nativeint

(** Native negation primitive. *)
external neg : nativeint -> nativeint = "%nativeint_neg"

(** Native addition primitive. *)
external add : nativeint -> nativeint -> nativeint = "%nativeint_add"

(** Native subtraction primitive. *)
external sub : nativeint -> nativeint -> nativeint = "%nativeint_sub"

(** Native multiplication primitive. *)
external mul : nativeint -> nativeint -> nativeint = "%nativeint_mul"

(** Native signed division primitive. *)
external div : nativeint -> nativeint -> nativeint = "%nativeint_div"

(** Native signed remainder primitive. *)
external rem : nativeint -> nativeint -> nativeint = "%nativeint_mod"

(** Native bitwise AND primitive. *)
external logand : nativeint -> nativeint -> nativeint = "%nativeint_and"

(** Native bitwise OR primitive. *)
external logor : nativeint -> nativeint -> nativeint = "%nativeint_or"

(** Native bitwise XOR primitive. *)
external logxor : nativeint -> nativeint -> nativeint = "%nativeint_xor"

(** Native logical shift left primitive. *)
external shift_left : nativeint -> int -> nativeint = "%nativeint_lsl"

(** Native arithmetic shift right primitive. *)
external shift_right : nativeint -> int -> nativeint = "%nativeint_asr"

(** Native logical shift right primitive. *)
external shift_right_logical : nativeint -> int -> nativeint = "%nativeint_lsr"

(** Int-to-nativeint widening primitive. *)
external of_int : int -> nativeint = "%nativeint_of_int"

(** Nativeint-to-int narrowing primitive. *)
external to_int : nativeint -> int = "%nativeint_to_int"

(** Int32-to-nativeint sign-extending primitive. *)
external of_int32 : int32 -> nativeint = "caml_nativeint_of_int32"

(** Nativeint-to-int32 narrowing primitive. *)
external to_int32 : nativeint -> int32 = "caml_nativeint_to_int32"

(** Nativeint-to-float conversion primitive. *)
external to_float : nativeint -> float = "caml_nativeint_to_float"

(** Float-to-nativeint truncation primitive. *)
external of_float : float -> nativeint = "caml_nativeint_of_float"

(** Runtime nativeint formatting primitive. *)
external caml_nativeint_format : string -> nativeint -> string = "caml_nativeint_format"

(** Runtime nativeint parsing primitive. *)
external of_string : string -> nativeint = "caml_nativeint_of_string"

(** Native zero (`0n`). *)
let zero : nativeint = 0n

(** Native one (`1n`). *)
let one : nativeint = 1n

(** Native minus one (`-1n`). *)
let minus_one : nativeint = -1n

(** Machine word bit width (`64`). *)
let size : int = 64

(** Least signed [nativeint] (`shift_left 1n 63`). *)
let min_int : nativeint = shift_left 1n 63

(** Greatest signed [nativeint] (`sub min_int 1n`). *)
let max_int : nativeint = sub min_int 1n

(** Wrapping successor. *)
let succ (x : nativeint) : nativeint = add x 1n

(** Wrapping predecessor. *)
let pred (x : nativeint) : nativeint = sub x 1n

(** Signed absolute value. *)
let abs (x : nativeint) : nativeint = if x >= 0n then x else neg x

(** Bitwise complement. *)
let lognot (x : nativeint) : nativeint = logxor x (-1n)

(** Equality on [nativeint]. *)
let equal (x : t) (y : t) : bool = x = y

(** Total signed comparison on [nativeint]. *)
let compare (x : t) (y : t) : int = if x < y then -1 else if x > y then 1 else 0

(** Unsigned comparison via sign-bit flip. *)
let unsigned_compare (x : t) (y : t) : int = compare (logxor x min_int) (logxor y min_int)

(** Euclidean division. *)
let ediv (x : nativeint) (y : nativeint) : nativeint =
  let q = div x y in
  let r = rem x y in
  if r >= 0n then q else if y > 0n then sub q 1n else add q 1n

(** Non-negative Euclidean remainder. *)
let erem (x : nativeint) (y : nativeint) : nativeint =
  let r = rem x y in
  if r >= 0n then r else if y > 0n then add r y else sub r y

(** Floor signed division rounding toward $-\infty$ (OCaml 5.5+). *)
let fdiv (x : nativeint) (y : nativeint) : nativeint =
  let q = div x y in
  let r = rem x y in
  if r <> 0n && logxor x y < 0n then sub q 1n else q

(** Ceiling signed division rounding toward $+\infty$ (OCaml 5.5+). *)
let cdiv (x : nativeint) (y : nativeint) : nativeint =
  let q = div x y in
  let r = rem x y in
  if r <> 0n && logxor x y >= 0n then add q 1n else q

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

(** Counts trailing zero bits in a 32-bit unsigned integer chunk (`0 .. 0xffffffff`). *)
let ctz32 (u0 : int) : int =
  if u0 = 0 then
    32
  else
    let (u1, n1) = if u0 land 0xffff = 0 then (u0 lsr 16, 16) else (u0, 0) in
    let (u2, n2) = if u1 land 0xff = 0 then (u1 lsr 8, n1 + 8) else (u1, n1) in
    let (u3, n3) = if u2 land 0xf = 0 then (u2 lsr 4, n2 + 4) else (u2, n2) in
    let (u4, n4) = if u3 land 0x3 = 0 then (u3 lsr 2, n3 + 2) else (u3, n3) in
    if u4 land 0x1 = 0 then n4 + 1 else n4

(** Number of `1`-bits in the 64-bit binary representation of [x] (OCaml 5.5+). *)
let popcount (x : nativeint) : int =
  let lo = to_int (logand x 0xffffffffn) in
  let hi = to_int (shift_right_logical x 32) in
  pop32 lo + pop32 hi

(** Number of leading `0`-bits in the 64-bit binary representation of [x] (OCaml 5.5+). *)
let leading_zeros (x : nativeint) : int =
  let hi = to_int (shift_right_logical x 32) in
  if hi <> 0 then clz32 hi else 32 + clz32 (to_int (logand x 0xffffffffn))

(** Number of trailing `0`-bits in the 64-bit binary representation of [x] (OCaml 5.5+). *)
let trailing_zeros (x : nativeint) : int =
  let lo = to_int (logand x 0xffffffffn) in
  if lo <> 0 then ctz32 lo else 32 + ctz32 (to_int (shift_right_logical x 32))

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
let leading_sign_bits (x : nativeint) : int =
  if x >= 0n then leading_zeros x - 1 else leading_zeros (lognot x) - 1

(** Minimal two's-complement bit width (`1 .. 64`) needed to represent [x] (OCaml 5.5+). *)
let signed_bitsize (x : nativeint) : int = size - leading_sign_bits x

(** Minimal unsigned 64-bit width (`0 .. 64`) needed to represent [x] (OCaml 5.5+). *)
let unsigned_bitsize (x : nativeint) : int = size - leading_zeros x

(** Unsigned 64-bit nativeint division. *)
let unsigned_div (n : nativeint) (d : nativeint) : nativeint =
  if d = 0n then raise Division_by_zero
  else if d < 0n then if unsigned_compare n d < 0 then 0n else 1n
  else (
    let q = shift_left (div (shift_right_logical n 1) d) 1 in
    let r = sub n (mul q d) in
    if unsigned_compare r d >= 0 then add q 1n else q)

(** Unsigned 64-bit nativeint remainder. *)
let unsigned_rem (n : nativeint) (d : nativeint) : nativeint =
  sub n (mul (unsigned_div n d) d)

(** Converts unsigned [x] to `Some int` iff `0n <= x <= of_int max_int`. *)
let unsigned_to_int (x : nativeint) : int option =
  let max_i63 = shift_right_logical max_int 1 in
  if x >= 0n && x <= max_i63 then Some (to_int x) else None

(** Formats [x] in signed decimal. *)
let to_string (x : nativeint) : string = caml_nativeint_format "%d" x

(** Parses a [nativeint] option without raising on malformed syntax. *)
let of_string_opt (s : string) : nativeint option =
  try Some (of_string s) with Failure _ -> None

(** Minimum of two [nativeint] values. *)
let min (x : t) (y : t) : t = if x <= y then x else y

(** Maximum of two [nativeint] values. *)
let max (x : t) (y : t) : t = if x >= y then x else y

(** Seeded 30-bit hash of [nativeint]. *)
let seeded_hash (seed : int) (x : t) : int =
  let lo = to_int (logand x 0xffffffffn) in
  let hi = to_int (shift_right_logical x 32) in
  let h1 = (seed lxor lo) * 0x9e3779b1 in
  let h2 = ((h1 lxor hi) lxor (h1 lsr 16)) * 0x85ebca6b in
  (h2 lxor (h2 lsr 13)) land 0x3fffffff

(** Unseeded 30-bit hash of [nativeint]. *)
let hash (x : t) : int = seeded_hash 0 x
