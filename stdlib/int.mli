(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int] — 63-bit signed tagged integer constants,
    wrapping arithmetic, truncating vs Euclidean division, bitwise operations, total ordering, and hashing. *)

(** 63-bit signed integer type alias. *)
type t = int

(** Additive identity `0`. *)
val zero : int

(** Multiplicative identity `1`. *)
val one : int

(** Constant `-1`. *)
val minus_one : int

(** Greatest representable 63-bit signed integer ($2^{62} - 1$). *)
val max_int : int

(** Least representable 63-bit signed integer ($-2^{62}$). *)
val min_int : int

(** Bit width of OCaml tagged integers excluding the GC tag bit (`63` on 64-bit targets). *)
val size : int

(** Wrapping negation `-x`. *)
val neg : int -> int

(** Wrapping addition `x + y`. *)
val add : int -> int -> int

(** Wrapping subtraction `x - y`. *)
val sub : int -> int -> int

(** Wrapping multiplication `x * y`. *)
val mul : int -> int -> int

(** Truncating-toward-zero division `x / y`; raises [Division_by_zero] when `y = 0`. *)
val div : int -> int -> int

(** Truncating remainder `x mod y` satisfying `x = div x y * y + rem x y`; raises [Division_by_zero] when `y = 0`. *)
val rem : int -> int -> int

(** [ediv x y] computes Euclidean integer division satisfying `x = ediv x y * y + erem x y` with
    `0 <= erem x y < abs y`. Raises [Division_by_zero] when `y = 0`.
    @param x dividend.
    @param y non-zero divisor.
    @return Euclidean quotient. *)
val ediv : int -> int -> int

(** [erem x y] computes the non-negative Euclidean remainder in `[0, abs y)`.
    Raises [Division_by_zero] when `y = 0`.
    @param x dividend.
    @param y non-zero divisor.
    @return non-negative Euclidean remainder. *)
val erem : int -> int -> int

(** [fdiv x y] computes floor integer division rounding toward $-\infty$ (OCaml 5.5+).
    Raises [Division_by_zero] when `y = 0`. *)
val fdiv : int -> int -> int

(** [cdiv x y] computes ceiling integer division rounding toward $+\infty$ (OCaml 5.5+).
    Raises [Division_by_zero] when `y = 0`. *)
val cdiv : int -> int -> int

(** Successor `x + 1` (wrapping). *)
val succ : int -> int

(** Predecessor `x - 1` (wrapping). *)
val pred : int -> int

(** Absolute value `abs x`. *)
val abs : int -> int

(** Bitwise AND `x land y`. *)
val logand : int -> int -> int

(** Bitwise inclusive OR `x lor y`. *)
val logor : int -> int -> int

(** Bitwise exclusive OR `x lxor y`. *)
val logxor : int -> int -> int

(** Bitwise complement `lnot x`. *)
val lognot : int -> int

(** Logical shift left `x lsl k` (`0 <= k < 63`). *)
val shift_left : int -> int -> int

(** Arithmetic sign-extending shift right `x asr k` (`0 <= k < 63`). *)
val shift_right : int -> int -> int

(** Logical zero-extending shift right `x lsr k` (`0 <= k < 63`). *)
val shift_right_logical : int -> int -> int

(** [popcount x] returns the number of `1`-bits in the 63-bit binary representation of [x] (OCaml 5.5+). *)
val popcount : int -> int

(** [leading_zeros x] returns the number of leading `0`-bits in the 63-bit binary representation of [x] (`63` for `0`) (OCaml 5.5+). *)
val leading_zeros : int -> int

(** [trailing_zeros x] returns the number of trailing `0`-bits in the 63-bit binary representation of [x] (`63` for `0`) (OCaml 5.5+). *)
val trailing_zeros : int -> int

(** [leading_sign_bits x] returns the number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
val leading_sign_bits : int -> int

(** [signed_bitsize x] returns the minimal number of bits (`1 .. size`) needed to represent [x] in two's complement (OCaml 5.5+). *)
val signed_bitsize : int -> int

(** [unsigned_bitsize x] returns the minimal number of bits (`0 .. size`) needed to represent [x] as an unsigned 63-bit value (OCaml 5.5+). *)
val unsigned_bitsize : int -> int

(** Equality predicate on integers. *)
val equal : int -> int -> bool

(** Total signed ordering returning `-1`, `0`, or `1`. *)
val compare : int -> int -> int

(** Unsigned 63-bit comparison treating negative values as `[2^62 .. 2^63 - 1]`. *)
val unsigned_compare : int -> int -> int

(** Minimum of two integers. *)
val min : int -> int -> int

(** Maximum of two integers. *)
val max : int -> int -> int

(** Converts an integer to the nearest IEEE-754 double. *)
val to_float : int -> float

(** Truncates an IEEE-754 double toward zero into an integer. *)
val of_float : float -> int

(** Formats an integer in signed base 10. *)
val to_string : int -> string

(** Seeded 30-bit integer hash function. *)
val seeded_hash : int -> int -> int

(** Unseeded 30-bit integer hash function. *)
val hash : int -> int
