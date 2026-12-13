(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int32] — 32-bit two's-complement signed
    integers, Euclidean and unsigned division, IEEE-754 single-precision bit casts, and hashing. *)

(** 32-bit signed integer type alias. *)
type t = int32

(** 32-bit zero (`0l`). *)
val zero : int32

(** 32-bit one (`1l`). *)
val one : int32

(** 32-bit minus one (`-1l`). *)
val minus_one : int32

(** Greatest 32-bit signed integer (`2147483647l`, `0x7fff_ffffl`). *)
val max_int : int32

(** Least 32-bit signed integer (`-2147483648l`, `-0x8000_0000l`). *)
val min_int : int32

(** Bit width (`32`). *)
val size : int

(** Wrapping 32-bit negation. *)
val neg : int32 -> int32

(** Wrapping 32-bit addition. *)
val add : int32 -> int32 -> int32

(** Wrapping 32-bit subtraction. *)
val sub : int32 -> int32 -> int32

(** Wrapping 32-bit multiplication. *)
val mul : int32 -> int32 -> int32

(** Truncating signed 32-bit division; raises [Division_by_zero] when divisor is `0l`. *)
val div : int32 -> int32 -> int32

(** Truncating signed 32-bit remainder; raises [Division_by_zero] when divisor is `0l`. *)
val rem : int32 -> int32 -> int32

(** Euclidean 32-bit division with non-negative remainder; raises [Division_by_zero] when divisor is `0l`. *)
val ediv : int32 -> int32 -> int32

(** Non-negative Euclidean 32-bit remainder; raises [Division_by_zero] when divisor is `0l`. *)
val erem : int32 -> int32 -> int32

(** Floor 32-bit signed division rounding toward $-\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0l`. *)
val fdiv : int32 -> int32 -> int32

(** Ceiling 32-bit signed division rounding toward $+\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0l`. *)
val cdiv : int32 -> int32 -> int32

(** Unsigned 32-bit division; raises [Division_by_zero] when divisor is `0l`. *)
val unsigned_div : int32 -> int32 -> int32

(** Unsigned 32-bit remainder; raises [Division_by_zero] when divisor is `0l`. *)
val unsigned_rem : int32 -> int32 -> int32

(** Wrapping successor `add x 1l`. *)
val succ : int32 -> int32

(** Wrapping predecessor `sub x 1l`. *)
val pred : int32 -> int32

(** Signed 32-bit absolute value. *)
val abs : int32 -> int32

(** 32-bit bitwise AND. *)
val logand : int32 -> int32 -> int32

(** 32-bit bitwise OR. *)
val logor : int32 -> int32 -> int32

(** 32-bit bitwise XOR. *)
val logxor : int32 -> int32 -> int32

(** 32-bit bitwise complement. *)
val lognot : int32 -> int32

(** Logical shift left (`0 <= k < 32`). *)
val shift_left : int32 -> int -> int32

(** Arithmetic sign-extending shift right (`0 <= k < 32`). *)
val shift_right : int32 -> int -> int32

(** Logical zero-extending shift right (`0 <= k < 32`). *)
val shift_right_logical : int32 -> int -> int32

(** Number of `1`-bits in the 32-bit binary representation of [x] (OCaml 5.5+). *)
val popcount : int32 -> int

(** Number of leading `0`-bits in the 32-bit binary representation of [x] (`32` for `0l`) (OCaml 5.5+). *)
val leading_zeros : int32 -> int

(** Number of trailing `0`-bits in the 32-bit binary representation of [x] (`32` for `0l`) (OCaml 5.5+). *)
val trailing_zeros : int32 -> int

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
val leading_sign_bits : int32 -> int

(** Minimal two's-complement bit width (`1 .. 32`) needed to represent [x] (OCaml 5.5+). *)
val signed_bitsize : int32 -> int

(** Minimal unsigned 32-bit width (`0 .. 32`) needed to represent [x] (OCaml 5.5+). *)
val unsigned_bitsize : int32 -> int

(** Converts an OCaml [int] (modulo $2^{32}$) to [int32]. *)
val of_int : int -> int32

(** Sign-extends [int32] to an OCaml 63-bit [int]. *)
val to_int : int32 -> int

(** Zero-extends [int32] as an unsigned 32-bit value in `Some [0 .. 2^32 - 1]`. *)
val unsigned_to_int : int32 -> int option

(** Converts [int32] to IEEE-754 [float]. *)
val to_float : int32 -> float

(** Truncates [float] toward zero into [int32]. *)
val of_float : float -> int32

(** Reinterprets the IEEE-754 single-precision float representation of [x] as raw 32-bit bits. *)
val bits_of_float : float -> int32

(** Reinterprets raw 32-bit IEEE-754 single-precision bits as an OCaml [float]. *)
val float_of_bits : int32 -> float

(** Formats [int32] in signed base 10. *)
val to_string : int32 -> string

(** Parses a 32-bit integer literal, returning [None] on syntax or overflow error. *)
val of_string_opt : string -> int32 option

(** Parses a 32-bit integer literal, raising [Failure] on syntax or overflow error. *)
val of_string : string -> int32

(** Equality predicate on [int32]. *)
val equal : t -> t -> bool

(** Total signed comparison on [int32]. *)
val compare : t -> t -> int

(** Unsigned 32-bit comparison on [int32]. *)
val unsigned_compare : t -> t -> int

(** Minimum of two [int32] values. *)
val min : t -> t -> t

(** Maximum of two [int32] values. *)
val max : t -> t -> t

(** Seeded 30-bit hash of [int32]. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit hash of [int32]. *)
val hash : t -> int
