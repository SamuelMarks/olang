(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Int64] — 64-bit two's-complement signed
    integers, Euclidean and unsigned division, IEEE-754 double-precision bit casts, and hashing. *)

(** 64-bit signed integer type alias. *)
type t = int64

(** 64-bit zero (`0L`). *)
val zero : int64

(** 64-bit one (`1L`). *)
val one : int64

(** 64-bit minus one (`-1L`). *)
val minus_one : int64

(** Greatest 64-bit signed integer (`0x7fff_ffff_ffff_ffffL`). *)
val max_int : int64

(** Least 64-bit signed integer (`-0x8000_0000_0000_0000L`). *)
val min_int : int64

(** Bit width (`64`). *)
val size : int

(** Wrapping 64-bit negation. *)
val neg : int64 -> int64

(** Wrapping 64-bit addition. *)
val add : int64 -> int64 -> int64

(** Wrapping 64-bit subtraction. *)
val sub : int64 -> int64 -> int64

(** Wrapping 64-bit multiplication. *)
val mul : int64 -> int64 -> int64

(** Truncating signed 64-bit division; raises [Division_by_zero] when divisor is `0L`. *)
val div : int64 -> int64 -> int64

(** Truncating signed 64-bit remainder; raises [Division_by_zero] when divisor is `0L`. *)
val rem : int64 -> int64 -> int64

(** Euclidean 64-bit division; raises [Division_by_zero] when divisor is `0L`. *)
val ediv : int64 -> int64 -> int64

(** Non-negative Euclidean 64-bit remainder; raises [Division_by_zero] when divisor is `0L`. *)
val erem : int64 -> int64 -> int64

(** Floor 64-bit signed division rounding toward $-\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0L`. *)
val fdiv : int64 -> int64 -> int64

(** Ceiling 64-bit signed division rounding toward $+\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0L`. *)
val cdiv : int64 -> int64 -> int64

(** Unsigned 64-bit division; raises [Division_by_zero] when divisor is `0L`. *)
val unsigned_div : int64 -> int64 -> int64

(** Unsigned 64-bit remainder; raises [Division_by_zero] when divisor is `0L`. *)
val unsigned_rem : int64 -> int64 -> int64

(** Wrapping successor `add x 1L`. *)
val succ : int64 -> int64

(** Wrapping predecessor `sub x 1L`. *)
val pred : int64 -> int64

(** Signed 64-bit absolute value. *)
val abs : int64 -> int64

(** 64-bit bitwise AND. *)
val logand : int64 -> int64 -> int64

(** 64-bit bitwise OR. *)
val logor : int64 -> int64 -> int64

(** 64-bit bitwise XOR. *)
val logxor : int64 -> int64 -> int64

(** 64-bit bitwise complement. *)
val lognot : int64 -> int64

(** Logical shift left (`0 <= k < 64`). *)
val shift_left : int64 -> int -> int64

(** Arithmetic sign-extending shift right (`0 <= k < 64`). *)
val shift_right : int64 -> int -> int64

(** Logical zero-extending shift right (`0 <= k < 64`). *)
val shift_right_logical : int64 -> int -> int64

(** Number of `1`-bits in the 64-bit binary representation of [x] (OCaml 5.5+). *)
val popcount : int64 -> int

(** Number of leading `0`-bits in the 64-bit binary representation of [x] (`64` for `0L`) (OCaml 5.5+). *)
val leading_zeros : int64 -> int

(** Number of trailing `0`-bits in the 64-bit binary representation of [x] (`64` for `0L`) (OCaml 5.5+). *)
val trailing_zeros : int64 -> int

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
val leading_sign_bits : int64 -> int

(** Minimal two's-complement bit width (`1 .. 64`) needed to represent [x] (OCaml 5.5+). *)
val signed_bitsize : int64 -> int

(** Minimal unsigned 64-bit width (`0 .. 64`) needed to represent [x] (OCaml 5.5+). *)
val unsigned_bitsize : int64 -> int

(** Widens a 63-bit OCaml [int] to [int64]. *)
val of_int : int -> int64

(** Narrows [int64] (modulo $2^{63}$) to an OCaml [int]. *)
val to_int : int64 -> int

(** Converts unsigned [int64] to `Some n` when `0 <= x <= Int.max_int`, or `None` otherwise. *)
val unsigned_to_int : int64 -> int option

(** Sign-extends [int32] to [int64]. *)
val of_int32 : int32 -> int64

(** Narrows [int64] (low 32 bits) to [int32]. *)
val to_int32 : int64 -> int32

(** Sign-extends [nativeint] to [int64]. *)
val of_nativeint : nativeint -> int64

(** Narrows [int64] to [nativeint]. *)
val to_nativeint : int64 -> nativeint

(** Converts [int64] to the nearest IEEE-754 double. *)
val to_float : int64 -> float

(** Truncates [float] toward zero into [int64]. *)
val of_float : float -> int64

(** Reinterprets an IEEE-754 double as its raw 64-bit IEEE bit pattern. *)
val bits_of_float : float -> int64

(** Reinterprets raw 64-bit IEEE-754 bits as an OCaml [float]. *)
val float_of_bits : int64 -> float

(** Formats [int64] in signed base 10. *)
val to_string : int64 -> string

(** Parses a 64-bit integer literal, returning [None] on syntax or overflow error. *)
val of_string_opt : string -> int64 option

(** Parses a 64-bit integer literal, raising [Failure] on syntax or overflow error. *)
val of_string : string -> int64

(** Equality predicate on [int64]. *)
val equal : t -> t -> bool

(** Total signed comparison on [int64]. *)
val compare : t -> t -> int

(** Unsigned 64-bit comparison on [int64]. *)
val unsigned_compare : t -> t -> int

(** Minimum of two [int64] values. *)
val min : t -> t -> t

(** Maximum of two [int64] values. *)
val max : t -> t -> t

(** Seeded 30-bit hash of [int64]. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit hash of [int64]. *)
val hash : t -> int
