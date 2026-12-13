(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Nativeint] — pointer-sized two's-complement
    signed integers (`64`-bit on native OCaml 5 targets), Euclidean and unsigned division, and hashing. *)

(** Native machine-word signed integer type alias. *)
type t = nativeint

(** Native zero (`0n`). *)
val zero : nativeint

(** Native one (`1n`). *)
val one : nativeint

(** Native minus one (`-1n`). *)
val minus_one : nativeint

(** Greatest signed [nativeint]. *)
val max_int : nativeint

(** Least signed [nativeint]. *)
val min_int : nativeint

(** Machine word bit width (`64` on 64-bit architectures). *)
val size : int

(** Wrapping negation. *)
val neg : nativeint -> nativeint

(** Wrapping addition. *)
val add : nativeint -> nativeint -> nativeint

(** Wrapping subtraction. *)
val sub : nativeint -> nativeint -> nativeint

(** Wrapping multiplication. *)
val mul : nativeint -> nativeint -> nativeint

(** Truncating signed division; raises [Division_by_zero] when divisor is `0n`. *)
val div : nativeint -> nativeint -> nativeint

(** Truncating signed remainder; raises [Division_by_zero] when divisor is `0n`. *)
val rem : nativeint -> nativeint -> nativeint

(** Euclidean division; raises [Division_by_zero] when divisor is `0n`. *)
val ediv : nativeint -> nativeint -> nativeint

(** Non-negative Euclidean remainder; raises [Division_by_zero] when divisor is `0n`. *)
val erem : nativeint -> nativeint -> nativeint

(** Floor signed division rounding toward $-\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0n`. *)
val fdiv : nativeint -> nativeint -> nativeint

(** Ceiling signed division rounding toward $+\infty$ (OCaml 5.5+); raises [Division_by_zero] when divisor is `0n`. *)
val cdiv : nativeint -> nativeint -> nativeint

(** Unsigned machine-word division; raises [Division_by_zero] when divisor is `0n`. *)
val unsigned_div : nativeint -> nativeint -> nativeint

(** Unsigned machine-word remainder; raises [Division_by_zero] when divisor is `0n`. *)
val unsigned_rem : nativeint -> nativeint -> nativeint

(** Wrapping successor `add x 1n`. *)
val succ : nativeint -> nativeint

(** Wrapping predecessor `sub x 1n`. *)
val pred : nativeint -> nativeint

(** Signed absolute value. *)
val abs : nativeint -> nativeint

(** Bitwise AND. *)
val logand : nativeint -> nativeint -> nativeint

(** Bitwise OR. *)
val logor : nativeint -> nativeint -> nativeint

(** Bitwise XOR. *)
val logxor : nativeint -> nativeint -> nativeint

(** Bitwise complement. *)
val lognot : nativeint -> nativeint

(** Logical shift left. *)
val shift_left : nativeint -> int -> nativeint

(** Arithmetic sign-extending shift right. *)
val shift_right : nativeint -> int -> nativeint

(** Logical zero-extending shift right. *)
val shift_right_logical : nativeint -> int -> nativeint

(** Number of `1`-bits in the binary representation of [x] (OCaml 5.5+). *)
val popcount : nativeint -> int

(** Number of leading `0`-bits in the binary representation of [x] (`size` for `0n`) (OCaml 5.5+). *)
val leading_zeros : nativeint -> int

(** Number of trailing `0`-bits in the binary representation of [x] (`size` for `0n`) (OCaml 5.5+). *)
val trailing_zeros : nativeint -> int

(** Number of leading sign bits in [x] excluding the sign bit itself (OCaml 5.5+). *)
val leading_sign_bits : nativeint -> int

(** Minimal two's-complement bit width (`1 .. size`) needed to represent [x] (OCaml 5.5+). *)
val signed_bitsize : nativeint -> int

(** Minimal unsigned bit width (`0 .. size`) needed to represent [x] (OCaml 5.5+). *)
val unsigned_bitsize : nativeint -> int

(** Widens an OCaml [int] to [nativeint]. *)
val of_int : int -> nativeint

(** Narrows [nativeint] to an OCaml [int]. *)
val to_int : nativeint -> int

(** Converts unsigned [nativeint] to `Some n` when `0 <= x <= Int.max_int`, or `None` otherwise. *)
val unsigned_to_int : nativeint -> int option

(** Sign-extends [int32] to [nativeint]. *)
val of_int32 : int32 -> nativeint

(** Narrows [nativeint] to [int32]. *)
val to_int32 : nativeint -> int32

(** Converts [nativeint] to IEEE-754 [float]. *)
val to_float : nativeint -> float

(** Truncates [float] toward zero into [nativeint]. *)
val of_float : float -> nativeint

(** Formats [nativeint] in signed base 10. *)
val to_string : nativeint -> string

(** Parses a [nativeint] literal, returning [None] on syntax or overflow error. *)
val of_string_opt : string -> nativeint option

(** Parses a [nativeint] literal, raising [Failure] on syntax or overflow error. *)
val of_string : string -> nativeint

(** Equality predicate on [nativeint]. *)
val equal : t -> t -> bool

(** Total signed comparison on [nativeint]. *)
val compare : t -> t -> int

(** Unsigned comparison on [nativeint]. *)
val unsigned_compare : t -> t -> int

(** Minimum of two [nativeint] values. *)
val min : t -> t -> t

(** Maximum of two [nativeint] values. *)
val max : t -> t -> t

(** Seeded 30-bit hash of [nativeint]. *)
val seeded_hash : int -> t -> int

(** Unseeded 30-bit hash of [nativeint]. *)
val hash : t -> int
