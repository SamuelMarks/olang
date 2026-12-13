(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Bool] — boolean combinators, total ordering,
    numeric conversions, and hashing. *)

(** Boolean truth-value type alias (`false` or `true`). *)
type t = bool

(** [not b] returns the logical negation of [b].
    @param b boolean input.
    @return `true` when `b = false`, `false` when `b = true`. *)
val not : bool -> bool

(** Short-circuiting logical conjunction (`a && b`). *)
val ( && ) : bool -> bool -> bool

(** Short-circuiting logical disjunction (`a || b`). *)
val ( || ) : bool -> bool -> bool

(** [logand b1 b2] computes the logical conjunction of [b1] and [b2], evaluating both
    arguments eagerly (OCaml 5.5+).
    @param b1 first boolean.
    @param b2 second boolean.
    @return `true` iff both [b1] and [b2] are `true`. *)
val logand : bool -> bool -> bool

(** [logor b1 b2] computes the logical disjunction of [b1] and [b2], evaluating both
    arguments eagerly (OCaml 5.5+).
    @param b1 first boolean.
    @param b2 second boolean.
    @return `true` iff at least one of [b1] or [b2] is `true`. *)
val logor : bool -> bool -> bool

(** [logxor b1 b2] computes the logical exclusive-or of [b1] and [b2] (OCaml 5.5+).
    @param b1 first boolean.
    @param b2 second boolean.
    @return `true` iff [b1] and [b2] differ. *)
val logxor : bool -> bool -> bool

(** [equal b1 b2] returns [true] iff [b1] and [b2] have identical truth values.
    @param b1 first boolean.
    @param b2 second boolean.
    @return equality result. *)
val equal : bool -> bool -> bool

(** [compare b1 b2] orders `false < true`, returning `-1`, `0`, or `1`.
    @param b1 first boolean.
    @param b2 second boolean.
    @return signed comparison result. *)
val compare : bool -> bool -> int

(** [to_int b] returns `0` for `false` and `1` for `true`.
    @param b boolean input.
    @return `0` or `1`. *)
val to_int : bool -> int

(** [to_float b] returns `0.0` for `false` and `1.0` for `true`.
    @param b boolean input.
    @return `0.0` or `1.0`. *)
val to_float : bool -> float

(** [to_string b] returns `"false"` or `"true"`.
    @param b boolean input.
    @return lexical representation. *)
val to_string : bool -> string

(** [seeded_hash seed b] mixes [b] with [seed] into a 30-bit non-negative hash value.
    @param seed integer hash seed.
    @param b boolean value to hash.
    @return non-negative hash integer. *)
val seeded_hash : int -> bool -> int

(** [hash b] computes an unseeded non-negative hash value for [b].
    @param b boolean value to hash.
    @return non-negative hash integer. *)
val hash : bool -> int
