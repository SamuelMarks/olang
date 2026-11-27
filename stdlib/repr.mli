(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Repr] — explicit physical
    and structural value representation comparisons (OCaml 5.4+), guaranteed
    stateless and independent of [Random.State]. *)

(** Tests physical representation identity of [x] and [y]: returns [true] iff
    both immediates have identical bit patterns or both heap pointers denote
    the exact same allocated block (reflexive even on [nan] bit-identical blocks).
    @param x First value.
    @param y Second value.
    @return [true] iff [x] and [y] share physical representation identity. *)
val phys_equal : 'a -> 'a -> bool

(** Logical negation of {!phys_equal}.
    @param x First value.
    @param y Second value.
    @return [true] iff [x] and [y] are physically distinct. *)
val phys_not_equal : 'a -> 'a -> bool

(** Structural representation equality consistent with {!compare} (reflexive on
    [nan], unlike IEEE floating-point [=], and independent of [Random.State]).
    @param x First value.
    @param y Second value.
    @return [true] iff [compare x y = 0].
    @raise Invalid_argument on functional/closure values. *)
val equal : 'a -> 'a -> bool

(** Logical negation of {!equal}.
    @param x First value.
    @param y Second value.
    @return [true] iff [compare x y <> 0].
    @raise Invalid_argument on functional/closure values. *)
val not_equal : 'a -> 'a -> bool

(** Total structural representation ordering: returns a negative integer when
    [x] precedes [y], [0] when structurally equivalent ([compare nan nan = 0]),
    and a positive integer when [x] follows [y].
    @param x First value.
    @param y Second value.
    @return Signed ordering integer.
    @raise Invalid_argument on functional/closure values. *)
val compare : 'a -> 'a -> int

(** Returns the smaller of [x] and [y] according to {!compare}.
    @param x First value.
    @param y Second value.
    @return [x] if [compare x y <= 0], otherwise [y]. *)
val min : 'a -> 'a -> 'a

(** Returns the larger of [x] and [y] according to {!compare}.
    @param x First value.
    @param y Second value.
    @return [x] if [compare x y >= 0], otherwise [y]. *)
val max : 'a -> 'a -> 'a

(** Deterministic representation hash seeded explicitly with [seed] (never reads
    any implicit PRNG state).
    @param seed Explicit integer hash seed.
    @param x Value to hash (traversing up to 10 meaningful nodes / 100 nodes total).
    @return Non-negative 30-bit/62-bit hash integer. *)
val seeded_hash : int -> 'a -> int

(** Deterministic representation hash using fixed seed [0] (completely free of
    [Random.State]).
    @param x Value to hash.
    @return Deterministic hash integer. *)
val hash : 'a -> int
