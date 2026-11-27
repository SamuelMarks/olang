(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Repr] — explicit physical
    and structural value representation helpers (OCaml 5.4+). *)

(** Total structural comparison runtime primitive ([nan]-reflexive). *)
external caml_compare : 'a -> 'a -> int = "caml_compare" [@@noalloc]

(** Seeded representation hash runtime primitive ([meaningful, total, seed, x]). *)
external caml_hash : int -> int -> int -> 'a -> int = "caml_hash" [@@noalloc]

(** Tests physical representation identity of [x] and [y].
    @param x First value.
    @param y Second value.
    @return [true] iff [x == y]. *)
let phys_equal (x : 'a) (y : 'a) : bool =
  x == y

(** Logical negation of {!phys_equal}.
    @param x First value.
    @param y Second value.
    @return [true] iff [x != y]. *)
let phys_not_equal (x : 'a) (y : 'a) : bool =
  x != y

(** Total structural representation ordering.
    @param x First value.
    @param y Second value.
    @return Negative, zero, or positive ordering result. *)
let compare (x : 'a) (y : 'a) : int =
  if x == y then 0 else caml_compare x y

(** Structural representation equality consistent with {!compare} (reflexive on
    [nan] and completely independent of [Random.State]).
    @param x First value.
    @param y Second value.
    @return [true] iff [compare x y = 0]. *)
let equal (x : 'a) (y : 'a) : bool =
  x == y || caml_compare x y = 0

(** Logical negation of {!equal}.
    @param x First value.
    @param y Second value.
    @return [true] iff [compare x y <> 0]. *)
let not_equal (x : 'a) (y : 'a) : bool =
  not (equal x y)

(** Returns the smaller of [x] and [y] under {!compare}.
    @param x First value.
    @param y Second value.
    @return Minimum value. *)
let min (x : 'a) (y : 'a) : 'a =
  if compare x y <= 0 then x else y

(** Returns the larger of [x] and [y] under {!compare}.
    @param x First value.
    @param y Second value.
    @return Maximum value. *)
let max (x : 'a) (y : 'a) : 'a =
  if compare x y >= 0 then x else y

(** Deterministic representation hash seeded explicitly with [seed].
    @param seed Explicit integer hash seed.
    @param x Value to hash.
    @return Non-negative representation hash. *)
let seeded_hash (seed : int) (x : 'a) : int =
  caml_hash 10 100 seed x

(** Deterministic [Random.State]-free representation hash with seed [0].
    @param x Value to hash.
    @return Deterministic representation hash. *)
let hash (x : 'a) : int =
  caml_hash 10 100 0 x
