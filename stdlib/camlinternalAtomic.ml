(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalAtomic] — compiler-internal
    implementation of sequentially consistent ['a Atomic.t] cells and OCaml 5.4 [Atomic.Loc]
    interior atomic record field primitives. *)

(** Mutable sequentially consistent atomic container holding a value of type ['a]. *)
type 'a t = 'a Atomic.t

(** Runtime C primitive allocating a cache-line-padded atomic cell to avoid false sharing. *)
external caml_atomic_make_contended : 'a -> 'a t = "caml_atomic_make_contended"

(** [make v] allocates a new atomic reference initialized to [v].
    @param v initial value stored in the atomic cell.
    @return freshly allocated atomic reference. *)
let make (v : 'a) : 'a t = Atomic.make v

(** [make_contended v] allocates a cache-line-padded atomic reference initialized to [v].
    @param v initial value stored in the padded atomic cell.
    @return cache-line-isolated atomic reference. *)
let make_contended (v : 'a) : 'a t = caml_atomic_make_contended v

(** [get r] performs a sequentially consistent load from [r].
    @param r atomic reference to read.
    @return current value stored in [r]. *)
let get (r : 'a t) : 'a = Atomic.get r

(** [set r v] performs a sequentially consistent store of [v] into [r].
    @param r atomic reference to mutate.
    @param v new value to store. *)
let set (r : 'a t) (v : 'a) : unit = Atomic.set r v

(** [exchange r v] atomically replaces [r]'s contents with [v] and returns the old value.
    @param r atomic reference to update.
    @param v replacement value.
    @return previous value of [r]. *)
let exchange (r : 'a t) (v : 'a) : 'a = Atomic.exchange r v

(** [compare_and_set r seen v] atomically swaps [v] into [r] iff [r] physically equals [seen].
    @param r atomic reference to update conditionally.
    @param seen expected physical value.
    @param v desired replacement value.
    @return [true] iff the swap succeeded. *)
let compare_and_set (r : 'a t) (seen : 'a) (v : 'a) : bool = Atomic.compare_and_set r seen v

(** [fetch_and_add r n] atomically adds [n] to [r] and returns its previous integer value.
    @param r integer atomic reference.
    @param n signed delta.
    @return previous integer stored in [r]. *)
let fetch_and_add (r : int t) (n : int) : int = Atomic.fetch_and_add r n

(** [incr r] atomically increments [r] by [1].
    @param r integer atomic reference. *)
let incr (r : int t) : unit = ignore (Atomic.fetch_and_add r 1)

(** [decr r] atomically decrements [r] by [1].
    @param r integer atomic reference. *)
let decr (r : int t) : unit = ignore (Atomic.fetch_and_add r (-1))

(** OCaml 5.4 interior atomic record-field location operations obtained via [[%atomic.loc r.field]]. *)
module Loc = struct
  (** Interior pointer referencing an [`[@atomic]`] mutable record field of type ['a]. *)
  type 'a t = 'a Atomic.Loc.t

  (** [get loc] performs a sequentially consistent load from [loc].
      @param loc interior atomic field location.
      @return current value stored at [loc]. *)
  let get (loc : 'a t) : 'a = Atomic.Loc.get loc

  (** [set loc v] performs a sequentially consistent store of [v] into [loc].
      @param loc interior atomic field location.
      @param v new value to store. *)
  let set (loc : 'a t) (v : 'a) : unit = Atomic.Loc.set loc v

  (** [exchange loc v] atomically replaces the value at [loc] with [v].
      @param loc interior atomic field location.
      @param v replacement value.
      @return previous value stored at [loc]. *)
  let exchange (loc : 'a t) (v : 'a) : 'a = Atomic.Loc.exchange loc v

  (** [compare_and_set loc seen v] atomically swaps [v] into [loc] iff [loc] physically equals [seen].
      @param loc interior atomic field location.
      @param seen expected physical value.
      @param v desired replacement value.
      @return [true] iff the swap succeeded. *)
  let compare_and_set (loc : 'a t) (seen : 'a) (v : 'a) : bool =
    Atomic.Loc.compare_and_set loc seen v

  (** [fetch_and_add loc n] atomically adds [n] to [loc] and returns its previous integer value.
      @param loc interior integer atomic field location.
      @param n signed delta.
      @return previous integer stored at [loc]. *)
  let fetch_and_add (loc : int t) (n : int) : int = Atomic.Loc.fetch_and_add loc n

  (** [incr loc] atomically increments [loc] by [1].
      @param loc interior integer atomic field location. *)
  let incr (loc : int t) : unit = ignore (Atomic.Loc.fetch_and_add loc 1)

  (** [decr loc] atomically decrements [loc] by [1].
      @param loc interior integer atomic field location. *)
  let decr (loc : int t) : unit = ignore (Atomic.Loc.fetch_and_add loc (-1))
end
