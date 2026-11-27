(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalAtomic] — compiler-internal
    sequentially consistent atomic references and OCaml 5.4 interior [Atomic.Loc] field locations. *)

(** Mutable sequentially consistent atomic container holding a value of type ['a]. *)
type 'a t = 'a Atomic.t

(** [make v] allocates a new atomic reference initialized to [v].
    @param v initial value stored in the atomic cell.
    @return freshly allocated atomic reference. *)
val make : 'a -> 'a t

(** [make_contended v] allocates a cache-line-padded atomic reference initialized to [v] to
    prevent false sharing across multicore domains.
    @param v initial value stored in the padded atomic cell.
    @return freshly allocated cache-line-isolated atomic reference. *)
val make_contended : 'a -> 'a t

(** [get r] performs a sequentially consistent load from [r].
    @param r atomic reference to read.
    @return current value stored in [r]. *)
val get : 'a t -> 'a

(** [set r v] performs a sequentially consistent store of [v] into [r] while honoring generational
    GC write barriers.
    @param r atomic reference to mutate.
    @param v new value to store. *)
val set : 'a t -> 'a -> unit

(** [exchange r v] atomically replaces the contents of [r] with [v] and returns the previous value.
    @param r atomic reference to update.
    @param v replacement value.
    @return value stored in [r] immediately prior to the exchange. *)
val exchange : 'a t -> 'a -> 'a

(** [compare_and_set r seen v] atomically compares the current value of [r] with [seen] by
    physical equality; if equal, replaces it with [v] and returns [true], otherwise leaves [r]
    unchanged and returns [false].
    @param r atomic reference to update conditionally.
    @param seen expected physical value.
    @param v desired replacement value.
    @return [true] iff the swap succeeded. *)
val compare_and_set : 'a t -> 'a -> 'a -> bool

(** [fetch_and_add r n] atomically adds [n] to the integer stored in [r] and returns the previous
    integer value.
    @param r integer atomic reference.
    @param n signed increment delta.
    @return value stored in [r] immediately prior to addition. *)
val fetch_and_add : int t -> int -> int

(** [incr r] atomically increments [r] by [1].
    @param r integer atomic reference. *)
val incr : int t -> unit

(** [decr r] atomically decrements [r] by [1].
    @param r integer atomic reference. *)
val decr : int t -> unit

(** OCaml 5.4 interior atomic record-field location operations obtained via [[%atomic.loc r.field]]. *)
module Loc : sig
  (** Interior pointer referencing an [`[@atomic]`] mutable record field of type ['a]. *)
  type 'a t = 'a Atomic.Loc.t

  (** [get loc] performs a sequentially consistent load from interior atomic location [loc].
      @param loc interior atomic record field location.
      @return current value stored at [loc]. *)
  val get : 'a t -> 'a

  (** [set loc v] performs a sequentially consistent store of [v] into [loc] with GC write barriers.
      @param loc interior atomic record field location.
      @param v new value to store. *)
  val set : 'a t -> 'a -> unit

  (** [exchange loc v] atomically replaces the value at [loc] with [v] and returns the previous value.
      @param loc interior atomic record field location.
      @param v replacement value.
      @return value stored at [loc] immediately prior to the exchange. *)
  val exchange : 'a t -> 'a -> 'a

  (** [compare_and_set loc seen v] atomically swaps [v] into [loc] iff its current physical value
      equals [seen].
      @param loc interior atomic record field location.
      @param seen expected physical value.
      @param v desired replacement value.
      @return [true] iff the swap succeeded. *)
  val compare_and_set : 'a t -> 'a -> 'a -> bool

  (** [fetch_and_add loc n] atomically adds [n] to the integer field at [loc] and returns its
      previous value.
      @param loc interior integer atomic field location.
      @param n signed increment delta.
      @return integer stored at [loc] immediately prior to addition. *)
  val fetch_and_add : int t -> int -> int

  (** [incr loc] atomically increments the integer field at [loc] by [1].
      @param loc interior integer atomic field location. *)
  val incr : int t -> unit

  (** [decr loc] atomically decrements the integer field at [loc] by [1].
      @param loc interior integer atomic field location. *)
  val decr : int t -> unit
end
