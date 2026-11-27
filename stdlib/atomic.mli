(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Atomic] — sequentially consistent atomic
    heap locations and OCaml 5.4 interior [Atomic.Loc] record-field references. *)

(** Mutable atomic heap cell holding a value of type ['a] with sequential consistency. *)
type !'a t = 'a CamlinternalAtomic.t

(** [make v] allocates a new atomic cell initialized to [v].
    @param v Initial value stored in the atomic cell.
    @return Newly allocated atomic cell. *)
val make : 'a -> 'a t

(** [make_contended v] allocates a cache-line padded atomic cell initialized to [v] to prevent
    false sharing across hardware cores.
    @param v Initial value stored in the padded atomic cell.
    @return Cache-line isolated atomic cell. *)
val make_contended : 'a -> 'a t

(** [get r] performs a sequentially consistent load from atomic cell [r].
    @param r Atomic cell to read.
    @return Current value stored in [r]. *)
val get : 'a t -> 'a

(** [set r v] performs a sequentially consistent store of [v] into atomic cell [r], executing
    generational GC write-barrier bookkeeping if needed.
    @param r Atomic cell to update.
    @param v New value to store. *)
val set : 'a t -> 'a -> unit

(** [exchange r v] atomically replaces the contents of [r] with [v] and returns the prior value.
    @param r Atomic cell to update.
    @param v Replacement value.
    @return Previous value held in [r]. *)
val exchange : 'a t -> 'a -> 'a

(** [compare_and_set r seen v] atomically compares the current physical value of [r] with [seen]
    and updates [r] to [v] iff [get r == seen].
    @param r Atomic cell to update conditionally.
    @param seen Expected physical value.
    @param v Replacement value stored on match.
    @return [true] if the swap succeeded, or [false] if [r] differed from [seen]. *)
val compare_and_set : 'a t -> 'a -> 'a -> bool

(** [fetch_and_add r n] atomically adds [n] to integer atomic cell [r] and returns its old value.
    @param r Integer atomic cell to modify.
    @param n Signed delta added to [r].
    @return Value stored in [r] immediately prior to addition. *)
val fetch_and_add : int t -> int -> int

(** [incr r] atomically increments integer atomic cell [r] by [1].
    @param r Integer atomic cell to increment. *)
val incr : int t -> unit

(** [decr r] atomically decrements integer atomic cell [r] by [1].
    @param r Integer atomic cell to decrement. *)
val decr : int t -> unit

(** OCaml 5.4+ interior atomic field locations obtained via [[%atomic.loc r.field]] on
    [[@atomic]] record fields without separate heap-block indirection. *)
module Loc : sig
  (** Interior pointer to an [[@atomic]] mutable record field of type ['a]. *)
  type !'a t = 'a CamlinternalAtomic.Loc.t

  (** [get loc] performs a sequentially consistent load from interior atomic field [loc].
      @param loc Interior atomic field location.
      @return Current field value. *)
  val get : 'a t -> 'a

  (** [set loc v] performs a sequentially consistent store of [v] into interior field [loc].
      @param loc Interior atomic field location.
      @param v New value to store. *)
  val set : 'a t -> 'a -> unit

  (** [exchange loc v] atomically replaces the value at [loc] with [v] and returns the old value.
      @param loc Interior atomic field location.
      @param v Replacement value.
      @return Previous value stored at [loc]. *)
  val exchange : 'a t -> 'a -> 'a

  (** [compare_and_set loc seen v] atomically stores [v] into [loc] iff its physical value is [seen].
      @param loc Interior atomic field location.
      @param seen Expected physical value.
      @param v Replacement value.
      @return [true] if the update occurred, or [false] otherwise. *)
  val compare_and_set : 'a t -> 'a -> 'a -> bool

  (** [fetch_and_add loc n] atomically adds [n] to integer interior field [loc] and returns the prior value.
      @param loc Integer interior atomic field location.
      @param n Signed increment delta.
      @return Previous integer value at [loc]. *)
  val fetch_and_add : int t -> int -> int

  (** [incr loc] atomically adds [1] to integer interior field [loc].
      @param loc Integer interior atomic field location. *)
  val incr : int t -> unit

  (** [decr loc] atomically subtracts [1] from integer interior field [loc].
      @param loc Integer interior atomic field location. *)
  val decr : int t -> unit
end
