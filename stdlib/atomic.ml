(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Atomic] — re-exporting [CamlinternalAtomic]
    heap cells, contended cache-line cells, and OCaml 5.4 [Atomic.Loc] interior locations. *)

(** Mutable atomic heap cell holding a value of type ['a]. *)
type !'a t = 'a CamlinternalAtomic.t

(** Allocates a cache-line padded atomic cell in [olang-rt] to avoid false sharing.
    @param v Initial value stored in the cell.
    @return Newly allocated cache-line aligned atomic cell. *)
external make_contended : 'a -> 'a t = "caml_atomic_make_contended"

(** [make v] allocates a new atomic cell initialized to [v].
    @param v Initial value.
    @return Newly allocated atomic cell. *)
let make (v : 'a) : 'a t = CamlinternalAtomic.make v

(** [get r] atomically loads the value stored in [r].
    @param r Atomic cell to read.
    @return Current value of [r]. *)
let get (r : 'a t) : 'a = CamlinternalAtomic.get r

(** [set r v] atomically stores [v] into [r].
    @param r Atomic cell to write.
    @param v New value. *)
let set (r : 'a t) (v : 'a) : unit = CamlinternalAtomic.set r v

(** [exchange r v] atomically swaps [v] into [r] and returns its previous value.
    @param r Atomic cell to update.
    @param v Replacement value.
    @return Previous value of [r]. *)
let exchange (r : 'a t) (v : 'a) : 'a = CamlinternalAtomic.exchange r v

(** [compare_and_set r seen v] atomically updates [r] to [v] iff [r] physically contains [seen].
    @param r Atomic cell to update conditionally.
    @param seen Expected physical value.
    @param v Replacement value.
    @return [true] on success, [false] otherwise. *)
let compare_and_set (r : 'a t) (seen : 'a) (v : 'a) : bool =
  CamlinternalAtomic.compare_and_set r seen v

(** [fetch_and_add r n] atomically adds [n] to [r] and returns the previous integer.
    @param r Integer atomic cell.
    @param n Signed delta.
    @return Previous integer value. *)
let fetch_and_add (r : int t) (n : int) : int = CamlinternalAtomic.fetch_and_add r n

(** [incr r] atomically increments [r] by [1].
    @param r Integer atomic cell. *)
let incr (r : int t) : unit = CamlinternalAtomic.incr r

(** [decr r] atomically decrements [r] by [1].
    @param r Integer atomic cell. *)
let decr (r : int t) : unit = CamlinternalAtomic.decr r

(** OCaml 5.4+ interior atomic field operations delegating to [CamlinternalAtomic.Loc]. *)
module Loc = struct
  (** Interior pointer to an [[@atomic]] mutable record field of type ['a]. *)
  type !'a t = 'a CamlinternalAtomic.Loc.t

  (** [get loc] atomically reads interior field [loc].
      @param loc Interior atomic field location.
      @return Current field value. *)
  let get (loc : 'a t) : 'a = CamlinternalAtomic.Loc.get loc

  (** [set loc v] atomically stores [v] into interior field [loc].
      @param loc Interior atomic field location.
      @param v New field value. *)
  let set (loc : 'a t) (v : 'a) : unit = CamlinternalAtomic.Loc.set loc v

  (** [exchange loc v] atomically replaces [loc] with [v] and returns the old value.
      @param loc Interior atomic field location.
      @param v Replacement value.
      @return Previous value stored at [loc]. *)
  let exchange (loc : 'a t) (v : 'a) : 'a = CamlinternalAtomic.Loc.exchange loc v

  (** [compare_and_set loc seen v] atomically stores [v] into [loc] iff [loc] equals [seen].
      @param loc Interior atomic field location.
      @param seen Expected physical value.
      @param v Replacement value.
      @return [true] if updated, [false] otherwise. *)
  let compare_and_set (loc : 'a t) (seen : 'a) (v : 'a) : bool =
    CamlinternalAtomic.Loc.compare_and_set loc seen v

  (** [fetch_and_add loc n] atomically adds [n] to [loc] and returns its previous integer.
      @param loc Integer interior atomic field location.
      @param n Signed increment delta.
      @return Previous value at [loc]. *)
  let fetch_and_add (loc : int t) (n : int) : int =
    CamlinternalAtomic.Loc.fetch_and_add loc n

  (** [incr loc] atomically adds [1] to [loc].
      @param loc Integer interior atomic field location. *)
  let incr (loc : int t) : unit = CamlinternalAtomic.Loc.incr loc

  (** [decr loc] atomically subtracts [1] from [loc].
      @param loc Integer interior atomic field location. *)
  let decr (loc : int t) : unit = CamlinternalAtomic.Loc.decr loc
end
