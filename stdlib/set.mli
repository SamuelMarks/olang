(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Set] — persistent
    height-balanced AVL sets parameterized by element ordering. *)

(** Input signature of {!Make}. *)
module type OrderedType = sig
  (** Element type. *)
  type t

  (** Total-order comparator returning negative, zero, or positive [int].
      @param x First element.
      @param y Second element.
      @return Signed ordering integer. *)
  val compare : t -> t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Element type stored in the persistent set. *)
  type elt

  (** Persistent set of {!elt} values. *)
  type t

  (** Empty set containing zero elements. *)
  val empty : t

  (** Tests whether set [s] contains zero elements.
      @param s Source set.
      @return [true] iff [s] is empty. *)
  val is_empty : t -> bool

  (** Tests whether set [s] contains exactly one element (OCaml 5.5+).
      @param s Source set.
      @return [true] iff [cardinal s = 1]. *)
  val is_singleton : t -> bool

  (** Tests whether [x] belongs to [s].
      @param x Candidate element.
      @param s Source set.
      @return [true] iff an [Ord.compare]-equal element is in [s]. *)
  val mem : elt -> t -> bool

  (** Returns a set containing all elements of [s] plus [x].
      @param x Element to insert.
      @param s Base set.
      @return Updated persistent set. *)
  val add : elt -> t -> t

  (** Builds a single-element set containing [x].
      @param x Element value.
      @return Singleton persistent set. *)
  val singleton : elt -> t

  (** Returns a set containing all elements of [s] except [x].
      @param x Element to remove.
      @param s Base set.
      @return Updated persistent set. *)
  val remove : elt -> t -> t

  (** Set union of [s1] and [s2].
      @param s1 First set.
      @param s2 Second set.
      @return Union set. *)
  val union : t -> t -> t

  (** Set intersection of [s1] and [s2].
      @param s1 First set.
      @param s2 Second set.
      @return Intersection set. *)
  val inter : t -> t -> t

  (** Tests whether [s1] and [s2] share zero common elements.
      @param s1 First set.
      @param s2 Second set.
      @return [true] iff [is_empty (inter s1 s2)]. *)
  val disjoint : t -> t -> bool

  (** Set difference [s1 \ s2] (elements in [s1] not present in [s2]).
      @param s1 Minuend set.
      @param s2 Subtrahend set.
      @return Difference set. *)
  val diff : t -> t -> t

  (** Total lexicographic ordering over sets.
      @param s1 First set.
      @param s2 Second set.
      @return Signed ordering integer. *)
  val compare : t -> t -> int

  (** Set equality test ([compare s1 s2 = 0]).
      @param s1 First set.
      @param s2 Second set.
      @return [true] iff [s1] and [s2] contain the same elements. *)
  val equal : t -> t -> bool

  (** Tests whether every element of [s1] is also in [s2].
      @param s1 Candidate subset.
      @param s2 Candidate superset.
      @return [true] iff [s1] is a subset of [s2]. *)
  val subset : t -> t -> bool

  (** Applies [f] to each element of [s] in increasing order.
      @param f Element callback.
      @param s Source set. *)
  val iter : (elt -> unit) -> t -> unit

  (** Applies [f] to every element of [s] in increasing order and collects the results.
      @param f Element transformer.
      @param s Source set.
      @return Mapped persistent set. *)
  val map : (elt -> elt) -> t -> t

  (** Folds [f x acc] across [s] in increasing element order.
      @param f Accumulator step.
      @param s Source set.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (elt -> 'acc -> 'acc) -> t -> 'acc -> 'acc

  (** Tests whether every element of [s] satisfies [f].
      @param f Element predicate.
      @param s Source set.
      @return [true] iff all elements satisfy [f]. *)
  val for_all : (elt -> bool) -> t -> bool

  (** Tests whether at least one element of [s] satisfies [f].
      @param f Element predicate.
      @param s Source set.
      @return [true] iff some element satisfies [f]. *)
  val exists : (elt -> bool) -> t -> bool

  (** Retains all elements of [s] satisfying [f].
      @param f Element predicate.
      @param s Source set.
      @return Filtered persistent set. *)
  val filter : (elt -> bool) -> t -> t

  (** Filters and maps elements of [s] in increasing order.
      @param f Partial element transformer.
      @param s Source set.
      @return Filtered and mapped persistent set. *)
  val filter_map : (elt -> elt option) -> t -> t

  (** Splits [s] into [(s_true, s_false)] according to predicate [f].
      @param f Partitioning predicate.
      @param s Source set.
      @return Pair of sets for true and false elements. *)
  val partition : (elt -> bool) -> t -> t * t

  (** Returns the number of elements in [s].
      @param s Source set.
      @return Element count (>= 0). *)
  val cardinal : t -> int

  (** Returns all elements of [s] in strictly increasing order.
      @param s Source set.
      @return Ordered element list. *)
  val elements : t -> elt list

  (** Returns the smallest element in [s].
      @param s Source set.
      @return Minimum element.
      @raise Not_found if [s] is empty. *)
  val min_elt : t -> elt

  (** Optional counterpart to {!min_elt}.
      @param s Source set.
      @return [Some min] or [None] if empty. *)
  val min_elt_opt : t -> elt option

  (** Returns the largest element in [s].
      @param s Source set.
      @return Maximum element.
      @raise Not_found if [s] is empty. *)
  val max_elt : t -> elt

  (** Optional counterpart to {!max_elt}.
      @param s Source set.
      @return [Some max] or [None] if empty. *)
  val max_elt_opt : t -> elt option

  (** Returns an arbitrary element of [s] (equal to {!min_elt}).
      @param s Source set.
      @return Chosen element.
      @raise Not_found if [s] is empty. *)
  val choose : t -> elt

  (** Optional counterpart to {!choose}.
      @param s Source set.
      @return [Some x] or [None] if empty. *)
  val choose_opt : t -> elt option

  (** Splits [s] around [x] into [(lt_set, mem x s, gt_set)].
      @param x Pivot element.
      @param s Source set.
      @return Triple of elements [< x], membership boolean, and elements [> x]. *)
  val split : elt -> t -> t * bool * t

  (** Returns the element in [s] equal to [x] under [Ord.compare].
      @param x Target element.
      @param s Source set.
      @return Matching element stored in [s].
      @raise Not_found if [x] is absent. *)
  val find : elt -> t -> elt

  (** Optional counterpart to {!find}.
      @param x Target element.
      @param s Source set.
      @return [Some y] if present, or [None]. *)
  val find_opt : elt -> t -> elt option

  (** Finds the smallest element in [s] satisfying monotone predicate [f] in [O(log n)] time.
      @param f Monotone predicate ([x <= y && f x ==> f y]).
      @param s Source set.
      @return Smallest satisfying element.
      @raise Not_found if no element satisfies [f]. *)
  val find_first : (elt -> bool) -> t -> elt

  (** Optional counterpart to {!find_first}.
      @param f Monotone predicate.
      @param s Source set.
      @return Optional smallest satisfying element. *)
  val find_first_opt : (elt -> bool) -> t -> elt option

  (** Finds the largest element in [s] satisfying anti-monotone predicate [f] in [O(log n)] time.
      @param f Anti-monotone predicate ([x <= y && f y ==> f x]).
      @param s Source set.
      @return Largest satisfying element.
      @raise Not_found if no element satisfies [f]. *)
  val find_last : (elt -> bool) -> t -> elt

  (** Optional counterpart to {!find_last}.
      @param f Anti-monotone predicate.
      @param s Source set.
      @return Optional largest satisfying element. *)
  val find_last_opt : (elt -> bool) -> t -> elt option

  (** Builds a set containing all elements of list [l].
      @param l Source element list.
      @return Persistent set. *)
  val of_list : elt list -> t

  (** Alias for {!elements} (OCaml 5.1+).
      @param s Source set.
      @return Ordered element list. *)
  val to_list : t -> elt list

  (** Returns an increasing lazy sequence of elements [>= low] in [s].
      @param low Inclusive lower element bound.
      @param s Source set.
      @return Filtered increasing lazy sequence. *)
  val to_seq_from : elt -> t -> elt Seq.t

  (** Returns a lazy sequence of elements in increasing order.
      @param s Source set.
      @return Increasing lazy sequence. *)
  val to_seq : t -> elt Seq.t

  (** Returns a lazy sequence of elements in decreasing order.
      @param s Source set.
      @return Decreasing lazy sequence. *)
  val to_rev_seq : t -> elt Seq.t

  (** Adds every element of [seq] into [s].
      @param seq Source element sequence.
      @param s Base set.
      @return Updated persistent set. *)
  val add_seq : elt Seq.t -> t -> t

  (** Builds a set from lazy sequence [seq].
      @param seq Source element sequence.
      @return Persistent set. *)
  val of_seq : elt Seq.t -> t
end

(** Functor building a persistent height-balanced AVL set over an ordered element type. *)
module Make (Ord : OrderedType) : S with type elt = Ord.t
