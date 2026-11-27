(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Pqueue] — functorial
    minimum and maximum binary-heap priority queues (OCaml 5.4+) backed by
    {!Dynarray} storage with [O(log n)] insertion/removal and [O(n)] Floyd build. *)

(** Input signature for monomorphic priority queues. *)
module type OrderedType = sig
  (** Priority queue element type. *)
  type t

  (** Total-order comparator returning negative, zero, or positive [int].
      @param x First element.
      @param y Second element.
      @return Signed comparison result. *)
  val compare : t -> t -> int
end

(** Input signature for polymorphic priority queues (OCaml 5.4+). *)
module type OrderedPolyType = sig
  (** Parameterized priority queue element type. *)
  type 'a t

  (** Total-order comparator over equal-parameter elements.
      @param x First element.
      @param y Second element.
      @return Signed comparison result. *)
  val compare : 'a t -> 'a t -> int
end

(** Alias for {!OrderedPolyType} matching polymorphic priority queue input specs. *)
module type PolyType = OrderedPolyType

(** Output signature of {!MakeMin} (monomorphic minimum priority queue). *)
module type Min = sig
  (** Mutable minimum priority queue type. *)
  type t

  (** Element type stored in the priority queue. *)
  type elt

  (** Creates an empty priority queue without allocating a backing array.
      @return Fresh empty priority queue. *)
  val create : unit -> t

  (** Returns the number of elements currently in [q].
      @param q Priority queue.
      @return Element count (>= 0). *)
  val length : t -> int

  (** Tests whether [q] contains zero elements.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  val is_empty : t -> bool

  (** Inserts element [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  val add : t -> elt -> unit

  (** Inserts every element yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Collection passed to [iter_fn]. *)
  val add_iter : t -> ((elt -> unit) -> 'c -> unit) -> 'c -> unit

  (** Returns [Some m] for a minimal element of [q] in [O(1)] time, or [None] if empty.
      @param q Priority queue.
      @return Optional minimal element. *)
  val min_elt : t -> elt option

  (** Returns a minimal element of [q] in [O(1)] time.
      @param q Priority queue.
      @return Minimal element.
      @raise Invalid_argument if [is_empty q]. *)
  val get_min_elt : t -> elt

  (** Removes and returns [Some m] for a minimal element in [O(log n)] time,
      or [None] if [q] is empty.
      @param q Target priority queue.
      @return Optional removed minimal element. *)
  val pop_min : t -> elt option

  (** Removes a minimal element in [O(log n)] time if non-empty; no-op when empty.
      @param q Target priority queue. *)
  val remove_min : t -> unit

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  val clear : t -> unit

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  val copy : t -> t

  (** Builds a priority queue from array [a] in [O(n)] time via Floyd heapification.
      @param a Source array (not mutated).
      @return Fresh priority queue. *)
  val of_array : elt array -> t

  (** Builds a priority queue from list [l] in [O(n)] time via Floyd heapification.
      @param l Source list.
      @return Fresh priority queue. *)
  val of_list : elt list -> t

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  val of_iter : ((elt -> unit) -> 'c -> unit) -> 'c -> t

  (** Applies [f] to all elements in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  val iter_unordered : (elt -> unit) -> t -> unit

  (** Folds [f] over all elements in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  val fold_unordered : ('acc -> elt -> 'acc) -> 'acc -> t -> 'acc
end

(** Output signature of {!MakeMax} (monomorphic maximum priority queue). *)
module type Max = sig
  (** Mutable maximum priority queue type. *)
  type t

  (** Element type stored in the priority queue. *)
  type elt

  (** Creates an empty priority queue without allocating a backing array.
      @return Fresh empty priority queue. *)
  val create : unit -> t

  (** Returns the number of elements currently in [q].
      @param q Priority queue.
      @return Element count (>= 0). *)
  val length : t -> int

  (** Tests whether [q] contains zero elements.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  val is_empty : t -> bool

  (** Inserts element [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  val add : t -> elt -> unit

  (** Inserts every element yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Collection passed to [iter_fn]. *)
  val add_iter : t -> ((elt -> unit) -> 'c -> unit) -> 'c -> unit

  (** Returns [Some m] for a maximal element of [q] in [O(1)] time, or [None] if empty.
      @param q Priority queue.
      @return Optional maximal element. *)
  val max_elt : t -> elt option

  (** Returns a maximal element of [q] in [O(1)] time.
      @param q Priority queue.
      @return Maximal element.
      @raise Invalid_argument if [is_empty q]. *)
  val get_max_elt : t -> elt

  (** Removes and returns [Some m] for a maximal element in [O(log n)] time,
      or [None] if [q] is empty.
      @param q Target priority queue.
      @return Optional removed maximal element. *)
  val pop_max : t -> elt option

  (** Removes a maximal element in [O(log n)] time if non-empty; no-op when empty.
      @param q Target priority queue. *)
  val remove_max : t -> unit

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  val clear : t -> unit

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  val copy : t -> t

  (** Builds a priority queue from array [a] in [O(n)] time via Floyd heapification.
      @param a Source array (not mutated).
      @return Fresh priority queue. *)
  val of_array : elt array -> t

  (** Builds a priority queue from list [l] in [O(n)] time via Floyd heapification.
      @param l Source list.
      @return Fresh priority queue. *)
  val of_list : elt list -> t

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] heapification time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  val of_iter : ((elt -> unit) -> 'c -> unit) -> 'c -> t

  (** Applies [f] to all elements in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  val iter_unordered : (elt -> unit) -> t -> unit

  (** Folds [f] over all elements in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  val fold_unordered : ('acc -> elt -> 'acc) -> 'acc -> t -> 'acc
end

(** Output signature of {!MakeMinPoly} (polymorphic minimum priority queue). *)
module type MinPoly = sig
  (** Parameterized mutable minimum priority queue type. *)
  type 'a t

  (** Parameterized element type stored in the priority queue. *)
  type 'a elt

  (** Creates an empty polymorphic priority queue.
      @return Fresh empty priority queue. *)
  val create : unit -> 'a t

  (** Returns the number of elements currently in [q].
      @param q Priority queue.
      @return Element count (>= 0). *)
  val length : 'a t -> int

  (** Tests whether [q] contains zero elements.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  val is_empty : 'a t -> bool

  (** Inserts element [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  val add : 'a t -> 'a elt -> unit

  (** Inserts every element yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  val add_iter : 'a t -> (('a elt -> unit) -> 'c -> unit) -> 'c -> unit

  (** Returns [Some m] for a minimal element of [q], or [None] if empty.
      @param q Priority queue.
      @return Optional minimal element. *)
  val min_elt : 'a t -> 'a elt option

  (** Returns a minimal element of [q].
      @param q Priority queue.
      @return Minimal element.
      @raise Invalid_argument if [is_empty q]. *)
  val get_min_elt : 'a t -> 'a elt

  (** Removes and returns [Some m] for a minimal element, or [None] if empty.
      @param q Target priority queue.
      @return Optional removed minimal element. *)
  val pop_min : 'a t -> 'a elt option

  (** Removes a minimal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  val remove_min : 'a t -> unit

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  val clear : 'a t -> unit

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  val copy : 'a t -> 'a t

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  val of_array : 'a elt array -> 'a t

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  val of_list : 'a elt list -> 'a t

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  val of_iter : (('a elt -> unit) -> 'c -> unit) -> 'c -> 'a t

  (** Applies [f] to all elements in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  val iter_unordered : ('a elt -> unit) -> 'a t -> unit

  (** Folds [f] over all elements in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  val fold_unordered : ('acc -> 'a elt -> 'acc) -> 'acc -> 'a t -> 'acc
end

(** Output signature of {!MakeMaxPoly} (polymorphic maximum priority queue). *)
module type MaxPoly = sig
  (** Parameterized mutable maximum priority queue type. *)
  type 'a t

  (** Parameterized element type stored in the priority queue. *)
  type 'a elt

  (** Creates an empty polymorphic priority queue.
      @return Fresh empty priority queue. *)
  val create : unit -> 'a t

  (** Returns the number of elements currently in [q].
      @param q Priority queue.
      @return Element count (>= 0). *)
  val length : 'a t -> int

  (** Tests whether [q] contains zero elements.
      @param q Priority queue.
      @return [true] iff [length q = 0]. *)
  val is_empty : 'a t -> bool

  (** Inserts element [x] into [q] in amortized [O(log n)] time.
      @param q Target priority queue.
      @param x Element to insert. *)
  val add : 'a t -> 'a elt -> unit

  (** Inserts every element yielded by [iter_fn] over [c] into [q].
      @param q Target priority queue.
      @param iter_fn Higher-order iterator.
      @param c Source collection. *)
  val add_iter : 'a t -> (('a elt -> unit) -> 'c -> unit) -> 'c -> unit

  (** Returns [Some m] for a maximal element of [q], or [None] if empty.
      @param q Priority queue.
      @return Optional maximal element. *)
  val max_elt : 'a t -> 'a elt option

  (** Returns a maximal element of [q].
      @param q Priority queue.
      @return Maximal element.
      @raise Invalid_argument if [is_empty q]. *)
  val get_max_elt : 'a t -> 'a elt

  (** Removes and returns [Some m] for a maximal element, or [None] if empty.
      @param q Target priority queue.
      @return Optional removed maximal element. *)
  val pop_max : 'a t -> 'a elt option

  (** Removes a maximal element if non-empty; no-op when empty.
      @param q Target priority queue. *)
  val remove_max : 'a t -> unit

  (** Removes all elements from [q].
      @param q Target priority queue. *)
  val clear : 'a t -> unit

  (** Returns an independent shallow copy of [q].
      @param q Source priority queue.
      @return Fresh priority queue copy. *)
  val copy : 'a t -> 'a t

  (** Builds a priority queue from array [a] in [O(n)] time.
      @param a Source array.
      @return Fresh priority queue. *)
  val of_array : 'a elt array -> 'a t

  (** Builds a priority queue from list [l] in [O(n)] time.
      @param l Source list.
      @return Fresh priority queue. *)
  val of_list : 'a elt list -> 'a t

  (** Builds a priority queue from [iter_fn] over [c] in [O(n)] time.
      @param iter_fn Higher-order iterator.
      @param c Source collection.
      @return Fresh priority queue. *)
  val of_iter : (('a elt -> unit) -> 'c -> unit) -> 'c -> 'a t

  (** Applies [f] to all elements in unspecified heap order.
      @param f Element callback.
      @param q Source priority queue. *)
  val iter_unordered : ('a elt -> unit) -> 'a t -> unit

  (** Folds [f] over all elements in unspecified heap order.
      @param f Accumulator step.
      @param acc Initial accumulator.
      @param q Source priority queue.
      @return Final accumulator. *)
  val fold_unordered : ('acc -> 'a elt -> 'acc) -> 'acc -> 'a t -> 'acc
end

(** Functor building a monomorphic minimum priority queue over [E].
    @param E Ordered element specification. *)
module MakeMin (E : OrderedType) : Min with type elt = E.t

(** Functor building a monomorphic maximum priority queue over [E].
    @param E Ordered element specification. *)
module MakeMax (E : OrderedType) : Max with type elt = E.t

(** Functor building a polymorphic minimum priority queue over [E].
    @param E Polymorphic ordered element specification. *)
module MakeMinPoly (E : PolyType) : MinPoly with type 'a elt = 'a E.t

(** Functor building a polymorphic maximum priority queue over [E].
    @param E Polymorphic ordered element specification. *)
module MakeMaxPoly (E : PolyType) : MaxPoly with type 'a elt = 'a E.t
