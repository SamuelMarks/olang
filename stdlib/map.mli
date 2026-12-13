(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Map] — persistent
    height-balanced AVL association trees parameterized by key ordering. *)

(** Input signature of {!Make}. *)
module type OrderedType = sig
  (** Key type. *)
  type t

  (** Total-order comparator returning negative, zero, or positive [int].
      @param k1 First key.
      @param k2 Second key.
      @return Signed ordering integer. *)
  val compare : t -> t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Key type of the persistent map. *)
  type key

  (** Covariant persistent association map mapping {!key} to values of type ['a]. *)
  type +'a t = [ `Map_t of 'a option ]

  (** Empty map containing zero bindings. *)
  val empty : 'a t

  (** Tests whether map [m] contains zero bindings.
      @param m Source map.
      @return [true] iff [m] is empty. *)
  val is_empty : 'a t -> bool

  (** Tests whether map [m] contains exactly one binding (OCaml 5.5+).
      @param m Source map.
      @return [true] iff [cardinal m = 1]. *)
  val is_singleton : 'a t -> bool

  (** Tests whether [k] is bound in [m].
      @param k Lookup key.
      @param m Source map.
      @return [true] iff [k] has a binding in [m]. *)
  val mem : key -> 'a t -> bool

  (** Returns a map binding [k] to [v] and retaining all other bindings of [m]
      (replacing any previous binding of an [Ord.compare]-equal key).
      @param k Key to bind.
      @param v Associated value.
      @param m Base map.
      @return Updated persistent map. *)
  val add : key -> 'a -> 'a t -> 'a t

  (** Updates or removes the binding of [k] in [m] according to [f (find_opt k m)].
      @param k Target key.
      @param f Optional-value transformer.
      @param m Base map.
      @return Updated persistent map. *)
  val update : key -> ('a option -> 'a option) -> 'a t -> 'a t

  (** Builds a single-element map binding [k] to [v].
      @param k Key to bind.
      @param v Associated value.
      @return Singleton persistent map. *)
  val singleton : key -> 'a -> 'a t

  (** Returns a map containing all bindings of [m] except any binding for [k].
      @param k Key to remove.
      @param m Base map.
      @return Updated persistent map. *)
  val remove : key -> 'a t -> 'a t

  (** Merges maps [m1] and [m2] by applying [f k opt1 opt2] at every key present in either map.
      @param f Per-key merge function.
      @param m1 First map.
      @param m2 Second map.
      @return Merged persistent map. *)
  val merge : (key -> 'a option -> 'b option -> 'c option) -> 'a t -> 'b t -> 'c t

  (** Computes the union of [m1] and [m2], resolving key collisions via [f k v1 v2].
      @param f Collision resolver returning [Some v] to keep or [None] to drop.
      @param m1 First map.
      @param m2 Second map.
      @return Combined persistent map. *)
  val union : (key -> 'a -> 'a -> 'a option) -> 'a t -> 'a t -> 'a t

  (** Returns the total number of bindings in [m].
      @param m Source map.
      @return Binding count (>= 0). *)
  val cardinal : 'a t -> int

  (** Returns all [(key, value)] bindings of [m] in strictly increasing key order.
      @param m Source map.
      @return Ordered association list. *)
  val bindings : 'a t -> (key * 'a) list

  (** Returns the smallest-key binding in [m].
      @param m Source map.
      @return Minimum [(key, value)] pair.
      @raise Not_found if [m] is empty. *)
  val min_binding : 'a t -> key * 'a

  (** Optional counterpart to {!min_binding}.
      @param m Source map.
      @return [Some (k, v)] for minimum key, or [None] if empty. *)
  val min_binding_opt : 'a t -> (key * 'a) option

  (** Returns the largest-key binding in [m].
      @param m Source map.
      @return Maximum [(key, value)] pair.
      @raise Not_found if [m] is empty. *)
  val max_binding : 'a t -> key * 'a

  (** Optional counterpart to {!max_binding}.
      @param m Source map.
      @return [Some (k, v)] for maximum key, or [None] if empty. *)
  val max_binding_opt : 'a t -> (key * 'a) option

  (** Returns an arbitrary binding of [m] (equal to {!min_binding}).
      @param m Source map.
      @return Chosen [(key, value)] pair.
      @raise Not_found if [m] is empty. *)
  val choose : 'a t -> key * 'a

  (** Optional counterpart to {!choose}.
      @param m Source map.
      @return [Some (k, v)] or [None] if empty. *)
  val choose_opt : 'a t -> (key * 'a) option

  (** Looks up the value bound to [k] in [m].
      @param k Lookup key.
      @param m Source map.
      @return Bound value.
      @raise Not_found if [k] is unbound. *)
  val find : key -> 'a t -> 'a

  (** Optional counterpart to {!find}.
      @param k Lookup key.
      @param m Source map.
      @return [Some v] if bound, or [None]. *)
  val find_opt : key -> 'a t -> 'a option

  (** Finds the smallest-key binding satisfying monotone predicate [f] in [O(log n)] time.
      @param f Monotone key predicate ([k1 <= k2 && f k1 ==> f k2]).
      @param m Source map.
      @return First satisfying [(key, value)] pair.
      @raise Not_found if no key satisfies [f]. *)
  val find_first : (key -> bool) -> 'a t -> key * 'a

  (** Optional counterpart to {!find_first}.
      @param f Monotone key predicate.
      @param m Source map.
      @return Optional first satisfying [(key, value)] pair. *)
  val find_first_opt : (key -> bool) -> 'a t -> (key * 'a) option

  (** Finds the largest-key binding satisfying anti-monotone predicate [f] in [O(log n)] time.
      @param f Anti-monotone key predicate ([k1 <= k2 && f k2 ==> f k1]).
      @param m Source map.
      @return Last satisfying [(key, value)] pair.
      @raise Not_found if no key satisfies [f]. *)
  val find_last : (key -> bool) -> 'a t -> key * 'a

  (** Optional counterpart to {!find_last}.
      @param f Anti-monotone key predicate.
      @param m Source map.
      @return Optional last satisfying [(key, value)] pair. *)
  val find_last_opt : (key -> bool) -> 'a t -> (key * 'a) option

  (** Applies [f k v] to every binding of [m] in increasing key order.
      @param f Binding callback.
      @param m Source map. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** Folds [f k v acc] over [m] in increasing key order.
      @param f Accumulator step.
      @param m Source map.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** Builds an isomorphic map replacing each value [v] with [f v] in increasing key order.
      @param f Value mapper.
      @param m Source map.
      @return Mapped persistent map. *)
  val map : ('a -> 'b) -> 'a t -> 'b t

  (** Builds an isomorphic map replacing each binding [(k, v)] with [f k v] in increasing key order.
      @param f Key-indexed value mapper.
      @param m Source map.
      @return Mapped persistent map. *)
  val mapi : (key -> 'a -> 'b) -> 'a t -> 'b t

  (** Retains all bindings [(k, v)] of [m] satisfying [f k v].
      @param f Binding predicate.
      @param m Source map.
      @return Filtered persistent map. *)
  val filter : (key -> 'a -> bool) -> 'a t -> 'a t

  (** Filters and maps bindings of [m] in increasing key order.
      @param f Partial binding mapper.
      @param m Source map.
      @return Filtered and mapped persistent map. *)
  val filter_map : (key -> 'a -> 'b option) -> 'a t -> 'b t

  (** Splits [m] into [(m_true, m_false)] according to [f k v].
      @param f Partitioning predicate.
      @param m Source map.
      @return Pair of maps for true and false bindings. *)
  val partition : (key -> 'a -> bool) -> 'a t -> 'a t * 'a t

  (** Splits [m] around [k] into [(lt_map, find_opt k m, gt_map)].
      @param k Pivot key.
      @param m Source map.
      @return Triple of keys [< k], optional value at [k], and keys [> k]. *)
  val split : key -> 'a t -> 'a t * 'a option * 'a t

  (** Tests whether every binding of [m] satisfies [f k v].
      @param f Binding predicate.
      @param m Source map.
      @return [true] iff all bindings satisfy [f]. *)
  val for_all : (key -> 'a -> bool) -> 'a t -> bool

  (** Tests whether at least one binding of [m] satisfies [f k v].
      @param f Binding predicate.
      @param m Source map.
      @return [true] iff some binding satisfies [f]. *)
  val exists : (key -> 'a -> bool) -> 'a t -> bool

  (** Total lexicographic ordering over maps parameterized by value comparator [cmp].
      @param cmp Value comparator.
      @param m1 First map.
      @param m2 Second map.
      @return Signed ordering integer. *)
  val compare : ('a -> 'a -> int) -> 'a t -> 'a t -> int

  (** Structural equality over maps parameterized by value equality [eq].
      @param eq Value equality predicate.
      @param m1 First map.
      @param m2 Second map.
      @return [true] iff both maps bind equal keys to [eq]-equal values. *)
  val equal : ('a -> 'a -> bool) -> 'a t -> 'a t -> bool

  (** Prepends [v] onto the list bound to [k] in [m] (or binds [k] to [[v]] if absent) (OCaml 5.1+).
      @param k Target key.
      @param v Element to prepend.
      @param m Multi-value list map.
      @return Updated multi-value map. *)
  val add_to_list : key -> 'a -> 'a list t -> 'a list t

  (** Alias for {!bindings} (OCaml 5.1+).
      @param m Source map.
      @return Ordered association list. *)
  val to_list : 'a t -> (key * 'a) list

  (** Builds a map from association list [bs] (later bindings override earlier ones) (OCaml 5.1+).
      @param bs Association list.
      @return Persistent map. *)
  val of_list : (key * 'a) list -> 'a t

  (** Returns a lazy sequence of bindings in increasing key order.
      @param m Source map.
      @return Increasing lazy binding sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t

  (** Returns a lazy sequence of bindings in decreasing key order.
      @param m Source map.
      @return Decreasing lazy binding sequence. *)
  val to_rev_seq : 'a t -> (key * 'a) Seq.t

  (** Returns a lazy sequence of bindings with keys [>= low] in increasing key order.
      @param low Inclusive lower key bound.
      @param m Source map.
      @return Filtered increasing lazy binding sequence. *)
  val to_seq_from : key -> 'a t -> (key * 'a) Seq.t

  (** Adds every [(k, v)] yielded by [s] into [m].
      @param s Source binding sequence.
      @param m Initial map.
      @return Updated persistent map. *)
  val add_seq : (key * 'a) Seq.t -> 'a t -> 'a t

  (** Builds a map from lazy binding sequence [s].
      @param s Source binding sequence.
      @return Persistent map. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a persistent height-balanced AVL map over ordered keys. *)
module Make (Ord : OrderedType) : S with type key = Ord.t
