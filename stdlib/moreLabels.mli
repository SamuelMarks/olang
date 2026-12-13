(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [MoreLabels] — labeled-argument
    counterparts to {!Hashtbl}, {!Map}, and {!Set}. *)

(** Labeled mutable hash tables and [Make] / [MakeSeeded] functors. *)
module Hashtbl : sig
  (** Polymorphic mutable hash table alias compatible with {!Hashtbl.t}. *)
  type ('a, 'b) t = [ `Hashtbl_t of ('a * 'b) option ]

  (** Bucket distribution diagnostics record alias compatible with {!Hashtbl.statistics}. *)
  type statistics = [ `Hashtbl_statistics of int ] = {
    num_bindings : int;
    num_buckets : int;
    max_bucket_length : int;
    bucket_histogram : int array;
  }

  (** Allocates an empty hash table sized for [n] bindings. *)
  val create : ?random:bool -> int -> ('a, 'b) t

  (** Clears all bindings while keeping current bucket capacity. *)
  val clear : ('a, 'b) t -> unit

  (** Clears all bindings and shrinks to initial capacity. *)
  val reset : ('a, 'b) t -> unit

  (** Clones [tbl] preserving shadow chains. *)
  val copy : ('a, 'b) t -> ('a, 'b) t

  (** Binds [key] to [data] in [tbl], shadowing prior bindings of [key]. *)
  val add : ('a, 'b) t -> key:'a -> data:'b -> unit

  (** Removes the newest binding of [key] in [tbl]. *)
  val remove : ('a, 'b) t -> 'a -> unit

  (** Removes the newest binding of [key] and returns [Some old_data], or [None] if unbound (OCaml 5.5+). *)
  val find_and_remove : ('a, 'b) t -> 'a -> 'b option

  (** Looks up the newest binding of [key] or raises [Not_found]. *)
  val find : ('a, 'b) t -> 'a -> 'b

  (** Optional counterpart to {!find}. *)
  val find_opt : ('a, 'b) t -> 'a -> 'b option

  (** Lists all values bound to [key] ordered newest-to-oldest. *)
  val find_all : ('a, 'b) t -> 'a -> 'b list

  (** Replaces the newest binding of [key] with [data], or inserts [(key, data)] if unbound. *)
  val replace : ('a, 'b) t -> key:'a -> data:'b -> unit

  (** Replaces the newest binding of [key] with [data] and returns [Some old_data], or inserts and returns [None] (OCaml 5.5+). *)
  val find_and_replace : ('a, 'b) t -> key:'a -> data:'b -> 'b option

  (** Tests whether [key] has at least one binding in [tbl]. *)
  val mem : ('a, 'b) t -> 'a -> bool

  (** Applies [f ~key ~data] across all bindings in [tbl]. *)
  val iter : f:(key:'a -> data:'b -> unit) -> ('a, 'b) t -> unit

  (** Filters and updates bindings of [tbl] in place via [f ~key ~data]. *)
  val filter_map_inplace : f:(key:'a -> data:'b -> 'b option) -> ('a, 'b) t -> unit

  (** Folds [f ~key ~data acc] across all bindings in [tbl] starting from [init]. *)
  val fold : f:(key:'a -> data:'b -> 'acc -> 'acc) -> ('a, 'b) t -> init:'acc -> 'acc

  (** Returns total binding count in [tbl]. *)
  val length : ('a, 'b) t -> int

  (** Enables randomized hash seeds by default. *)
  val randomize : unit -> unit

  (** Reports whether default randomization is active. *)
  val is_randomized : unit -> bool

  (** Rebuilds a copy of [tbl], optionally overriding seed randomization. *)
  val rebuild : ?random:bool -> ('a, 'b) t -> ('a, 'b) t

  (** Computes bucket distribution statistics for [tbl]. *)
  val stats : ('a, 'b) t -> statistics

  (** Lazy sequence of [(key, data)] bindings. *)
  val to_seq : ('a, 'b) t -> ('a * 'b) Seq.t

  (** Lazy sequence of keys. *)
  val to_seq_keys : ('a, 'b) t -> 'a Seq.t

  (** Lazy sequence of values. *)
  val to_seq_values : ('a, 'b) t -> 'b Seq.t

  (** Adds bindings from lazy sequence [s]. *)
  val add_seq : ('a, 'b) t -> ('a * 'b) Seq.t -> unit

  (** Replaces bindings from lazy sequence [s]. *)
  val replace_seq : ('a, 'b) t -> ('a * 'b) Seq.t -> unit

  (** Creates a fresh table populated from [s]. *)
  val of_seq : ('a * 'b) Seq.t -> ('a, 'b) t

  (** Input signature for {!Make}. *)
  module type HashedType = sig
    type t
    val equal : t -> t -> bool
    val hash : t -> int
  end

  (** Labeled output signature of {!Make}. *)
  module type S = sig
    (** Key type. *)
    type key

    (** Mutable monomorphic-key hash table. *)
    type 'a t = [ `Hashtbl_mono_t of 'a option ]

    (** Creates an empty table sized for [n] bindings. *)
    val create : int -> 'a t

    (** Clears all bindings while keeping capacity. *)
    val clear : 'a t -> unit

    (** Clears all bindings and resets bucket capacity. *)
    val reset : 'a t -> unit

    (** Clones a table. *)
    val copy : 'a t -> 'a t

    (** Binds [key] to [data], shadowing prior bindings. *)
    val add : 'a t -> key:key -> data:'a -> unit

    (** Removes newest binding for [key]. *)
    val remove : 'a t -> key -> unit

    (** Removes newest binding for [key] and returns [Some old_data], or [None]. *)
    val find_and_remove : 'a t -> key -> 'a option

    (** Finds newest binding or raises [Not_found]. *)
    val find : 'a t -> key -> 'a

    (** Optional lookup. *)
    val find_opt : 'a t -> key -> 'a option

    (** Lists all values bound to [key]. *)
    val find_all : 'a t -> key -> 'a list

    (** Replaces newest binding of [key] with [data], or inserts. *)
    val replace : 'a t -> key:key -> data:'a -> unit

    (** Replaces newest binding of [key] with [data] and returns any previous value. *)
    val find_and_replace : 'a t -> key:key -> data:'a -> 'a option

    (** Membership test. *)
    val mem : 'a t -> key -> bool

    (** Labeled iteration over bindings. *)
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit

    (** Labeled in-place filter-map. *)
    val filter_map_inplace : f:(key:key -> data:'a -> 'a option) -> 'a t -> unit

    (** Labeled fold over bindings. *)
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc

    (** Total binding count. *)
    val length : 'a t -> int

    (** Bucket histogram diagnostics. *)
    val stats : 'a t -> statistics

    (** Lazy sequence of bindings. *)
    val to_seq : 'a t -> (key * 'a) Seq.t

    (** Lazy sequence of keys. *)
    val to_seq_keys : 'a t -> key Seq.t

    (** Lazy sequence of values. *)
    val to_seq_values : 'a t -> 'a Seq.t

    (** Adds bindings from sequence. *)
    val add_seq : 'a t -> (key * 'a) Seq.t -> unit

    (** Replaces bindings from sequence. *)
    val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

    (** Builds table from sequence. *)
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  (** Functor building a labeled unseeded hash table over [H]. *)
  module Make (H : HashedType) : S with type key = H.t

  (** Input signature for {!MakeSeeded}. *)
  module type SeededHashedType = sig
    type t
    val equal : t -> t -> bool
    val seeded_hash : int -> t -> int
  end

  (** Labeled output signature of {!MakeSeeded}. *)
  module type SeededS = sig
    (** Key type. *)
    type key

    (** Mutable seeded hash table. *)
    type 'a t = [ `Hashtbl_mono_t of 'a option ]

    (** Creates an empty table with optional randomization. *)
    val create : ?random:bool -> int -> 'a t

    (** Clears all bindings while keeping capacity. *)
    val clear : 'a t -> unit

    (** Clears all bindings and resets bucket capacity. *)
    val reset : 'a t -> unit

    (** Clones a table. *)
    val copy : 'a t -> 'a t

    (** Binds [key] to [data], shadowing prior bindings. *)
    val add : 'a t -> key:key -> data:'a -> unit

    (** Removes newest binding for [key]. *)
    val remove : 'a t -> key -> unit

    (** Removes newest binding for [key] and returns [Some old_data], or [None]. *)
    val find_and_remove : 'a t -> key -> 'a option

    (** Finds newest binding or raises [Not_found]. *)
    val find : 'a t -> key -> 'a

    (** Optional lookup. *)
    val find_opt : 'a t -> key -> 'a option

    (** Lists all values bound to [key]. *)
    val find_all : 'a t -> key -> 'a list

    (** Replaces newest binding of [key] with [data], or inserts. *)
    val replace : 'a t -> key:key -> data:'a -> unit

    (** Replaces newest binding of [key] with [data] and returns any previous value. *)
    val find_and_replace : 'a t -> key:key -> data:'a -> 'a option

    (** Membership test. *)
    val mem : 'a t -> key -> bool

    (** Labeled iteration over bindings. *)
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit

    (** Labeled in-place filter-map. *)
    val filter_map_inplace : f:(key:key -> data:'a -> 'a option) -> 'a t -> unit

    (** Labeled fold over bindings. *)
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc

    (** Total binding count. *)
    val length : 'a t -> int

    (** Bucket histogram diagnostics. *)
    val stats : 'a t -> statistics

    (** Lazy sequence of bindings. *)
    val to_seq : 'a t -> (key * 'a) Seq.t

    (** Lazy sequence of keys. *)
    val to_seq_keys : 'a t -> key Seq.t

    (** Lazy sequence of values. *)
    val to_seq_values : 'a t -> 'a Seq.t

    (** Adds bindings from sequence. *)
    val add_seq : 'a t -> (key * 'a) Seq.t -> unit

    (** Replaces bindings from sequence. *)
    val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

    (** Builds table from sequence. *)
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  (** Functor building a labeled seeded hash table over [H]. *)
  module MakeSeeded (H : SeededHashedType) : SeededS with type key = H.t

  (** Unseeded structural hash function. *)
  val hash : 'a -> int

  (** Seeded structural hash function. *)
  val seeded_hash : int -> 'a -> int

  (** Bounded structural hash function. *)
  val hash_param : int -> int -> 'a -> int

  (** Seeded bounded structural hash function. *)
  val seeded_hash_param : int -> int -> int -> 'a -> int
end

(** Labeled persistent AVL maps. *)
module Map : sig
  (** Input signature of {!Make}. *)
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end

  (** Labeled output signature of {!Make}. *)
  module type S = sig
    (** Key type. *)
    type key

    (** Covariant persistent map type. *)
    type +'a t = [ `Map_t of 'a option ]

    (** Empty map. *)
    val empty : 'a t

    (** Tests whether map has zero bindings. *)
    val is_empty : 'a t -> bool

    (** Tests whether map has exactly one binding (OCaml 5.5+). *)
    val is_singleton : 'a t -> bool

    (** Key membership test. *)
    val mem : key -> 'a t -> bool

    (** Inserts or replaces binding [(key, data)]. *)
    val add : key:key -> data:'a -> 'a t -> 'a t

    (** Updates or removes binding at [key] via [f]. *)
    val update : key:key -> f:('a option -> 'a option) -> 'a t -> 'a t

    (** Singleton map binding [key] to [v]. *)
    val singleton : key -> 'a -> 'a t

    (** Removes any binding for [key]. *)
    val remove : key -> 'a t -> 'a t

    (** Merges two maps via [f]. *)
    val merge : f:(key -> 'a option -> 'b option -> 'c option) -> 'a t -> 'b t -> 'c t

    (** Union of two maps resolving collisions via [f]. *)
    val union : f:(key -> 'a -> 'a -> 'a option) -> 'a t -> 'a t -> 'a t

    (** Total binding count. *)
    val cardinal : 'a t -> int

    (** Increasing association list of bindings. *)
    val bindings : 'a t -> (key * 'a) list

    (** Smallest-key binding; raises [Not_found] if empty. *)
    val min_binding : 'a t -> key * 'a

    (** Optional smallest-key binding. *)
    val min_binding_opt : 'a t -> (key * 'a) option

    (** Largest-key binding; raises [Not_found] if empty. *)
    val max_binding : 'a t -> key * 'a

    (** Optional largest-key binding. *)
    val max_binding_opt : 'a t -> (key * 'a) option

    (** Arbitrary binding; raises [Not_found] if empty. *)
    val choose : 'a t -> key * 'a

    (** Optional arbitrary binding. *)
    val choose_opt : 'a t -> (key * 'a) option

    (** Looks up value at [key] or raises [Not_found]. *)
    val find : key -> 'a t -> 'a

    (** Optional lookup at [key]. *)
    val find_opt : key -> 'a t -> 'a option

    (** Smallest-key binding satisfying monotone [f]; raises [Not_found] if none. *)
    val find_first : f:(key -> bool) -> 'a t -> key * 'a

    (** Optional smallest-key binding satisfying monotone [f]. *)
    val find_first_opt : f:(key -> bool) -> 'a t -> (key * 'a) option

    (** Largest-key binding satisfying anti-monotone [f]; raises [Not_found] if none. *)
    val find_last : f:(key -> bool) -> 'a t -> key * 'a

    (** Optional largest-key binding satisfying anti-monotone [f]. *)
    val find_last_opt : f:(key -> bool) -> 'a t -> (key * 'a) option

    (** Iterates [f ~key ~data] in increasing key order. *)
    val iter : f:(key:key -> data:'a -> unit) -> 'a t -> unit

    (** Folds [f ~key ~data acc] in increasing key order from [init]. *)
    val fold : f:(key:key -> data:'a -> 'acc -> 'acc) -> 'a t -> init:'acc -> 'acc

    (** Maps values via [f]. *)
    val map : f:('a -> 'b) -> 'a t -> 'b t

    (** Maps values with keys via [f]. *)
    val mapi : f:(key -> 'a -> 'b) -> 'a t -> 'b t

    (** Filters bindings satisfying [f]. *)
    val filter : f:(key -> 'a -> bool) -> 'a t -> 'a t

    (** Filters and maps bindings via [f]. *)
    val filter_map : f:(key -> 'a -> 'b option) -> 'a t -> 'b t

    (** Partitions bindings according to [f]. *)
    val partition : f:(key -> 'a -> bool) -> 'a t -> 'a t * 'a t

    (** Splits map around pivot key. *)
    val split : key -> 'a t -> 'a t * 'a option * 'a t

    (** Universal predicate over bindings. *)
    val for_all : f:(key -> 'a -> bool) -> 'a t -> bool

    (** Existential predicate over bindings. *)
    val exists : f:(key -> 'a -> bool) -> 'a t -> bool

    (** Lexicographic map comparison parameterized by [cmp]. *)
    val compare : cmp:('a -> 'a -> int) -> 'a t -> 'a t -> int

    (** Structural map equality parameterized by [cmp]. *)
    val equal : cmp:('a -> 'a -> bool) -> 'a t -> 'a t -> bool

    (** Prepends [data] onto the list bound at [key]. *)
    val add_to_list : key:key -> data:'a -> 'a list t -> 'a list t

    (** Alias for {!bindings}. *)
    val to_list : 'a t -> (key * 'a) list

    (** Builds map from association list. *)
    val of_list : (key * 'a) list -> 'a t

    (** Increasing lazy binding sequence. *)
    val to_seq : 'a t -> (key * 'a) Seq.t

    (** Decreasing lazy binding sequence. *)
    val to_rev_seq : 'a t -> (key * 'a) Seq.t

    (** Increasing lazy binding sequence starting at [low]. *)
    val to_seq_from : key -> 'a t -> (key * 'a) Seq.t

    (** Adds bindings from sequence. *)
    val add_seq : (key * 'a) Seq.t -> 'a t -> 'a t

    (** Builds map from sequence. *)
    val of_seq : (key * 'a) Seq.t -> 'a t
  end

  (** Functor building a labeled persistent AVL map over [Ord]. *)
  module Make (Ord : OrderedType) : S with type key = Ord.t
end

(** Labeled persistent AVL sets. *)
module Set : sig
  (** Input signature of {!Make}. *)
  module type OrderedType = sig
    type t
    val compare : t -> t -> int
  end

  (** Labeled output signature of {!Make}. *)
  module type S = sig
    (** Element type. *)
    type elt

    (** Persistent set type. *)
    type t

    (** Empty set. *)
    val empty : t

    (** Tests whether set has zero elements. *)
    val is_empty : t -> bool

    (** Tests whether set has exactly one element (OCaml 5.5+). *)
    val is_singleton : t -> bool

    (** Element membership test. *)
    val mem : elt -> t -> bool

    (** Inserts element into set. *)
    val add : elt -> t -> t

    (** Singleton set containing element. *)
    val singleton : elt -> t

    (** Removes element from set. *)
    val remove : elt -> t -> t

    (** Set union. *)
    val union : t -> t -> t

    (** Set intersection. *)
    val inter : t -> t -> t

    (** Disjointness test. *)
    val disjoint : t -> t -> bool

    (** Set difference. *)
    val diff : t -> t -> t

    (** Lexicographic set comparison. *)
    val compare : t -> t -> int

    (** Set equality test. *)
    val equal : t -> t -> bool

    (** Subset test. *)
    val subset : t -> t -> bool

    (** Iterates [f] in increasing element order. *)
    val iter : f:(elt -> unit) -> t -> unit

    (** Maps elements via [f]. *)
    val map : f:(elt -> elt) -> t -> t

    (** Folds [f elt acc] in increasing order from [init]. *)
    val fold : f:(elt -> 'acc -> 'acc) -> t -> init:'acc -> 'acc

    (** Universal predicate over elements. *)
    val for_all : f:(elt -> bool) -> t -> bool

    (** Existential predicate over elements. *)
    val exists : f:(elt -> bool) -> t -> bool

    (** Filters elements satisfying [f]. *)
    val filter : f:(elt -> bool) -> t -> t

    (** Filters and maps elements via [f]. *)
    val filter_map : f:(elt -> elt option) -> t -> t

    (** Partitions set according to [f]. *)
    val partition : f:(elt -> bool) -> t -> t * t

    (** Element count. *)
    val cardinal : t -> int

    (** Ordered list of elements. *)
    val elements : t -> elt list

    (** Smallest element; raises [Not_found] if empty. *)
    val min_elt : t -> elt

    (** Optional smallest element. *)
    val min_elt_opt : t -> elt option

    (** Largest element; raises [Not_found] if empty. *)
    val max_elt : t -> elt

    (** Optional largest element. *)
    val max_elt_opt : t -> elt option

    (** Arbitrary element; raises [Not_found] if empty. *)
    val choose : t -> elt

    (** Optional arbitrary element. *)
    val choose_opt : t -> elt option

    (** Splits set around pivot element. *)
    val split : elt -> t -> t * bool * t

    (** Finds equal element or raises [Not_found]. *)
    val find : elt -> t -> elt

    (** Optional element lookup. *)
    val find_opt : elt -> t -> elt option

    (** Smallest element satisfying monotone [f]; raises [Not_found] if none. *)
    val find_first : f:(elt -> bool) -> t -> elt

    (** Optional smallest element satisfying monotone [f]. *)
    val find_first_opt : f:(elt -> bool) -> t -> elt option

    (** Largest element satisfying anti-monotone [f]; raises [Not_found] if none. *)
    val find_last : f:(elt -> bool) -> t -> elt

    (** Optional largest element satisfying anti-monotone [f]. *)
    val find_last_opt : f:(elt -> bool) -> t -> elt option

    (** Builds set from element list. *)
    val of_list : elt list -> t

    (** Alias for {!elements}. *)
    val to_list : t -> elt list

    (** Increasing lazy element sequence starting at [low]. *)
    val to_seq_from : elt -> t -> elt Seq.t

    (** Increasing lazy element sequence. *)
    val to_seq : t -> elt Seq.t

    (** Decreasing lazy element sequence. *)
    val to_rev_seq : t -> elt Seq.t

    (** Adds elements from sequence. *)
    val add_seq : elt Seq.t -> t -> t

    (** Builds set from sequence. *)
    val of_seq : elt Seq.t -> t
  end

  (** Functor building a labeled persistent AVL set over [Ord]. *)
  module Make (Ord : OrderedType) : S with type elt = Ord.t
end
