(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Hashtbl] — mutable hash
    tables backed by power-of-two bucket arrays, [caml_hash] seeded hashing,
    multi-binding shadow semantics, and [Make] / [MakeSeeded] functors. *)

(** Polymorphic mutable hash table mapping keys of type ['a] to values of type ['b]. *)
type ('a, 'b) t = [ `Hashtbl_t of ('a * 'b) option ]

(** Bucket distribution diagnostics returned by {!stats}. *)
type statistics = [ `Hashtbl_statistics of int ] = {
  num_bindings : int;
  num_buckets : int;
  max_bucket_length : int;
  bucket_histogram : int array;
}

(** Allocates a fresh hash table sized for approximately [n] bindings using a
    power-of-two bucket array.
    @param random Optional per-table seed randomization flag (defaults to {!is_randomized}).
    @param n Initial expected binding count.
    @return Fresh empty hash table. *)
val create : ?random:bool -> int -> ('a, 'b) t

(** Removes all bindings from [tbl] while retaining its current bucket array size.
    @param tbl Target hash table. *)
val clear : ('a, 'b) t -> unit

(** Removes all bindings from [tbl] and shrinks its bucket array to initial capacity.
    @param tbl Target hash table. *)
val reset : ('a, 'b) t -> unit

(** Returns an independent copy of [tbl] preserving bucket chains and shadow order.
    @param tbl Source hash table.
    @return Fresh copy of [tbl]. *)
val copy : ('a, 'b) t -> ('a, 'b) t

(** Binds [key] to [data] in [tbl], shadowing any prior binding for [key]
    (restored if the new binding is later removed via {!remove}).
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Associated value. *)
val add : ('a, 'b) t -> 'a -> 'b -> unit

(** Returns the most recent binding of [key] in [tbl].
    @param tbl Source hash table.
    @param key Lookup key.
    @return Most recently added value bound to [key].
    @raise Not_found if [key] is unbound in [tbl]. *)
val find : ('a, 'b) t -> 'a -> 'b

(** Returns [Some data] for the most recent binding of [key], or [None] if unbound.
    @param tbl Source hash table.
    @param key Lookup key.
    @return Optional bound value. *)
val find_opt : ('a, 'b) t -> 'a -> 'b option

(** Returns all values bound to [key] in [tbl], ordered from most recent to oldest.
    @param tbl Source hash table.
    @param key Lookup key.
    @return List of values bound to [key]. *)
val find_all : ('a, 'b) t -> 'a -> 'b list

(** Tests whether [key] has at least one binding in [tbl].
    @param tbl Source hash table.
    @param key Lookup key.
    @return [true] if [key] is bound. *)
val mem : ('a, 'b) t -> 'a -> bool

(** Removes the most recent binding of [key] in [tbl], revealing any shadowed
    prior binding; no-op if [key] is unbound.
    @param tbl Target hash table.
    @param key Key whose newest binding should be removed. *)
val remove : ('a, 'b) t -> 'a -> unit

(** Removes the most recent binding of [key] in [tbl] and returns [Some old_data],
    or returns [None] if [key] was unbound (OCaml 5.5+).
    @param tbl Target hash table.
    @param key Key whose newest binding should be removed.
    @return Previous bound value if present. *)
val find_and_remove : ('a, 'b) t -> 'a -> 'b option

(** Replaces the most recent binding of [key] with [data], or adds [(key, data)]
    if [key] was unbound.
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Replacement value. *)
val replace : ('a, 'b) t -> 'a -> 'b -> unit

(** Replaces the most recent binding of [key] with [data] and returns [Some old_data],
    or adds [(key, data)] and returns [None] if [key] was unbound (OCaml 5.5+).
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Replacement value.
    @return Previous bound value if present. *)
val find_and_replace : ('a, 'b) t -> 'a -> 'b -> 'b option

(** Applies [f key data] to every binding in [tbl] (including shadowed bindings).
    @param f Binding callback.
    @param tbl Source hash table. *)
val iter : ('a -> 'b -> unit) -> ('a, 'b) t -> unit

(** Updates or removes bindings in [tbl] in place according to [f key data]:
    [Some v'] replaces [data] with [v'] and [None] deletes that binding.
    @param f In-place partial transformer.
    @param tbl Target hash table. *)
val filter_map_inplace : ('a -> 'b -> 'b option) -> ('a, 'b) t -> unit

(** Folds [f key data acc] across all bindings in [tbl] (including shadowed ones).
    @param f Accumulator step.
    @param tbl Source hash table.
    @param init Initial accumulator.
    @return Final accumulator. *)
val fold : ('a -> 'b -> 'acc -> 'acc) -> ('a, 'b) t -> 'acc -> 'acc

(** Returns the total number of bindings in [tbl] (counting shadowed bindings).
    @param tbl Source hash table.
    @return Total binding count (>= 0). *)
val length : ('a, 'b) t -> int

(** Enables randomized hash seeds by default for subsequent {!create} calls. *)
val randomize : unit -> unit

(** Reports whether default hash-table randomization is currently active.
    @return [true] if randomized mode is enabled. *)
val is_randomized : unit -> bool

(** Rehashes a copy of [tbl], optionally toggling seed randomization.
    @param random Optional randomization override.
    @param tbl Source hash table.
    @return Fresh rehashed table preserving shadow order. *)
val rebuild : ?random:bool -> ('a, 'b) t -> ('a, 'b) t

(** Computes bucket length histogram diagnostics for [tbl].
    @param tbl Source hash table.
    @return {!statistics} record. *)
val stats : ('a, 'b) t -> statistics

(** Returns a lazy sequence of [(key, data)] pairs over [tbl].
    @param tbl Source hash table.
    @return Lazy binding sequence. *)
val to_seq : ('a, 'b) t -> ('a * 'b) Seq.t

(** Returns a lazy sequence of keys in [tbl].
    @param tbl Source hash table.
    @return Lazy key sequence. *)
val to_seq_keys : ('a, 'b) t -> 'a Seq.t

(** Returns a lazy sequence of values in [tbl].
    @param tbl Source hash table.
    @return Lazy value sequence. *)
val to_seq_values : ('a, 'b) t -> 'b Seq.t

(** Adds each [(key, data)] from [s] to [tbl] via {!add}.
    @param tbl Target hash table.
    @param s Source binding sequence. *)
val add_seq : ('a, 'b) t -> ('a * 'b) Seq.t -> unit

(** Inserts each [(key, data)] from [s] into [tbl] via {!replace}.
    @param tbl Target hash table.
    @param s Source binding sequence. *)
val replace_seq : ('a, 'b) t -> ('a * 'b) Seq.t -> unit

(** Creates a fresh hash table populated from [s] via {!replace_seq}.
    @param s Source binding sequence.
    @return Fresh hash table. *)
val of_seq : ('a * 'b) Seq.t -> ('a, 'b) t

(** Unseeded structural hash function ([seeded_hash 0 x]).
    @param x Value to hash.
    @return Non-negative hash integer. *)
val hash : 'a -> int

(** Seeded structural hash function backed by [caml_hash].
    @param seed Integer hash seed.
    @param x Value to hash.
    @return Non-negative hash integer. *)
val seeded_hash : int -> 'a -> int

(** Bounded structural hash inspecting at most [meaningful] nodes and [total] nodes.
    @param meaningful Maximum meaningful nodes to mix.
    @param total Maximum total nodes to visit.
    @param x Value to hash.
    @return Non-negative hash integer. *)
val hash_param : int -> int -> 'a -> int

(** Seeded bounded structural hash backed by [caml_hash].
    @param meaningful Maximum meaningful nodes to mix.
    @param total Maximum total nodes to visit.
    @param seed Integer hash seed.
    @param x Value to hash.
    @return Non-negative hash integer. *)
val seeded_hash_param : int -> int -> int -> 'a -> int

(** Input signature for {!Make} (unseeded custom key equality and hash). *)
module type HashedType = sig
  (** Key type. *)
  type t

  (** Key equality predicate compatible with {!hash}.
      @param k1 First key.
      @param k2 Second key.
      @return [true] iff [k1] and [k2] are equal. *)
  val equal : t -> t -> bool

  (** Non-negative hash function compatible with {!equal}.
      @param k Key value.
      @return Integer hash. *)
  val hash : t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Key type of the hash table. *)
  type key

  (** Mutable hash table mapping {!key} to values of type ['a]. *)
  type 'a t = [ `Hashtbl_mono_t of 'a option ]

  (** Allocates an empty table sized for approximately [n] bindings.
      @param n Initial expected binding count.
      @return Fresh hash table. *)
  val create : int -> 'a t

  (** Removes all bindings while preserving current bucket capacity.
      @param tbl Target table. *)
  val clear : 'a t -> unit

  (** Removes all bindings and shrinks the bucket array to initial capacity.
      @param tbl Target table. *)
  val reset : 'a t -> unit

  (** Clones [tbl] preserving shadow chains.
      @param tbl Source table.
      @return Independent table copy. *)
  val copy : 'a t -> 'a t

  (** Binds [k] to [v] in [tbl], shadowing prior bindings of [k].
      @param tbl Target table.
      @param k Lookup key.
      @param v Associated value. *)
  val add : 'a t -> key -> 'a -> unit

  (** Removes the most recent binding of [k] in [tbl].
      @param tbl Target table.
      @param k Key to remove once. *)
  val remove : 'a t -> key -> unit

  (** Removes the most recent binding of [k] in [tbl] and returns [Some old_val],
      or returns [None] if [k] was unbound (OCaml 5.5+).
      @param tbl Target table.
      @param k Key to remove once.
      @return Previous bound value if present. *)
  val find_and_remove : 'a t -> key -> 'a option

  (** Looks up the most recent binding of [k] in [tbl].
      @param tbl Source table.
      @param k Lookup key.
      @return Most recently bound value.
      @raise Not_found if [k] is unbound. *)
  val find : 'a t -> key -> 'a

  (** Optional counterpart to {!find}.
      @param tbl Source table.
      @param k Lookup key.
      @return [Some v] if bound, or [None]. *)
  val find_opt : 'a t -> key -> 'a option

  (** Returns all values bound to [k] ordered from newest to oldest.
      @param tbl Source table.
      @param k Lookup key.
      @return List of bound values. *)
  val find_all : 'a t -> key -> 'a list

  (** Replaces the newest binding of [k] with [v], or inserts [(k, v)] if absent.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value. *)
  val replace : 'a t -> key -> 'a -> unit

  (** Replaces the newest binding of [k] with [v] and returns [Some old_val],
      or inserts [(k, v)] and returns [None] if absent (OCaml 5.5+).
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value.
      @return Previous bound value if present. *)
  val find_and_replace : 'a t -> key -> 'a -> 'a option

  (** Tests whether [k] has at least one binding in [tbl].
      @param tbl Source table.
      @param k Lookup key.
      @return [true] iff [k] is bound. *)
  val mem : 'a t -> key -> bool

  (** Applies [f k v] across all bindings in [tbl].
      @param f Binding callback.
      @param tbl Source table. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** Filters and updates bindings in [tbl] in place.
      @param f Partial value transformer.
      @param tbl Target table. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** Folds [f k v acc] across all bindings in [tbl].
      @param f Accumulator step.
      @param tbl Source table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** Returns the total number of active and shadowed bindings in [tbl].
      @param tbl Source table.
      @return Binding count (>= 0). *)
  val length : 'a t -> int

  (** Computes bucket distribution statistics for [tbl].
      @param tbl Source table.
      @return {!statistics} record. *)
  val stats : 'a t -> statistics

  (** Returns a lazy sequence of [(key, value)] bindings in [tbl].
      @param tbl Source table.
      @return Lazy binding sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t

  (** Returns a lazy sequence of keys in [tbl].
      @param tbl Source table.
      @return Lazy key sequence. *)
  val to_seq_keys : 'a t -> key Seq.t

  (** Returns a lazy sequence of values in [tbl].
      @param tbl Source table.
      @return Lazy value sequence. *)
  val to_seq_values : 'a t -> 'a Seq.t

  (** Adds every binding yielded by [s] into [tbl] via {!add}.
      @param tbl Target table.
      @param s Source binding sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** Inserts every binding yielded by [s] into [tbl] via {!replace}.
      @param tbl Target table.
      @param s Source binding sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** Builds a fresh table populated from [s] via {!replace_seq}.
      @param s Source binding sequence.
      @return Fresh hash table. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a monomorphic-key hash table over an unseeded hashed key module. *)
module Make (H : HashedType) : S with type key = H.t

(** Input signature for {!MakeSeeded} (seeded custom key equality and hash). *)
module type SeededHashedType = sig
  (** Key type. *)
  type t

  (** Key equality predicate compatible with {!seeded_hash}.
      @param k1 First key.
      @param k2 Second key.
      @return [true] iff [k1] and [k2] are equal. *)
  val equal : t -> t -> bool

  (** Seeded hash function mapping [(seed, key)] to an integer hash.
      @param seed Per-table integer seed.
      @param k Key value.
      @return Integer hash. *)
  val seeded_hash : int -> t -> int
end

(** Output signature of {!MakeSeeded}. *)
module type SeededS = sig
  (** Key type of the seeded hash table. *)
  type key

  (** Mutable seeded hash table mapping {!key} to values of type ['a]. *)
  type 'a t = [ `Hashtbl_mono_t of 'a option ]

  (** Allocates an empty table sized for approximately [n] bindings.
      @param random Optional per-table randomization flag.
      @param n Initial expected binding count.
      @return Fresh seeded hash table. *)
  val create : ?random:bool -> int -> 'a t

  (** Removes all bindings while preserving current bucket capacity.
      @param tbl Target table. *)
  val clear : 'a t -> unit

  (** Removes all bindings and shrinks the bucket array to initial capacity.
      @param tbl Target table. *)
  val reset : 'a t -> unit

  (** Clones [tbl] preserving shadow chains and seed.
      @param tbl Source table.
      @return Independent table copy. *)
  val copy : 'a t -> 'a t

  (** Binds [k] to [v] in [tbl], shadowing prior bindings of [k].
      @param tbl Target table.
      @param k Lookup key.
      @param v Associated value. *)
  val add : 'a t -> key -> 'a -> unit

  (** Removes the most recent binding of [k] in [tbl].
      @param tbl Target table.
      @param k Key to remove once. *)
  val remove : 'a t -> key -> unit

  (** Removes the most recent binding of [k] in [tbl] and returns [Some old_val],
      or returns [None] if [k] was unbound (OCaml 5.5+).
      @param tbl Target table.
      @param k Key to remove once.
      @return Previous bound value if present. *)
  val find_and_remove : 'a t -> key -> 'a option

  (** Looks up the most recent binding of [k] in [tbl].
      @param tbl Source table.
      @param k Lookup key.
      @return Most recently bound value.
      @raise Not_found if [k] is unbound. *)
  val find : 'a t -> key -> 'a

  (** Optional counterpart to {!find}.
      @param tbl Source table.
      @param k Lookup key.
      @return [Some v] if bound, or [None]. *)
  val find_opt : 'a t -> key -> 'a option

  (** Returns all values bound to [k] ordered from newest to oldest.
      @param tbl Source table.
      @param k Lookup key.
      @return List of bound values. *)
  val find_all : 'a t -> key -> 'a list

  (** Replaces the newest binding of [k] with [v], or inserts [(k, v)] if absent.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value. *)
  val replace : 'a t -> key -> 'a -> unit

  (** Replaces the newest binding of [k] with [v] and returns [Some old_val],
      or inserts [(k, v)] and returns [None] if absent (OCaml 5.5+).
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value.
      @return Previous bound value if present. *)
  val find_and_replace : 'a t -> key -> 'a -> 'a option

  (** Tests whether [k] has at least one binding in [tbl].
      @param tbl Source table.
      @param k Lookup key.
      @return [true] iff [k] is bound. *)
  val mem : 'a t -> key -> bool

  (** Applies [f k v] across all bindings in [tbl].
      @param f Binding callback.
      @param tbl Source table. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** Filters and updates bindings in [tbl] in place.
      @param f Partial value transformer.
      @param tbl Target table. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** Folds [f k v acc] across all bindings in [tbl].
      @param f Accumulator step.
      @param tbl Source table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** Returns the total number of active and shadowed bindings in [tbl].
      @param tbl Source table.
      @return Binding count (>= 0). *)
  val length : 'a t -> int

  (** Computes bucket distribution statistics for [tbl].
      @param tbl Source table.
      @return {!statistics} record. *)
  val stats : 'a t -> statistics

  (** Returns a lazy sequence of [(key, value)] bindings in [tbl].
      @param tbl Source table.
      @return Lazy binding sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t

  (** Returns a lazy sequence of keys in [tbl].
      @param tbl Source table.
      @return Lazy key sequence. *)
  val to_seq_keys : 'a t -> key Seq.t

  (** Returns a lazy sequence of values in [tbl].
      @param tbl Source table.
      @return Lazy value sequence. *)
  val to_seq_values : 'a t -> 'a Seq.t

  (** Adds every binding yielded by [s] into [tbl] via {!add}.
      @param tbl Target table.
      @param s Source binding sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** Inserts every binding yielded by [s] into [tbl] via {!replace}.
      @param tbl Target table.
      @param s Source binding sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** Builds a fresh table populated from [s] via {!replace_seq}.
      @param s Source binding sequence.
      @return Fresh seeded hash table. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a randomized/seeded monomorphic-key hash table over a seeded hashed key module. *)
module MakeSeeded (H : SeededHashedType) : SeededS with type key = H.t
