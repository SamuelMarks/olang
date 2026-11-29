(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Ephemeron] — conjunctive key-driven
    liveness cells ([K1], [K2], [Kn]) and weak-key hash tables with chained GC fixed-point marking. *)

(** Re-exported {!Hashtbl.statistics} bucket distribution record. *)
type statistics = [ `Hashtbl_statistics of int ] = {
  num_bindings : int;
  num_buckets : int;
  max_bucket_length : int;
  bucket_histogram : int array;
}

(** Output signature of unseeded weak-key hash tables ([K1.Make], [K2.Make], [Kn.Make]). *)
module type S = sig
  (** Key type held weakly by each ephemeron binding. *)
  type key

  (** Mutable weak-key hash table mapping [key] to values of type ['a]. *)
  type !'a t = [ `Ephem_table_t of 'a option ]

  (** [create n] allocates a new weak-key hash table with initial capacity hint [n].
      @param n Initial bucket count hint.
      @return Newly allocated weak-key hash table. *)
  val create : int -> 'a t

  (** [clear tbl] removes all bindings from [tbl] without shrinking its bucket array.
      @param tbl Weak-key hash table. *)
  val clear : 'a t -> unit

  (** [reset tbl] removes all bindings from [tbl] and shrinks it back to initial capacity.
      @param tbl Weak-key hash table. *)
  val reset : 'a t -> unit

  (** [copy tbl] returns an independent weak-key hash table containing copies of live bindings.
      @param tbl Weak-key hash table to clone.
      @return Cloned weak-key hash table. *)
  val copy : 'a t -> 'a t

  (** [add tbl k d] binds [k] to [d] in [tbl], shadowing any previous binding for [k].
      @param tbl Weak-key hash table.
      @param k Weakly held key.
      @param d Associated value retained while [k] remains reachable. *)
  val add : 'a t -> key -> 'a -> unit

  (** [remove tbl k] removes the most recent live binding of [k] in [tbl], if any.
      @param tbl Weak-key hash table.
      @param k Key to unbind. *)
  val remove : 'a t -> key -> unit

  (** [find tbl k] returns the value currently bound to live key [k] in [tbl].
      @param tbl Weak-key hash table.
      @param k Lookup key.
      @return Associated value.
      @raise Not_found if [k] has no live binding in [tbl]. *)
  val find : 'a t -> key -> 'a

  (** [find_opt tbl k] returns [Some d] for the current live binding of [k], or [None].
      @param tbl Weak-key hash table.
      @param k Lookup key.
      @return Optional associated value. *)
  val find_opt : 'a t -> key -> 'a option

  (** [find_all tbl k] returns all live values bound to [k] in most-recent-first order.
      @param tbl Weak-key hash table.
      @param k Lookup key.
      @return List of associated values. *)
  val find_all : 'a t -> key -> 'a list

  (** [replace tbl k d] replaces the current binding of [k] with [d], or adds [(k, d)] if absent.
      @param tbl Weak-key hash table.
      @param k Weakly held key.
      @param d Replacement value. *)
  val replace : 'a t -> key -> 'a -> unit

  (** [mem tbl k] tests whether [k] currently has at least one live binding in [tbl].
      @param tbl Weak-key hash table.
      @param k Lookup key.
      @return [true] if bound and live, [false] otherwise. *)
  val mem : 'a t -> key -> bool

  (** [iter fn tbl] applies [fn k d] to every live binding in [tbl].
      @param fn Key-value visitor callback.
      @param tbl Weak-key hash table. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** [filter_map_inplace fn tbl] updates or drops every live binding in [tbl] according to [fn].
      @param fn Transformer returning [Some new_d] to keep or [None] to remove.
      @param tbl Weak-key hash table. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** [fold fn tbl init] folds [fn k d acc] over every live binding in [tbl].
      @param fn Accumulator step function.
      @param tbl Weak-key hash table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** [length tbl] returns an upper-bound count of bindings (including not-yet-swept dead cells).
      @param tbl Weak-key hash table.
      @return Approximate binding count. *)
  val length : 'a t -> int

  (** [stats tbl] returns bucket statistics including dead not-yet-cleaned ephemerons.
      @param tbl Weak-key hash table.
      @return [Hashtbl.statistics] snapshot. *)
  val stats : 'a t -> statistics

  (** [to_seq tbl] produces a lazy sequence of live [(key, value)] pairs in [tbl].
      @param tbl Weak-key hash table.
      @return Sequence of live bindings. *)
  val to_seq : 'a t -> unit -> unit -> (key * 'a) option

  (** [to_seq_keys tbl] produces a lazy sequence of live keys in [tbl].
      @param tbl Weak-key hash table.
      @return Sequence of live keys. *)
  val to_seq_keys : _ t -> unit -> unit -> key option

  (** [to_seq_values tbl] produces a lazy sequence of live values in [tbl].
      @param tbl Weak-key hash table.
      @return Sequence of live values. *)
  val to_seq_values : 'a t -> unit -> unit -> 'a option

  (** [add_seq tbl seq] adds every [(k, d)] pair from [seq] into [tbl].
      @param tbl Destination weak-key hash table.
      @param seq Source sequence of bindings. *)
  val add_seq : 'a t -> (unit -> unit -> (key * 'a) option) -> unit

  (** [replace_seq tbl seq] replaces every [(k, d)] pair from [seq] in [tbl].
      @param tbl Destination weak-key hash table.
      @param seq Source sequence of bindings. *)
  val replace_seq : 'a t -> (unit -> unit -> (key * 'a) option) -> unit

  (** [of_seq seq] builds a fresh weak-key hash table populated from [seq].
      @param seq Source sequence of [(k, d)] pairs.
      @return Newly populated weak-key hash table. *)
  val of_seq : (unit -> unit -> (key * 'a) option) -> 'a t

  (** [clean tbl] purges all collected dead ephemeron cells from [tbl]'s buckets.
      @param tbl Weak-key hash table to compact. *)
  val clean : 'a t -> unit

  (** [stats_alive tbl] cleans dead cells and returns exact statistics for live bindings only.
      @param tbl Weak-key hash table.
      @return Exact [Hashtbl.statistics] of live bindings. *)
  val stats_alive : 'a t -> statistics
end

(** Output signature of seeded weak-key hash tables ([K1.MakeSeeded], [K2.MakeSeeded], [Kn.MakeSeeded]). *)
module type SeededS = sig
  (** Key type held weakly by each ephemeron binding. *)
  type key

  (** Mutable seeded weak-key hash table mapping [key] to values of type ['a]. *)
  type !'a t = [ `Ephem_table_t of 'a option ]

  (** [create ?random n] allocates a weak-key hash table optionally randomized with a PRNG seed.
      @param random Whether to randomize the hash seed.
      @param n Initial capacity hint.
      @return Newly allocated seeded weak-key hash table. *)
  val create : ?random:bool -> int -> 'a t

  (** [clear tbl] removes all bindings without shrinking [tbl]. *)
  val clear : 'a t -> unit

  (** [reset tbl] clears and shrinks [tbl] back to initial capacity. *)
  val reset : 'a t -> unit

  (** [copy tbl] clones live bindings of [tbl]. *)
  val copy : 'a t -> 'a t

  (** [add tbl k d] binds [k] to [d], shadowing prior bindings of [k]. *)
  val add : 'a t -> key -> 'a -> unit

  (** [remove tbl k] removes the most recent live binding of [k]. *)
  val remove : 'a t -> key -> unit

  (** [find tbl k] returns the live value bound to [k] or raises [Not_found]. *)
  val find : 'a t -> key -> 'a

  (** [find_opt tbl k] returns [Some d] for live key [k] or [None]. *)
  val find_opt : 'a t -> key -> 'a option

  (** [find_all tbl k] lists all live values bound to [k]. *)
  val find_all : 'a t -> key -> 'a list

  (** [replace tbl k d] replaces or inserts [(k, d)] in [tbl]. *)
  val replace : 'a t -> key -> 'a -> unit

  (** [mem tbl k] tests whether [k] has a live binding in [tbl]. *)
  val mem : 'a t -> key -> bool

  (** [iter fn tbl] visits every live [(k, d)] binding in [tbl]. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** [filter_map_inplace fn tbl] transforms or drops live bindings in place. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** [fold fn tbl init] folds over all live [(k, d)] bindings in [tbl]. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** [length tbl] returns the upper-bound binding count of [tbl]. *)
  val length : 'a t -> int

  (** [stats tbl] returns bucket statistics including uncleaned dead cells. *)
  val stats : 'a t -> statistics

  (** [to_seq tbl] yields live [(k, d)] pairs lazily. *)
  val to_seq : 'a t -> unit -> unit -> (key * 'a) option

  (** [to_seq_keys tbl] yields live keys lazily. *)
  val to_seq_keys : _ t -> unit -> unit -> key option

  (** [to_seq_values tbl] yields live values lazily. *)
  val to_seq_values : 'a t -> unit -> unit -> 'a option

  (** [add_seq tbl seq] inserts all bindings from [seq]. *)
  val add_seq : 'a t -> (unit -> unit -> (key * 'a) option) -> unit

  (** [replace_seq tbl seq] replaces all bindings from [seq]. *)
  val replace_seq : 'a t -> (unit -> unit -> (key * 'a) option) -> unit

  (** [of_seq seq] builds a fresh seeded weak-key table from [seq]. *)
  val of_seq : (unit -> unit -> (key * 'a) option) -> 'a t

  (** [clean tbl] purges collected dead ephemerons from [tbl]. *)
  val clean : 'a t -> unit

  (** [stats_alive tbl] returns exact statistics of live bindings in [tbl]. *)
  val stats_alive : 'a t -> statistics
end

(** Single-key (`1`-key) ephemerons retaining data iff the sole key remains reachable. *)
module K1 : sig
  (** Mutable ephemeron pairing one weak key of type ['k] with a data slot of type ['d]. *)
  type ('k, 'd) t = [ `Ephem_k1 of ('k * 'd) option ]

  (** [create ()] allocates an empty 1-key ephemeron with unset key and unset data.
      @return Empty 1-key ephemeron. *)
  val create : unit -> ('k, 'd) t

  (** [get_key e] returns [Some k] if [e]'s key is set and live, or [None] otherwise.
      @param e 1-key ephemeron.
      @return Optional strong reference to the key. *)
  val get_key : ('k, 'd) t -> 'k option

  (** [get_key_copy e] returns a shallow copy of [e]'s live key without darkening it.
      @param e 1-key ephemeron.
      @return Optional shallow key copy. *)
  val get_key_copy : ('k, 'd) t -> 'k option

  (** [set_key e k] sets the weak key of [e] to [k].
      @param e 1-key ephemeron.
      @param k Key value. *)
  val set_key : ('k, 'd) t -> 'k -> unit

  (** [unset_key e] clears the key slot of [e].
      @param e 1-key ephemeron. *)
  val unset_key : ('k, 'd) t -> unit

  (** [check_key e] reports whether [e]'s key is currently set and live.
      @param e 1-key ephemeron.
      @return [true] if live, [false] otherwise. *)
  val check_key : ('k, 'd) t -> bool

  (** [blit_key src dst] copies the weak key slot from [src] to [dst].
      @param src Source 1-key ephemeron.
      @param dst Destination 1-key ephemeron. *)
  val blit_key : ('k, _) t -> ('k, _) t -> unit

  (** [get_data e] returns [Some d] if [e]'s data is set and retained, or [None] otherwise.
      @param e 1-key ephemeron.
      @return Optional data value. *)
  val get_data : ('k, 'd) t -> 'd option

  (** [get_data_copy e] returns a shallow copy of [e]'s live data without darkening it.
      @param e 1-key ephemeron.
      @return Optional shallow data copy. *)
  val get_data_copy : ('k, 'd) t -> 'd option

  (** [set_data e d] sets the data slot of [e] to [d].
      @param e 1-key ephemeron.
      @param d Data value. *)
  val set_data : ('k, 'd) t -> 'd -> unit

  (** [unset_data e] clears the data slot of [e].
      @param e 1-key ephemeron. *)
  val unset_data : ('k, 'd) t -> unit

  (** [check_data e] reports whether [e]'s data slot is currently set and live.
      @param e 1-key ephemeron.
      @return [true] if live, [false] otherwise. *)
  val check_data : ('k, 'd) t -> bool

  (** [blit_data src dst] copies the data slot from [src] to [dst].
      @param src Source 1-key ephemeron.
      @param dst Destination 1-key ephemeron. *)
  val blit_data : (_, 'd) t -> (_, 'd) t -> unit

  (** [make k d] creates an immutable-key style 1-key ephemeron initialized with [k] and [d].
      @param k Key value.
      @param d Data value retained while [k] is live.
      @return Initialized 1-key ephemeron. *)
  val make : 'k -> 'd -> ('k, 'd) t

  (** [query e k] returns [Some d] iff [e]'s live key is physically identical (`==`) to [k].
      @param e 1-key ephemeron.
      @param k Physical key witness.
      @return [Some d] on physical key match, [None] otherwise. *)
  val query : ('k, 'd) t -> 'k -> 'd option

  (** Mutable bag of 1-key ephemerons supporting association-bucket operations. *)
  module Bucket : sig
    (** Mutable bucket of [('k, 'd)] ephemerons. *)
    type ('k, 'd) t = [ `Ephem_k1 of ('k * 'd) option ] list ref

    (** [make ()] creates an empty 1-key ephemeron bucket. *)
    val make : unit -> ('k, 'd) t

    (** [add b k d] inserts [(k, d)] into bucket [b]. *)
    val add : ('k, 'd) t -> 'k -> 'd -> unit

    (** [remove b k] removes the newest binding physically matching [k] from [b]. *)
    val remove : ('k, 'd) t -> 'k -> unit

    (** [find b k] finds the newest data value physically bound to [k] in [b]. *)
    val find : ('k, 'd) t -> 'k -> 'd option

    (** [length b] counts live bindings in [b]. *)
    val length : ('k, 'd) t -> int

    (** [clear b] removes all bindings from [b]. *)
    val clear : ('k, 'd) t -> unit
  end

  (** Unseeded weak-key hash table functor. *)
  module Make (H : Hashtbl.HashedType) : S with type key = H.t

  (** Seeded weak-key hash table functor. *)
  module MakeSeeded (H : Hashtbl.SeededHashedType) : SeededS with type key = H.t
end

(** Two-key (`2`-key) conjunctive ephemerons retaining data iff BOTH keys remain reachable. *)
module K2 : sig
  (** Mutable ephemeron pairing two weak keys ['k1], ['k2] with a data slot ['d]. *)
  type ('k1, 'k2, 'd) t = [ `Ephem_k2 of ('k1 * 'k2 * 'd) option ]

  (** [create ()] allocates an empty 2-key ephemeron. *)
  val create : unit -> ('k1, 'k2, 'd) t

  (** [get_key1 e] returns [Some k1] if the first key is live, or [None]. *)
  val get_key1 : ('k1, 'k2, 'd) t -> 'k1 option

  (** [get_key1_copy e] returns a shallow copy of the first key without darkening it. *)
  val get_key1_copy : ('k1, 'k2, 'd) t -> 'k1 option

  (** [set_key1 e k1] sets the first weak key of [e]. *)
  val set_key1 : ('k1, 'k2, 'd) t -> 'k1 -> unit

  (** [unset_key1 e] clears the first weak key of [e]. *)
  val unset_key1 : ('k1, 'k2, 'd) t -> unit

  (** [check_key1 e] checks whether the first key of [e] is live. *)
  val check_key1 : ('k1, 'k2, 'd) t -> bool

  (** [get_key2 e] returns [Some k2] if the second key is live, or [None]. *)
  val get_key2 : ('k1, 'k2, 'd) t -> 'k2 option

  (** [get_key2_copy e] returns a shallow copy of the second key without darkening it. *)
  val get_key2_copy : ('k1, 'k2, 'd) t -> 'k2 option

  (** [set_key2 e k2] sets the second weak key of [e]. *)
  val set_key2 : ('k1, 'k2, 'd) t -> 'k2 -> unit

  (** [unset_key2 e] clears the second weak key of [e]. *)
  val unset_key2 : ('k1, 'k2, 'd) t -> unit

  (** [check_key2 e] checks whether the second key of [e] is live. *)
  val check_key2 : ('k1, 'k2, 'd) t -> bool

  (** [blit_key1 src dst] copies key 1 from [src] to [dst]. *)
  val blit_key1 : ('k1, _, _) t -> ('k1, _, _) t -> unit

  (** [blit_key2 src dst] copies key 2 from [src] to [dst]. *)
  val blit_key2 : (_, 'k2, _) t -> (_, 'k2, _) t -> unit

  (** [blit_key12 src dst] copies both keys from [src] to [dst]. *)
  val blit_key12 : ('k1, 'k2, _) t -> ('k1, 'k2, _) t -> unit

  (** [get_data e] returns [Some d] if data is set and both keys remain live, or [None]. *)
  val get_data : ('k1, 'k2, 'd) t -> 'd option

  (** [get_data_copy e] returns an undarkened shallow copy of [e]'s live data. *)
  val get_data_copy : ('k1, 'k2, 'd) t -> 'd option

  (** [set_data e d] sets the data slot of [e]. *)
  val set_data : ('k1, 'k2, 'd) t -> 'd -> unit

  (** [unset_data e] clears the data slot of [e]. *)
  val unset_data : ('k1, 'k2, 'd) t -> unit

  (** [check_data e] checks whether [e]'s data slot is live. *)
  val check_data : ('k1, 'k2, 'd) t -> bool

  (** [blit_data src dst] copies the data slot from [src] to [dst]. *)
  val blit_data : (_, _, 'd) t -> (_, _, 'd) t -> unit

  (** [make k1 k2 d] creates a 2-key ephemeron initialized with keys [k1], [k2] and data [d]. *)
  val make : 'k1 -> 'k2 -> 'd -> ('k1, 'k2, 'd) t

  (** [query e k1 k2] returns [Some d] iff [e]'s live keys are physically [k1] and [k2]. *)
  val query : ('k1, 'k2, 'd) t -> 'k1 -> 'k2 -> 'd option

  (** Mutable bag of 2-key ephemerons. *)
  module Bucket : sig
    (** Mutable bucket of [('k1, 'k2, 'd)] ephemerons. *)
    type ('k1, 'k2, 'd) t = [ `Ephem_k2 of ('k1 * 'k2 * 'd) option ] list ref

    (** [make ()] creates an empty 2-key ephemeron bucket. *)
    val make : unit -> ('k1, 'k2, 'd) t

    (** [add b k1 k2 d] inserts [(k1, k2, d)] into [b]. *)
    val add : ('k1, 'k2, 'd) t -> 'k1 -> 'k2 -> 'd -> unit

    (** [remove b k1 k2] removes the newest binding physically matching [(k1, k2)]. *)
    val remove : ('k1, 'k2, 'd) t -> 'k1 -> 'k2 -> unit

    (** [find b k1 k2] finds the newest data bound to physical keys [k1] and [k2]. *)
    val find : ('k1, 'k2, 'd) t -> 'k1 -> 'k2 -> 'd option

    (** [length b] counts live bindings in [b]. *)
    val length : ('k1, 'k2, 'd) t -> int

    (** [clear b] removes all bindings from [b]. *)
    val clear : ('k1, 'k2, 'd) t -> unit
  end

  (** Unseeded 2-key weak hash table functor. *)
  module Make (H1 : Hashtbl.HashedType) (H2 : Hashtbl.HashedType) :
    S with type key = H1.t * H2.t

  (** Seeded 2-key weak hash table functor. *)
  module MakeSeeded (H1 : Hashtbl.SeededHashedType) (H2 : Hashtbl.SeededHashedType) :
    SeededS with type key = H1.t * H2.t
end

(** Arity-[n] conjunctive ephemerons retaining data iff ALL [n] keys remain reachable. *)
module Kn : sig
  (** Mutable ephemeron pairing [n] weak keys of type ['k] with a data slot of type ['d]. *)
  type ('k, 'd) t = [ `Ephem_kn of nativeint ]

  (** [create n] allocates an empty [n]-key ephemeron.
      @param n Non-negative number of key slots.
      @return Newly allocated [n]-key ephemeron. *)
  val create : int -> ('k, 'd) t

  (** [get_key e i] returns [Some k] if key [i] of [e] is live, or [None]. *)
  val get_key : ('k, 'd) t -> int -> 'k option

  (** [get_key_copy e i] returns a shallow copy of key [i] without darkening it. *)
  val get_key_copy : ('k, 'd) t -> int -> 'k option

  (** [set_key e i k] sets key slot [i] of [e] to [k]. *)
  val set_key : ('k, 'd) t -> int -> 'k -> unit

  (** [unset_key e i] clears key slot [i] of [e]. *)
  val unset_key : ('k, 'd) t -> int -> unit

  (** [check_key e i] reports whether key slot [i] of [e] is live. *)
  val check_key : ('k, 'd) t -> int -> bool

  (** [blit_key src srcoff dst dstoff len] copies [len] key slots from [src] to [dst]. *)
  val blit_key : ('k, _) t -> int -> ('k, _) t -> int -> int -> unit

  (** [get_data e] returns [Some d] if data is set and all [n] keys remain live. *)
  val get_data : ('k, 'd) t -> 'd option

  (** [get_data_copy e] returns an undarkened shallow copy of [e]'s live data. *)
  val get_data_copy : ('k, 'd) t -> 'd option

  (** [set_data e d] sets the data slot of [e]. *)
  val set_data : ('k, 'd) t -> 'd -> unit

  (** [unset_data e] clears the data slot of [e]. *)
  val unset_data : ('k, 'd) t -> unit

  (** [check_data e] checks whether [e]'s data slot is live. *)
  val check_data : ('k, 'd) t -> bool

  (** [blit_data src dst] copies the data slot from [src] to [dst] when all [src] keys are live. *)
  val blit_data : ('k, 'd) t -> ('k, 'd) t -> unit

  (** [make keys d] creates an [Array.length keys]-arity ephemeron populated with [keys] and [d]. *)
  val make : 'k array -> 'd -> ('k, 'd) t

  (** [query e keys] returns [Some d] iff [e] has arity [Array.length keys] and every key matches physically. *)
  val query : ('k, 'd) t -> 'k array -> 'd option

  (** Mutable bag of [n]-key ephemerons. *)
  module Bucket : sig
    (** Mutable bucket of [('k, 'd)] [n]-key ephemerons. *)
    type ('k, 'd) t = [ `Ephem_kn of nativeint ] list ref

    (** [make ()] creates an empty [n]-key ephemeron bucket. *)
    val make : unit -> ('k, 'd) t

    (** [add b keys d] inserts [(keys, d)] into [b]. *)
    val add : ('k, 'd) t -> 'k array -> 'd -> unit

    (** [remove b keys] removes the newest binding physically matching all elements of [keys]. *)
    val remove : ('k, 'd) t -> 'k array -> unit

    (** [find b keys] finds the newest data bound to physical key vector [keys]. *)
    val find : ('k, 'd) t -> 'k array -> 'd option

    (** [length b] counts live bindings in [b]. *)
    val length : ('k, 'd) t -> int

    (** [clear b] removes all bindings from [b]. *)
    val clear : ('k, 'd) t -> unit
  end

  (** Unseeded [n]-key weak hash table functor. *)
  module Make (H : Hashtbl.HashedType) : S with type key = H.t array

  (** Seeded [n]-key weak hash table functor. *)
  module MakeSeeded (H : Hashtbl.SeededHashedType) : SeededS with type key = H.t array
end
