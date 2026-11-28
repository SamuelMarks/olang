(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Hashtbl] — power-of-two
    chained hash tables with [caml_hash] seeded hashing, multi-binding shadow
    preservation across resizes, and [Make] / [MakeSeeded] functors. *)

(** Seeded Murmur3/Sip-style runtime structural hash primitive. *)
external caml_hash : int -> int -> int -> 'a -> int = "caml_hash" [@@noalloc]

(** Seeded bounded structural hash.
    @param meaningful Maximum meaningful nodes to mix.
    @param total Maximum total nodes to visit.
    @param seed Integer hash seed.
    @param x Value to hash.
    @return Non-negative hash integer. *)
let seeded_hash_param (meaningful : int) (total : int) (seed : int) (x : 'a) : int =
  caml_hash meaningful total seed x

(** Unseeded bounded structural hash.
    @param meaningful Maximum meaningful nodes to mix.
    @param total Maximum total nodes to visit.
    @param x Value to hash.
    @return Non-negative hash integer. *)
let hash_param (meaningful : int) (total : int) (x : 'a) : int =
  caml_hash meaningful total 0 x

(** Seeded structural hash ([meaningful = 10, total = 100]).
    @param seed Integer hash seed.
    @param x Value to hash.
    @return Non-negative hash integer. *)
let seeded_hash (seed : int) (x : 'a) : int =
  caml_hash 10 100 seed x

(** Unseeded structural hash ([seed = 0]).
    @param x Value to hash.
    @return Non-negative hash integer. *)
let hash (x : 'a) : int =
  caml_hash 10 100 0 x

(** Domain-safe global flag controlling whether {!create} randomizes seeds by default. *)
let randomized_default : bool Atomic.t = Atomic.make false

(** Domain-safe SplitMix-style counter producing distinct non-zero per-table seeds. *)
let seed_counter : int Atomic.t = Atomic.make 0x517cc1b7

(** Enables default hash-table randomization across all domains. *)
let randomize () : unit =
  Atomic.set randomized_default true

(** Queries whether default hash-table randomization is enabled.
    @return [true] if enabled. *)
let is_randomized () : bool =
  Atomic.get randomized_default

(** Mixes the next atomic SplitMix step to derive a fresh per-table seed.
    @return Fresh mixed integer seed. *)
let fresh_random_seed () : int =
  let raw = Atomic.fetch_and_add seed_counter 0x27d4eb2f in
  let mixed = (raw lxor (raw lsr 15)) * 0x165667b1 in
  let res = mixed lxor (mixed lsr 13) in
  if res = 0 then 1 else res

(** Singly-linked bucket chain ordered from newest binding to oldest shadowed binding. *)
type ('a, 'b) bucketlist =
  | Empty
  | Cons of 'a * 'b ref * ('a, 'b) bucketlist ref

(** Polymorphic mutable hash table record with power-of-two [data] array. *)
type ('a, 'b) t = [ `Hashtbl_t of ('a * 'b) option ] = {
  mutable size : int;
  mutable data : ('a, 'b) bucketlist array;
  mutable seed : int;
  mutable initial_size : int;
}

(** Bucket distribution diagnostics record. *)
type statistics = [ `Hashtbl_statistics of int ] = {
  num_bindings : int;
  num_buckets : int;
  max_bucket_length : int;
  bucket_histogram : int array;
}

(** Rounds [n] up to a power of two in [[16, 1 lsl 29]].
    @param n Requested initial capacity.
    @return Power-of-two bucket count. *)
let power_2_above (n : int) : int =
  let max_buckets = 1 lsl 29 in
  let rec loop (p : int) : int =
    if p >= n || p >= max_buckets then p else loop (p lsl 1)
  in
  loop 16

(** Computes bucket index for [key] inside power-of-two array of length [nbuckets].
    @param seed Table seed.
    @param nbuckets Power-of-two bucket count.
    @param key Lookup key.
    @return Bucket index in [0 .. nbuckets - 1]. *)
let key_index (seed : int) (nbuckets : int) (key : 'a) : int =
  (seeded_hash seed key) land (nbuckets - 1)

(** Creates a fresh hash table with power-of-two bucket array.
    @param random Optional randomization flag.
    @param n Expected binding count.
    @return Fresh empty hash table. *)
let create ?(random : bool option) (n : int) : ('a, 'b) t =
  let use_random =
    match random with
    | Some flag -> flag
    | None -> is_randomized ()
  in
  let s = power_2_above n in
  let tbl_seed = if use_random then fresh_random_seed () else 0 in
  { size = 0; data = Array.make s Empty; seed = tbl_seed; initial_size = s }

(** Clears all bindings while preserving current bucket count.
    @param tbl Target hash table. *)
let clear (tbl : ('a, 'b) t) : unit =
  if tbl.size > 0 then begin
    tbl.size <- 0;
    Array.fill tbl.data 0 (Array.length tbl.data) Empty
  end

(** Clears all bindings and shrinks bucket array to [abs tbl.initial_size].
    @param tbl Target hash table. *)
let reset (tbl : ('a, 'b) t) : unit =
  let init_sz = if tbl.initial_size < 0 then -tbl.initial_size else tbl.initial_size in
  tbl.size <- 0;
  tbl.data <- Array.make init_sz Empty

(** Deep-copies a single bucket chain preserving shadow order.
    @param b Bucket chain head.
    @return Cloned bucket chain. *)
let rec copy_bucket (b : ('a, 'b) bucketlist) : ('a, 'b) bucketlist =
  match b with
  | Empty -> Empty
  | Cons (key, dref, nref) ->
    Cons (key, ref !dref, ref (copy_bucket !nref))

(** Returns an independent copy of [tbl].
    @param tbl Source hash table.
    @return Cloned hash table. *)
let copy (tbl : ('a, 'b) t) : ('a, 'b) t =
  {
    size = tbl.size;
    data = Array.map copy_bucket tbl.data;
    seed = tbl.seed;
    initial_size = tbl.initial_size;
  }

(** Returns total binding count in [tbl].
    @param tbl Source hash table.
    @return Binding count. *)
let length (tbl : ('a, 'b) t) : int =
  tbl.size

(** Re-inserts a bucket chain into [ndata] preserving newest-to-oldest shadow order!
    Traverses to the oldest tail first so prepending reconstructs identical order.
    @param idx_fn Maps a key to its new bucket index.
    @param ndata New bucket array.
    @param b Old bucket chain. *)
let rec reinsert_bucket_ordered
    (idx_fn : 'a -> int)
    (ndata : ('a, 'b) bucketlist array)
    (b : ('a, 'b) bucketlist) : unit =
  match b with
  | Empty -> ()
  | Cons (key, dref, nref) ->
    reinsert_bucket_ordered idx_fn ndata !nref;
    let nidx = idx_fn key in
    Array.unsafe_set ndata nidx (Cons (key, ref !dref, ref (Array.unsafe_get ndata nidx)))

(** Doubles the bucket array of [tbl] while preserving multi-binding shadow order.
    @param idx_fn Parameterized bucket-index calculator [(nbuckets -> key -> idx)].
    @param tbl Target hash table. *)
let resize (idx_fn : int -> 'a -> int) (tbl : ('a, 'b) t) : unit =
  let odata = tbl.data in
  let osize = Array.length odata in
  let nsize = osize lsl 1 in
  if nsize <= (1 lsl 29) && nsize > osize then begin
    let ndata = Array.make nsize Empty in
    let step_idx = idx_fn nsize in
    tbl.data <- ndata;
    for i = 0 to osize - 1 do
      reinsert_bucket_ordered step_idx ndata (Array.unsafe_get odata i)
    done
  end

(** Adds [(key, data)] to [tbl], shadowing prior bindings of [key].
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Bound value. *)
let add (tbl : ('a, 'b) t) (key : 'a) (data : 'b) : unit =
  let nb = Array.length tbl.data in
  let i = key_index tbl.seed nb key in
  let bucket = Cons (key, ref data, ref (Array.unsafe_get tbl.data i)) in
  Array.unsafe_set tbl.data i bucket;
  tbl.size <- tbl.size + 1;
  if tbl.size > nb lsl 1 then
    resize (fun n k -> key_index tbl.seed n k) tbl

(** Removes the newest binding structurally equal to [key] in [tbl].
    @param tbl Target hash table.
    @param key Key to remove once. *)
let remove (tbl : ('a, 'b) t) (key : 'a) : unit =
  let nb = Array.length tbl.data in
  let i = key_index tbl.seed nb key in
  let rec remove_first (prec : ('a, 'b) bucketlist ref option) (curr : ('a, 'b) bucketlist) : unit =
    match curr with
    | Empty -> ()
    | Cons (k, _, nref) ->
      if k = key then begin
        tbl.size <- tbl.size - 1;
        match prec with
        | None -> Array.unsafe_set tbl.data i !nref
        | Some prev_nref -> prev_nref := !nref
      end else
        remove_first (Some nref) !nref
  in
  remove_first None (Array.unsafe_get tbl.data i)

(** Finds the newest binding structurally equal to [key], raising [Not_found] if absent.
    @param tbl Source hash table.
    @param key Lookup key.
    @return Bound value. *)
let find (tbl : ('a, 'b) t) (key : 'a) : 'b =
  let i = key_index tbl.seed (Array.length tbl.data) key in
  let rec loop (b : ('a, 'b) bucketlist) : 'b =
    match b with
    | Empty -> raise Not_found
    | Cons (k, dref, nref) ->
      if k = key then !dref else loop !nref
  in
  loop (Array.unsafe_get tbl.data i)

(** Finds [Some data] for the newest binding of [key], or [None].
    @param tbl Source hash table.
    @param key Lookup key.
    @return Optional bound value. *)
let find_opt (tbl : ('a, 'b) t) (key : 'a) : 'b option =
  let i = key_index tbl.seed (Array.length tbl.data) key in
  let rec loop (b : ('a, 'b) bucketlist) : 'b option =
    match b with
    | Empty -> None
    | Cons (k, dref, nref) ->
      if k = key then Some !dref else loop !nref
  in
  loop (Array.unsafe_get tbl.data i)

(** Returns all values bound to [key] ordered from newest to oldest.
    @param tbl Source hash table.
    @param key Lookup key.
    @return List of bound values. *)
let find_all (tbl : ('a, 'b) t) (key : 'a) : 'b list =
  let rec find_in_bucket (b : ('a, 'b) bucketlist) : 'b list =
    match b with
    | Empty -> []
    | Cons (k, dref, nref) ->
      if k = key then !dref :: find_in_bucket !nref else find_in_bucket !nref
  in
  let i = key_index tbl.seed (Array.length tbl.data) key in
  find_in_bucket (Array.unsafe_get tbl.data i)

(** Replaces the newest binding of [key] in place, returning [true] if found.
    @param key Lookup key.
    @param data Replacement value.
    @param b Bucket chain.
    @return [true] if an existing cell was updated. *)
let rec replace_in_bucket (key : 'a) (data : 'b) (b : ('a, 'b) bucketlist) : bool =
  match b with
  | Empty -> false
  | Cons (k, dref, nref) ->
    if k = key then begin
      dref := data;
      true
    end else
      replace_in_bucket key data !nref

(** Replaces the newest binding of [key] with [data], or inserts a fresh binding.
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Replacement value. *)
let replace (tbl : ('a, 'b) t) (key : 'a) (data : 'b) : unit =
  let nb = Array.length tbl.data in
  let i = key_index tbl.seed nb key in
  let l = Array.unsafe_get tbl.data i in
  if not (replace_in_bucket key data l) then begin
    Array.unsafe_set tbl.data i (Cons (key, ref data, ref l));
    tbl.size <- tbl.size + 1;
    if tbl.size > nb lsl 1 then
      resize (fun n k -> key_index tbl.seed n k) tbl
  end

(** Tests whether [key] has at least one binding in [tbl].
    @param tbl Source hash table.
    @param key Lookup key.
    @return [true] if bound. *)
let mem (tbl : ('a, 'b) t) (key : 'a) : bool =
  let i = key_index tbl.seed (Array.length tbl.data) key in
  let rec loop (b : ('a, 'b) bucketlist) : bool =
    match b with
    | Empty -> false
    | Cons (k, _, nref) ->
      if k = key then true else loop !nref
  in
  loop (Array.unsafe_get tbl.data i)

(** Iterates [f key data] across all buckets and shadow chains.
    @param f Binding callback.
    @param tbl Source hash table. *)
let iter (f : 'a -> 'b -> unit) (tbl : ('a, 'b) t) : unit =
  let rec do_bucket (b : ('a, 'b) bucketlist) : unit =
    match b with
    | Empty -> ()
    | Cons (key, dref, nref) ->
      f key !dref;
      do_bucket !nref
  in
  let d = tbl.data in
  for i = 0 to Array.length d - 1 do
    do_bucket (Array.unsafe_get d i)
  done

(** Filters and updates bindings in place across [tbl].
    @param f In-place partial transformer.
    @param tbl Target hash table. *)
let filter_map_inplace (f : 'a -> 'b -> 'b option) (tbl : ('a, 'b) t) : unit =
  let d = tbl.data in
  for i = 0 to Array.length d - 1 do
    let rec filter_bucket
        (prec : ('a, 'b) bucketlist ref option)
        (curr : ('a, 'b) bucketlist) : unit =
      match curr with
      | Empty ->
        (match prec with
         | None -> Array.unsafe_set d i Empty
         | Some pnref -> pnref := Empty)
      | Cons (key, dref, nref) as cell ->
        let next = !nref in
        match f key !dref with
        | None ->
          tbl.size <- tbl.size - 1;
          filter_bucket prec next
        | Some new_data ->
          dref := new_data;
          (match prec with
           | None -> Array.unsafe_set d i cell
           | Some pnref -> pnref := cell);
          filter_bucket (Some nref) next
    in
    filter_bucket None (Array.unsafe_get d i)
  done

(** Folds [f key data acc] across all bindings in [tbl].
    @param f Accumulator step.
    @param tbl Source hash table.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold (f : 'a -> 'b -> 'acc -> 'acc) (tbl : ('a, 'b) t) (init : 'acc) : 'acc =
  let rec do_bucket (b : ('a, 'b) bucketlist) (acc : 'acc) : 'acc =
    match b with
    | Empty -> acc
    | Cons (key, dref, nref) -> do_bucket !nref (f key !dref acc)
  in
  let d = tbl.data in
  let accu = ref init in
  for i = 0 to Array.length d - 1 do
    accu := do_bucket (Array.unsafe_get d i) !accu
  done;
  !accu

(** Rebuilds [tbl] into a fresh hash table, optionally toggling seed randomization.
    @param random Optional randomization override.
    @param tbl Source hash table.
    @return Rehashed fresh table preserving shadow order. *)
let rebuild ?(random : bool option) (tbl : ('a, 'b) t) : ('a, 'b) t =
  let use_random =
    match random with
    | Some flag -> flag
    | None -> tbl.seed <> 0 || is_randomized ()
  in
  let nb = Array.length tbl.data in
  let nseed = if use_random then fresh_random_seed () else 0 in
  let ndata = Array.make nb Empty in
  let idx_fn (k : 'a) : int = key_index nseed nb k in
  for i = 0 to nb - 1 do
    reinsert_bucket_ordered idx_fn ndata (Array.unsafe_get tbl.data i)
  done;
  {
    size = tbl.size;
    data = ndata;
    seed = nseed;
    initial_size = tbl.initial_size;
  }

(** Counts the number of cells in bucket chain [b].
    @param acc Running length.
    @param b Bucket chain.
    @return Bucket length. *)
let rec bucket_length (acc : int) (b : ('a, 'b) bucketlist) : int =
  match b with
  | Empty -> acc
  | Cons (_, _, nref) -> bucket_length (acc + 1) !nref

(** Computes {!statistics} over [tbl].
    @param tbl Source hash table.
    @return Bucket histogram statistics. *)
let stats (tbl : ('a, 'b) t) : statistics =
  let d = tbl.data in
  let nb = Array.length d in
  let mbl =
    Array.fold_left
      (fun m b ->
        let l = bucket_length 0 b in
        if l > m then l else m)
      0
      d
  in
  let histo = Array.make (mbl + 1) 0 in
  Array.iter
    (fun b ->
      let l = bucket_length 0 b in
      Array.unsafe_set histo l (Array.unsafe_get histo l + 1))
    d;
  {
    num_bindings = tbl.size;
    num_buckets = nb;
    max_bucket_length = mbl;
    bucket_histogram = histo;
  }

(** Advances bucket cursor [(i, buck)] to the next [(key, data)] binding in [tbl_data]. *)
let rec next_bucket_step
    (tbl_data : ('a, 'b) bucketlist array)
    (nb : int)
    ((i, buck) : int * ('a, 'b) bucketlist) : (('a * 'b) * (int * ('a, 'b) bucketlist)) option =
  match buck with
  | Empty ->
    if i >= nb then
      None
    else
      next_bucket_step tbl_data nb (i + 1, Array.unsafe_get tbl_data i)
  | Cons (key, dref, nref) ->
    Some ((key, !dref), (i, !nref))

(** Produces a lazy sequence of [(key, data)] pairs over [tbl].
    @param tbl Source hash table.
    @return Lazy binding sequence. *)
let to_seq (tbl : ('a, 'b) t) : ('a * 'b) Seq.t =
  let tbl_data = tbl.data in
  let nb = Array.length tbl_data in
  Seq.unfold (next_bucket_step tbl_data nb) (0, Empty)

(** Produces a lazy sequence of keys over [tbl].
    @param tbl Source hash table.
    @return Lazy key sequence. *)
let to_seq_keys (tbl : ('a, 'b) t) : 'a Seq.t =
  let tbl_data = tbl.data in
  let nb = Array.length tbl_data in
  Seq.unfold
    (fun st ->
      match next_bucket_step tbl_data nb st with
      | None -> None
      | Some step ->
        let kv, st' = step in
        let k, _ = kv in
        Some (k, st'))
    (0, Empty)

(** Produces a lazy sequence of values over [tbl].
    @param tbl Source hash table.
    @return Lazy value sequence. *)
let to_seq_values (tbl : ('a, 'b) t) : 'b Seq.t =
  let tbl_data = tbl.data in
  let nb = Array.length tbl_data in
  Seq.unfold
    (fun st ->
      match next_bucket_step tbl_data nb st with
      | None -> None
      | Some step ->
        let kv, st' = step in
        let _, v = kv in
        Some (v, st'))
    (0, Empty)

(** Adds each binding from [s] into [tbl] via {!add}.
    @param tbl Target hash table.
    @param s Source binding sequence. *)
let add_seq (tbl : ('a, 'b) t) (s : ('a * 'b) Seq.t) : unit =
  Seq.iter (fun (k, v) -> add tbl k v) s

(** Inserts each binding from [s] into [tbl] via {!replace}.
    @param tbl Target hash table.
    @param s Source binding sequence. *)
let replace_seq (tbl : ('a, 'b) t) (s : ('a * 'b) Seq.t) : unit =
  Seq.iter (fun (k, v) -> replace tbl k v) s

(** Builds a fresh hash table from [s] via {!replace_seq}.
    @param s Source binding sequence.
    @return Fresh hash table. *)
let of_seq (s : ('a * 'b) Seq.t) : ('a, 'b) t =
  let tbl = create 16 in
  replace_seq tbl s;
  tbl

(** Input signature for {!Make}. *)
module type HashedType = sig
  (** Key type. *)
  type t
  (** Equality predicate. *)
  val equal : t -> t -> bool
  (** Unseeded hash function. *)
  val hash : t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Key type. *)
  type key
  (** Mutable hash table type. *)
  type 'a t
  (** Creates an empty table. *)
  val create : int -> 'a t
  (** Clears all bindings. *)
  val clear : 'a t -> unit
  (** Clears and resets bucket capacity. *)
  val reset : 'a t -> unit
  (** Clones a table. *)
  val copy : 'a t -> 'a t
  (** Adds a binding shadowing prior ones. *)
  val add : 'a t -> key -> 'a -> unit
  (** Removes newest binding for key. *)
  val remove : 'a t -> key -> unit
  (** Finds newest binding or raises [Not_found]. *)
  val find : 'a t -> key -> 'a
  (** Optional lookup. *)
  val find_opt : 'a t -> key -> 'a option
  (** Lists all bindings for key. *)
  val find_all : 'a t -> key -> 'a list
  (** Replaces newest binding or inserts. *)
  val replace : 'a t -> key -> 'a -> unit
  (** Membership test. *)
  val mem : 'a t -> key -> bool
  (** Iterates over bindings. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  (** Filters and maps bindings in place. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit
  (** Folds over bindings. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  (** Returns binding count. *)
  val length : 'a t -> int
  (** Computes bucket histogram statistics. *)
  val stats : 'a t -> statistics
  (** Lazy sequence of bindings. *)
  val to_seq : 'a t -> (key * 'a) Seq.t
  (** Lazy sequence of keys. *)
  val to_seq_keys : 'a t -> key Seq.t
  (** Lazy sequence of values. *)
  val to_seq_values : 'a t -> 'a Seq.t
  (** Adds bindings from a sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Replaces bindings from a sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Builds a table from a sequence. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Input signature for {!MakeSeeded}. *)
module type SeededHashedType = sig
  (** Key type. *)
  type t
  (** Equality predicate. *)
  val equal : t -> t -> bool
  (** Seeded hash function. *)
  val seeded_hash : int -> t -> int
end

(** Output signature of {!MakeSeeded}. *)
module type SeededS = sig
  (** Key type. *)
  type key
  (** Mutable seeded hash table type. *)
  type 'a t
  (** Creates an empty table with optional randomization. *)
  val create : ?random:bool -> int -> 'a t
  (** Clears all bindings. *)
  val clear : 'a t -> unit
  (** Clears and resets bucket capacity. *)
  val reset : 'a t -> unit
  (** Clones a table. *)
  val copy : 'a t -> 'a t
  (** Adds a binding shadowing prior ones. *)
  val add : 'a t -> key -> 'a -> unit
  (** Removes newest binding for key. *)
  val remove : 'a t -> key -> unit
  (** Finds newest binding or raises [Not_found]. *)
  val find : 'a t -> key -> 'a
  (** Optional lookup. *)
  val find_opt : 'a t -> key -> 'a option
  (** Lists all bindings for key. *)
  val find_all : 'a t -> key -> 'a list
  (** Replaces newest binding or inserts. *)
  val replace : 'a t -> key -> 'a -> unit
  (** Membership test. *)
  val mem : 'a t -> key -> bool
  (** Iterates over bindings. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  (** Filters and maps bindings in place. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit
  (** Folds over bindings. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  (** Returns binding count. *)
  val length : 'a t -> int
  (** Computes bucket histogram statistics. *)
  val stats : 'a t -> statistics
  (** Lazy sequence of bindings. *)
  val to_seq : 'a t -> (key * 'a) Seq.t
  (** Lazy sequence of keys. *)
  val to_seq_keys : 'a t -> key Seq.t
  (** Lazy sequence of values. *)
  val to_seq_values : 'a t -> 'a Seq.t
  (** Adds bindings from a sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Replaces bindings from a sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Builds a table from a sequence. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a seeded monomorphic-key hash table over [H]. *)
module MakeSeeded (H : SeededHashedType) = struct
  (** Internal implementation backed by polymorphic [(H.t, 'a) t]. *)
  module Impl = struct
  (** Key type alias. *)
  type key = H.t

  (** Internal monomorphic-key hash table record decoupled from top-level [Hashtbl.t]. *)
  type 'a t = {
    mutable m_size : int;
    mutable m_data : (key, 'a) bucketlist array;
    m_seed : int;
    m_init : int;
  }

  (** Bucket index using [H.seeded_hash]. *)
  let kindex (seed : int) (nbuckets : int) (k : key) : int =
    (H.seeded_hash seed k) land (nbuckets - 1)

  (** Doubles [tbl.m_data] preserving multi-binding shadow order. *)
  let m_resize (tbl : 'a t) : unit =
    let odata = tbl.m_data in
    let osize = Array.length odata in
    let nsize = osize lsl 1 in
    if nsize <= (1 lsl 29) && nsize > osize then begin
      let ndata = Array.make nsize Empty in
      let step_idx = kindex tbl.m_seed nsize in
      tbl.m_data <- ndata;
      for i = 0 to osize - 1 do
        reinsert_bucket_ordered step_idx ndata (Array.unsafe_get odata i)
      done
    end

  (** Creates an empty table sized for [n] bindings. *)
  let create ?(random : bool option) (n : int) : 'a t =
    let use_random =
      match random with
      | Some flag -> flag
      | None -> is_randomized ()
    in
    let s = power_2_above n in
    let tbl_seed = if use_random then fresh_random_seed () else 0 in
    { m_size = 0; m_data = Array.make s Empty; m_seed = tbl_seed; m_init = s }

  (** Clears all bindings while keeping capacity. *)
  let clear (tbl : 'a t) : unit =
    if tbl.m_size > 0 then begin
      tbl.m_size <- 0;
      Array.fill tbl.m_data 0 (Array.length tbl.m_data) Empty
    end

  (** Clears all bindings and resets bucket array size. *)
  let reset (tbl : 'a t) : unit =
    tbl.m_size <- 0;
    tbl.m_data <- Array.make tbl.m_init Empty

  (** Clones [tbl]. *)
  let copy (tbl : 'a t) : 'a t =
    {
      m_size = tbl.m_size;
      m_data = Array.map copy_bucket tbl.m_data;
      m_seed = tbl.m_seed;
      m_init = tbl.m_init;
    }

  (** Adds [(key, data)] shadowing prior bindings of [key]. *)
  let add (tbl : 'a t) (key : key) (data : 'a) : unit =
    let nb = Array.length tbl.m_data in
    let i = kindex tbl.m_seed nb key in
    Array.unsafe_set tbl.m_data i (Cons (key, ref data, ref (Array.unsafe_get tbl.m_data i)));
    tbl.m_size <- tbl.m_size + 1;
    if tbl.m_size > nb lsl 1 then m_resize tbl

  (** Removes the newest binding matching [H.equal _ key]. *)
  let remove (tbl : 'a t) (key : key) : unit =
    let nb = Array.length tbl.m_data in
    let i = kindex tbl.m_seed nb key in
    let rec remove_first (prec : (key, 'a) bucketlist ref option) (curr : (key, 'a) bucketlist) : unit =
      match curr with
      | Empty -> ()
      | Cons (k, _, nref) ->
        if H.equal k key then begin
          tbl.m_size <- tbl.m_size - 1;
          match prec with
          | None -> Array.unsafe_set tbl.m_data i !nref
          | Some prev_nref -> prev_nref := !nref
        end else
          remove_first (Some nref) !nref
    in
    remove_first None (Array.unsafe_get tbl.m_data i)

  (** Returns the newest value bound to [key], raising [Not_found] if absent. *)
  let find (tbl : 'a t) (key : key) : 'a =
    let i = kindex tbl.m_seed (Array.length tbl.m_data) key in
    let rec loop (b : (key, 'a) bucketlist) : 'a =
      match b with
      | Empty -> raise Not_found
      | Cons (k, dref, nref) ->
        if H.equal k key then !dref else loop !nref
    in
    loop (Array.unsafe_get tbl.m_data i)

  (** Returns [Some v] for the newest binding of [key], or [None]. *)
  let find_opt (tbl : 'a t) (key : key) : 'a option =
    let i = kindex tbl.m_seed (Array.length tbl.m_data) key in
    let rec loop (b : (key, 'a) bucketlist) : 'a option =
      match b with
      | Empty -> None
      | Cons (k, dref, nref) ->
        if H.equal k key then Some !dref else loop !nref
    in
    loop (Array.unsafe_get tbl.m_data i)

  (** Returns all values bound to [key] from newest to oldest. *)
  let find_all (tbl : 'a t) (key : key) : 'a list =
    let rec find_in_bucket (b : (key, 'a) bucketlist) : 'a list =
      match b with
      | Empty -> []
      | Cons (k, dref, nref) ->
        if H.equal k key then !dref :: find_in_bucket !nref else find_in_bucket !nref
    in
    let i = kindex tbl.m_seed (Array.length tbl.m_data) key in
    find_in_bucket (Array.unsafe_get tbl.m_data i)

  (** Updates newest matching cell in [b] in place. *)
  let rec replace_custom (key : key) (data : 'a) (b : (key, 'a) bucketlist) : bool =
    match b with
    | Empty -> false
    | Cons (k, dref, nref) ->
      if H.equal k key then begin
        dref := data;
        true
      end else
        replace_custom key data !nref

  (** Replaces newest binding of [key] or inserts [(key, data)]. *)
  let replace (tbl : 'a t) (key : key) (data : 'a) : unit =
    let nb = Array.length tbl.m_data in
    let i = kindex tbl.m_seed nb key in
    let l = Array.unsafe_get tbl.m_data i in
    if not (replace_custom key data l) then begin
      Array.unsafe_set tbl.m_data i (Cons (key, ref data, ref l));
      tbl.m_size <- tbl.m_size + 1;
      if tbl.m_size > nb lsl 1 then m_resize tbl
    end

  (** Tests whether [key] is bound in [tbl]. *)
  let mem (tbl : 'a t) (key : key) : bool =
    let i = kindex tbl.m_seed (Array.length tbl.m_data) key in
    let rec loop (b : (key, 'a) bucketlist) : bool =
      match b with
      | Empty -> false
      | Cons (k, _, nref) ->
        if H.equal k key then true else loop !nref
    in
    loop (Array.unsafe_get tbl.m_data i)

  (** Iterates [f] over all bindings in [tbl]. *)
  let iter (f : key -> 'a -> unit) (tbl : 'a t) : unit =
    let rec do_bucket (b : (key, 'a) bucketlist) : unit =
      match b with
      | Empty -> ()
      | Cons (k, dref, nref) ->
        f k !dref;
        do_bucket !nref
    in
    let d = tbl.m_data in
    for i = 0 to Array.length d - 1 do
      do_bucket (Array.unsafe_get d i)
    done

  (** Filters/maps bindings in [tbl] in place. *)
  let filter_map_inplace (f : key -> 'a -> 'a option) (tbl : 'a t) : unit =
    let d = tbl.m_data in
    for i = 0 to Array.length d - 1 do
      let rec filter_bucket
          (prec : (key, 'a) bucketlist ref option)
          (curr : (key, 'a) bucketlist) : unit =
        match curr with
        | Empty ->
          (match prec with
           | None -> Array.unsafe_set d i Empty
           | Some pnref -> pnref := Empty)
        | Cons (k, dref, nref) as cell ->
          let next = !nref in
          match f k !dref with
          | None ->
            tbl.m_size <- tbl.m_size - 1;
            filter_bucket prec next
          | Some new_data ->
            dref := new_data;
            (match prec with
             | None -> Array.unsafe_set d i cell
             | Some pnref -> pnref := cell);
            filter_bucket (Some nref) next
      in
      filter_bucket None (Array.unsafe_get d i)
    done

  (** Folds [f] across all bindings in [tbl]. *)
  let fold (f : key -> 'a -> 'acc -> 'acc) (tbl : 'a t) (init : 'acc) : 'acc =
    let rec do_bucket (b : (key, 'a) bucketlist) (acc : 'acc) : 'acc =
      match b with
      | Empty -> acc
      | Cons (k, dref, nref) -> do_bucket !nref (f k !dref acc)
    in
    let d = tbl.m_data in
    let accu = ref init in
    for i = 0 to Array.length d - 1 do
      accu := do_bucket (Array.unsafe_get d i) !accu
    done;
    !accu

  (** Returns total binding count in [tbl]. *)
  let length (tbl : 'a t) : int = tbl.m_size

  (** Returns bucket diagnostics for [tbl]. *)
  let stats (tbl : 'a t) : statistics =
    let d = tbl.m_data in
    let nb = Array.length d in
    let mbl =
      Array.fold_left
        (fun m b ->
          let l = bucket_length 0 b in
          if l > m then l else m)
        0
        d
    in
    let histo = Array.make (mbl + 1) 0 in
    Array.iter
      (fun b ->
        let l = bucket_length 0 b in
        Array.unsafe_set histo l (Array.unsafe_get histo l + 1))
      d;
    {
      num_bindings = tbl.m_size;
      num_buckets = nb;
      max_bucket_length = mbl;
      bucket_histogram = histo;
    }

  (** Returns a lazy sequence of bindings in [tbl]. *)
  let to_seq (tbl : 'a t) : (key * 'a) Seq.t =
    let d = tbl.m_data in
    Seq.unfold (next_bucket_step d (Array.length d)) (0, Empty)

  (** Returns a lazy sequence of keys in [tbl]. *)
  let to_seq_keys (tbl : 'a t) : key Seq.t =
    let d = tbl.m_data in
    let nb = Array.length d in
    Seq.unfold
      (fun st ->
        match next_bucket_step d nb st with
        | None -> None
        | Some step ->
          let kv, st' = step in
          let k, _ = kv in
          Some (k, st'))
      (0, Empty)

  (** Returns a lazy sequence of values in [tbl]. *)
  let to_seq_values (tbl : 'a t) : 'a Seq.t =
    let d = tbl.m_data in
    let nb = Array.length d in
    Seq.unfold
      (fun st ->
        match next_bucket_step d nb st with
        | None -> None
        | Some step ->
          let kv, st' = step in
          let _, v = kv in
          Some (v, st'))
      (0, Empty)

  (** Adds each binding from [s] into [tbl].
      @param tbl Target table.
      @param s Source binding sequence. *)
  let add_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit =
    Seq.iter (fun (k, v) -> add tbl k v) s

  (** Replaces each binding from [s] in [tbl].
      @param tbl Target table.
      @param s Source binding sequence. *)
  let replace_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit =
    Seq.iter (fun (k, v) -> replace tbl k v) s

  (** Creates a fresh table populated from [s].
      @param s Source binding sequence.
      @return Fresh table. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t =
    let tbl = create 16 in
    replace_seq tbl s;
    tbl
  end

  (** Key type alias. *)
  type key = H.t

  (** Exported monomorphic-key table handle matching [hashtbl.mli]. *)
  type 'a t = [ `Hashtbl_mono_t of 'a option ]

  (** Zero-cost projection from internal table to {!t}. *)
  external of_impl : 'a Impl.t -> 'a t = "%identity"

  (** Zero-cost projection from {!t} to internal table. *)
  external to_impl : 'a t -> 'a Impl.t = "%identity"

  (** Creates an empty table sized for [n] bindings. *)
  let create ?(random : bool option) (n : int) : 'a t = of_impl (Impl.create ?random n)

  (** Clears all bindings while keeping capacity. *)
  let clear (tbl : 'a t) : unit = Impl.clear (to_impl tbl)

  (** Clears all bindings and resets bucket array size. *)
  let reset (tbl : 'a t) : unit = Impl.reset (to_impl tbl)

  (** Clones [tbl]. *)
  let copy (tbl : 'a t) : 'a t = of_impl (Impl.copy (to_impl tbl))

  (** Adds [(k, v)] shadowing prior bindings of [k]. *)
  let add (tbl : 'a t) (k : key) (v : 'a) : unit = Impl.add (to_impl tbl) k v

  (** Removes the newest binding matching [k]. *)
  let remove (tbl : 'a t) (k : key) : unit = Impl.remove (to_impl tbl) k

  (** Finds the newest value bound to [k] or raises [Not_found]. *)
  let find (tbl : 'a t) (k : key) : 'a = Impl.find (to_impl tbl) k

  (** Finds [Some v] for the newest binding of [k], or [None]. *)
  let find_opt (tbl : 'a t) (k : key) : 'a option = Impl.find_opt (to_impl tbl) k

  (** Lists all values bound to [k] from newest to oldest. *)
  let find_all (tbl : 'a t) (k : key) : 'a list = Impl.find_all (to_impl tbl) k

  (** Replaces the newest binding of [k] or inserts [(k, v)]. *)
  let replace (tbl : 'a t) (k : key) (v : 'a) : unit = Impl.replace (to_impl tbl) k v

  (** Tests whether [k] is bound in [tbl]. *)
  let mem (tbl : 'a t) (k : key) : bool = Impl.mem (to_impl tbl) k

  (** Iterates [f] over all bindings in [tbl]. *)
  let iter (f : key -> 'a -> unit) (tbl : 'a t) : unit = Impl.iter f (to_impl tbl)

  (** Filters and maps bindings in place. *)
  let filter_map_inplace (f : key -> 'a -> 'a option) (tbl : 'a t) : unit =
    Impl.filter_map_inplace f (to_impl tbl)

  (** Folds [f] over all bindings in [tbl]. *)
  let fold (f : key -> 'a -> 'acc -> 'acc) (tbl : 'a t) (init : 'acc) : 'acc =
    Impl.fold f (to_impl tbl) init

  (** Returns total binding count in [tbl]. *)
  let length (tbl : 'a t) : int = Impl.length (to_impl tbl)

  (** Returns bucket diagnostics for [tbl]. *)
  let stats (tbl : 'a t) : statistics = Impl.stats (to_impl tbl)

  (** Returns a lazy sequence of bindings in [tbl]. *)
  let to_seq (tbl : 'a t) : (key * 'a) Seq.t = Impl.to_seq (to_impl tbl)

  (** Returns a lazy sequence of keys in [tbl]. *)
  let to_seq_keys (tbl : 'a t) : key Seq.t = Impl.to_seq_keys (to_impl tbl)

  (** Returns a lazy sequence of values in [tbl]. *)
  let to_seq_values (tbl : 'a t) : 'a Seq.t = Impl.to_seq_values (to_impl tbl)

  (** Adds each binding from [s] into [tbl]. *)
  let add_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit = Impl.add_seq (to_impl tbl) s

  (** Replaces each binding from [s] in [tbl]. *)
  let replace_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit = Impl.replace_seq (to_impl tbl) s

  (** Creates a fresh table populated from [s]. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t = of_impl (Impl.of_seq s)
end

(** Functor building an unseeded monomorphic-key hash table over [H]. *)
module Make (H : HashedType) = struct
  (** Seeded adapter forwarding equality and ignoring the per-table seed. *)
  module SeededH = struct
    (** Key type forwarded from [H]. *)
    type t = H.t
    (** Equality forwarded from [H]. *)
    let equal = H.equal
    (** Seed-ignoring hash adapter delegating to [H.hash]. *)
    let seeded_hash (_seed : int) (x : t) : int = H.hash x
  end

  (** Underlying unseeded instantiation of {!MakeSeeded}. *)
  module Base = MakeSeeded (SeededH)

  (** Key type alias. *)
  type key = Base.key

  (** Exported table type alias. *)
  type 'a t = 'a Base.t

  (** Creates an unseeded table sized for [n] bindings.
      @param n Initial capacity hint.
      @return Fresh table. *)
  let create (n : int) : 'a t = Base.create ?random:(Some false) n

  (** Clears all bindings while keeping capacity. *)
  let clear : 'a t -> unit = Base.clear

  (** Clears all bindings and resets bucket array size. *)
  let reset : 'a t -> unit = Base.reset

  (** Clones a table. *)
  let copy : 'a t -> 'a t = Base.copy

  (** Adds a binding shadowing any prior binding of the key. *)
  let add : 'a t -> key -> 'a -> unit = Base.add

  (** Removes the newest binding of a key. *)
  let remove : 'a t -> key -> unit = Base.remove

  (** Finds the newest binding of a key, raising [Not_found] if unbound. *)
  let find : 'a t -> key -> 'a = Base.find

  (** Finds [Some v] for the newest binding of a key, or [None]. *)
  let find_opt : 'a t -> key -> 'a option = Base.find_opt

  (** Returns all bindings of a key from newest to oldest. *)
  let find_all : 'a t -> key -> 'a list = Base.find_all

  (** Replaces the newest binding of a key or inserts a new one. *)
  let replace : 'a t -> key -> 'a -> unit = Base.replace

  (** Tests whether a key is bound. *)
  let mem : 'a t -> key -> bool = Base.mem

  (** Iterates across all bindings. *)
  let iter : (key -> 'a -> unit) -> 'a t -> unit = Base.iter

  (** Filters and maps bindings in place. *)
  let filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit = Base.filter_map_inplace

  (** Folds across all bindings. *)
  let fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc = Base.fold

  (** Returns total binding count. *)
  let length : 'a t -> int = Base.length

  (** Returns bucket histogram diagnostics. *)
  let stats : 'a t -> statistics = Base.stats

  (** Returns a lazy sequence of bindings. *)
  let to_seq : 'a t -> (key * 'a) Seq.t = Base.to_seq

  (** Returns a lazy sequence of keys. *)
  let to_seq_keys : 'a t -> key Seq.t = Base.to_seq_keys

  (** Returns a lazy sequence of values. *)
  let to_seq_values : 'a t -> 'a Seq.t = Base.to_seq_values

  (** Adds bindings from a lazy sequence. *)
  let add_seq : 'a t -> (key * 'a) Seq.t -> unit = Base.add_seq

  (** Replaces bindings from a lazy sequence. *)
  let replace_seq : 'a t -> (key * 'a) Seq.t -> unit = Base.replace_seq

  (** Builds a fresh table from a lazy sequence. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t =
    let tbl = create 16 in
    replace_seq tbl s;
    tbl
end
