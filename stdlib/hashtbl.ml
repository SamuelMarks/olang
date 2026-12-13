(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Hashtbl] — power-of-two
    chained hash tables with single-block inline-record buckets, [caml_hash]
    seeded hashing, zero-allocation in-place resize relinking, multi-binding
    shadow preservation, and [Make] / [MakeSeeded] functors. *)

(** Seeded Murmur3/Sip-style runtime structural hash primitive.
    @param meaningful Maximum meaningful nodes to mix.
    @param total Maximum total nodes to visit.
    @param seed Integer hash seed.
    @param x Value to hash.
    @return Non-negative hash integer. *)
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

(** Domain-safe runtime control primitive for default [Hashtbl] randomization ([0], [1], [2]). *)
external raw_hashtbl_ctl : int -> int = "caml_hashtbl_ctl"

(** Allocates an OCaml array of length [n] initialized with [init] without pulling in [Array]. *)
external make_vect : int -> 'a -> 'a array = "caml_make_vect"

(** Tail-recursively reverses [xs] onto [acc] without pulling in [List].
    @param acc Reversed prefix accumulated so far.
    @param xs Remaining input list.
    @return Reversed list. *)
let rec rev_list_into (acc : 'a list) (xs : 'a list) : 'a list =
  match xs with
  | [] -> acc
  | hd :: tl -> (rev_list_into [@tailcall]) (hd :: acc) tl

(** Fills every slot of [arr] with [v] in place without pulling in [Array].
    @param arr Target mutable array.
    @param v Fill value. *)
let fill_all (arr : 'a array) (v : 'a) : unit =
  for i = 0 to Array.length arr - 1 do
    Array.unsafe_set arr i v
  done

(** Maps [f] over [arr] into a fresh array without pulling in [Array].
    @param f Element mapper.
    @param arr Source array.
    @return Mapped array of equal length. *)
let map_array (f : 'a -> 'b) (arr : 'a array) : 'b array =
  let n = Array.length arr in
  if n = 0 then
    [||]
  else begin
    let r = make_vect n (f (Array.unsafe_get arr 0)) in
    for i = 1 to n - 1 do
      Array.unsafe_set r i (f (Array.unsafe_get arr i))
    done;
    r
  end

(** Enables default hash-table randomization across all domains. *)
let randomize () : unit =
  let _ = raw_hashtbl_ctl 0 in
  ()

(** Queries whether default hash-table randomization is enabled.
    @return [true] if enabled. *)
let is_randomized () : bool =
  raw_hashtbl_ctl 1 <> 0

(** Mixes the next atomic SplitMix step to derive a fresh per-table seed.
    @return Fresh non-zero mixed integer seed. *)
let fresh_random_seed () : int =
  raw_hashtbl_ctl 2

(** Singly-linked bucket chain ordered from newest binding to oldest shadowed binding. *)
type ('a, 'b) bucketlist =
  | Empty (** Empty bucket chain sentinel. *)
  | Cons of {
      mutable key : 'a; (** Entry lookup key. *)
      mutable data : 'b; (** Associated entry value. *)
      mutable next : ('a, 'b) bucketlist; (** Tail link to older colliding or shadowed entries. *)
    } (** Single-block mutable bucket cell storing key, value, and tail pointer inline. *)

(** Polymorphic mutable hash table record with power-of-two [data] array. *)
type ('a, 'b) t = [ `Hashtbl_t of ('a * 'b) option ] = {
  mutable size : int; (** Total active and shadowed binding count. *)
  mutable data : ('a, 'b) bucketlist array; (** Power-of-two array of bucket chains. *)
  mutable seed : int; (** Per-table integer hash seed ([0] when unrandomized). *)
  mutable initial_size : int; (** Initial power-of-two bucket count for {!reset}. *)
}

(** Bucket distribution diagnostics record. *)
type statistics = [ `Hashtbl_statistics of int ] = {
  num_bindings : int; (** Total bindings currently stored. *)
  num_buckets : int; (** Length of the underlying bucket array. *)
  max_bucket_length : int; (** Length of the longest collision chain. *)
  bucket_histogram : int array; (** Histogram where index [k] counts buckets of length [k]. *)
}

(** Recursive helper rounding [p] up to a power of two at least [n].
    @param max_buckets Maximum bucket array length ([1 lsl 29]).
    @param n Target lower bound.
    @param p Current power-of-two candidate.
    @return Smallest power-of-two in [[16, max_buckets]] at least [n] (or [max_buckets]). *)
let rec power_2_loop (max_buckets : int) (n : int) (p : int) : int =
  if p >= n || p >= max_buckets then p else (power_2_loop [@tailcall]) max_buckets n (p lsl 1)

(** Rounds [n] up to a power of two in [[16, 1 lsl 29]].
    @param n Requested initial capacity.
    @return Power-of-two bucket count. *)
let power_2_above (n : int) : int =
  power_2_loop (1 lsl 29) n 16

(** Computes bucket index for [key] inside a power-of-two array of length [nbuckets].
    @param seed Table seed.
    @param nbuckets Power-of-two bucket count.
    @param key Lookup key.
    @return Bucket index in [0 .. nbuckets - 1]. *)
let key_index (seed : int) (nbuckets : int) (key : 'a) : int =
  (seeded_hash seed key) land (nbuckets - 1)

(** Creates a fresh hash table with a power-of-two bucket array.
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
  { size = 0; data = make_vect s Empty; seed = tbl_seed; initial_size = s }

(** Clears all bindings while preserving current bucket count.
    @param tbl Target hash table. *)
let clear (tbl : ('a, 'b) t) : unit =
  if tbl.size > 0 then begin
    tbl.size <- 0;
    fill_all tbl.data Empty
  end

(** Clears all bindings and shrinks bucket array to [abs tbl.initial_size].
    @param tbl Target hash table. *)
let reset (tbl : ('a, 'b) t) : unit =
  let init_sz = if tbl.initial_size < 0 then -tbl.initial_size else tbl.initial_size in
  tbl.size <- 0;
  tbl.data <- make_vect init_sz Empty

(** Tail-recursively clones remaining cells from [src] onto [dst] in place.
    @param dst Newly allocated predecessor [Cons] cell.
    @param src Remaining source bucket chain. *)
let rec copy_bucket_into (dst : ('a, 'b) bucketlist) (src : ('a, 'b) bucketlist) : unit =
  match src with
  | Empty -> ()
  | Cons { key; data; next } ->
    let cell = Cons { key; data; next = Empty } in
    (match dst with
     | Empty -> ()
     | Cons dst_cell -> dst_cell.next <- cell);
    (copy_bucket_into [@tailcall]) cell next

(** Deep-copies a single bucket chain preserving newest-to-oldest shadow order
    without allocating intermediate [ref] cells.
    @param b Bucket chain head.
    @return Cloned bucket chain with independent mutable cells. *)
let copy_bucket (b : ('a, 'b) bucketlist) : ('a, 'b) bucketlist =
  match b with
  | Empty -> Empty
  | Cons { key; data; next } ->
    let head = Cons { key; data; next = Empty } in
    copy_bucket_into head next;
    head

(** Returns an independent copy of [tbl] preserving bucket chains and shadow order.
    @param tbl Source hash table.
    @return Cloned hash table. *)
let copy (tbl : ('a, 'b) t) : ('a, 'b) t =
  {
    size = tbl.size;
    data = map_array copy_bucket tbl.data;
    seed = tbl.seed;
    initial_size = tbl.initial_size;
  }

(** Returns total binding count in [tbl].
    @param tbl Source hash table.
    @return Binding count. *)
let length (tbl : ('a, 'b) t) : int =
  tbl.size

(** Reverses a [bucketlist] chain in place with zero heap allocations.
    @param acc Reversed prefix accumulated so far.
    @param curr Remaining forward chain.
    @return Oldest-to-newest reversed chain head. *)
let rec rev_bucket_inplace
    (acc : ('a, 'b) bucketlist)
    (curr : ('a, 'b) bucketlist) : ('a, 'b) bucketlist =
  match curr with
  | Empty -> acc
  | Cons cell ->
    let next = cell.next in
    cell.next <- acc;
    (rev_bucket_inplace [@tailcall]) curr next

(** Prepends an oldest-to-newest chain into [ndata] in place so each target
    bucket ends up in exact newest-to-oldest shadow order with zero allocations.
    @param seed Table hash seed.
    @param nsize Power-of-two length of [ndata].
    @param ndata Destination bucket array.
    @param curr Oldest-to-newest chain head. *)
let rec relink_reversed_bucket
    (seed : int)
    (nsize : int)
    (ndata : ('a, 'b) bucketlist array)
    (curr : ('a, 'b) bucketlist) : unit =
  match curr with
  | Empty -> ()
  | Cons cell ->
    let next = cell.next in
    let nidx = key_index seed nsize cell.key in
    cell.next <- Array.unsafe_get ndata nidx;
    Array.unsafe_set ndata nidx curr;
    (relink_reversed_bucket [@tailcall]) seed nsize ndata next

(** Relinks an existing bucket chain [b] into [ndata] in place with zero fresh
    [Cons] allocations while preserving exact newest-to-oldest shadow order.
    @param seed Table hash seed.
    @param nsize Power-of-two length of [ndata].
    @param ndata New bucket array.
    @param b Old bucket chain (consumed in place). *)
let reinsert_bucket_ordered
    (seed : int)
    (nsize : int)
    (ndata : ('a, 'b) bucketlist array)
    (b : ('a, 'b) bucketlist) : unit =
  match b with
  | Empty -> ()
  | Cons single ->
    if single.next == Empty then begin
      let nidx = key_index seed nsize single.key in
      single.next <- Array.unsafe_get ndata nidx;
      Array.unsafe_set ndata nidx b
    end else begin
      let oldest_first = rev_bucket_inplace Empty b in
      relink_reversed_bucket seed nsize ndata oldest_first
    end

(** Doubles the bucket array of [tbl] in place with zero [Cons] allocations
    while preserving multi-binding shadow order.
    @param tbl Target hash table. *)
let resize (tbl : ('a, 'b) t) : unit =
  let odata = tbl.data in
  let osize = Array.length odata in
  let nsize = osize lsl 1 in
  if nsize <= (1 lsl 29) && nsize > osize then begin
    let ndata = make_vect nsize Empty in
    let seed = tbl.seed in
    tbl.data <- ndata;
    for i = 0 to osize - 1 do
      reinsert_bucket_ordered seed nsize ndata (Array.unsafe_get odata i)
    done
  end

(** Adds [(key, data)] to [tbl] as a single [Cons] block, shadowing prior bindings of [key].
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Bound value. *)
let add (tbl : ('a, 'b) t) (key : 'a) (data : 'b) : unit =
  let d = tbl.data in
  let nb = Array.length d in
  let i = key_index tbl.seed nb key in
  let bucket = Cons { key; data; next = Array.unsafe_get d i } in
  Array.unsafe_set d i bucket;
  let new_size = tbl.size + 1 in
  tbl.size <- new_size;
  if new_size > nb lsl 1 then
    resize tbl

(** Unlinks the first cell after [prev] matching [key] in place without option wrappers.
    @param tbl Target hash table whose [size] is decremented on match.
    @param key Key to remove once.
    @param prev Predecessor [Cons] cell in the chain.
    @param curr Candidate cell ([prev.next]). *)
let rec remove_after
    (tbl : ('a, 'b) t)
    (key : 'a)
    (prev : ('a, 'b) bucketlist)
    (curr : ('a, 'b) bucketlist) : unit =
  match curr with
  | Empty -> ()
  | Cons cell ->
    let next = cell.next in
    if cell.key == key || cell.key = key then begin
      tbl.size <- tbl.size - 1;
      match prev with
      | Empty -> ()
      | Cons prev_cell -> prev_cell.next <- next
    end else
      (remove_after [@tailcall]) tbl key curr next

(** Removes the newest binding equal to [key] in [tbl] by relinking in place.
    @param tbl Target hash table.
    @param key Key to remove once. *)
let remove (tbl : ('a, 'b) t) (key : 'a) : unit =
  let d = tbl.data in
  let i = key_index tbl.seed (Array.length d) key in
  let head = Array.unsafe_get d i in
  match head with
  | Empty -> ()
  | Cons cell ->
    if cell.key == key || cell.key = key then begin
      tbl.size <- tbl.size - 1;
      Array.unsafe_set d i cell.next
    end else
      remove_after tbl key head cell.next

(** Unlinks the first cell after [prev] matching [key] and returns [Some old_data].
    @param tbl Target hash table.
    @param key Key to remove once.
    @param prev Predecessor [Cons] cell in the chain.
    @param curr Candidate cell ([prev.next]).
    @return Previous bound value if removed. *)
let rec find_and_remove_after
    (tbl : ('a, 'b) t)
    (key : 'a)
    (prev : ('a, 'b) bucketlist)
    (curr : ('a, 'b) bucketlist) : 'b option =
  match curr with
  | Empty -> None
  | Cons cell ->
    let next = cell.next in
    if cell.key == key || cell.key = key then begin
      tbl.size <- tbl.size - 1;
      (match prev with
       | Empty -> ()
       | Cons prev_cell -> prev_cell.next <- next);
      Some cell.data
    end else
      (find_and_remove_after [@tailcall]) tbl key curr next

(** Removes the newest binding equal to [key] in [tbl] and returns [Some old_data],
    or returns [None] if [key] was unbound (OCaml 5.5+).
    @param tbl Target hash table.
    @param key Key to remove once.
    @return Previous bound value if present. *)
let find_and_remove (tbl : ('a, 'b) t) (key : 'a) : 'b option =
  let d = tbl.data in
  let i = key_index tbl.seed (Array.length d) key in
  let head = Array.unsafe_get d i in
  match head with
  | Empty -> None
  | Cons cell ->
    if cell.key == key || cell.key = key then begin
      tbl.size <- tbl.size - 1;
      Array.unsafe_set d i cell.next;
      Some cell.data
    end else
      find_and_remove_after tbl key head cell.next

(** Tail-recursive lookup fallback for bucket chains of depth 3 or greater.
    @param key Lookup key.
    @param b Bucket chain tail starting at the 3rd cell.
    @return Bound value for [key]. *)
let rec find_rec (key : 'a) (b : ('a, 'b) bucketlist) : 'b =
  match b with
  | Empty -> raise Not_found
  | Cons { key = k; data; next } ->
    if k == key || k = key then data else (find_rec [@tailcall]) key next

(** Finds the newest binding equal to [key] using unrolled empty/1st/2nd probes
    and physical-equality short-circuiting, raising [Not_found] if absent.
    @param tbl Source hash table.
    @param key Lookup key.
    @return Most recently bound value for [key]. *)
let find (tbl : ('a, 'b) t) (key : 'a) : 'b =
  let d = tbl.data in
  match Array.unsafe_get d (key_index tbl.seed (Array.length d) key) with
  | Empty -> raise Not_found
  | Cons { key = k1; data = d1; next = next1 } ->
    if k1 == key || k1 = key then
      d1
    else (
      match next1 with
      | Empty -> raise Not_found
      | Cons { key = k2; data = d2; next = next2 } ->
        if k2 == key || k2 = key then d2 else find_rec key next2)

(** Tail-recursive optional lookup fallback for bucket chains of depth 3 or greater.
    @param key Lookup key.
    @param b Bucket chain tail starting at the 3rd cell.
    @return [Some data] if found, or [None]. *)
let rec find_opt_rec (key : 'a) (b : ('a, 'b) bucketlist) : 'b option =
  match b with
  | Empty -> None
  | Cons { key = k; data; next } ->
    if k == key || k = key then Some data else (find_opt_rec [@tailcall]) key next

(** Finds [Some data] for the newest binding of [key], or [None] if unbound,
    using unrolled empty/1st/2nd probes and physical-equality short-circuiting.
    @param tbl Source hash table.
    @param key Lookup key.
    @return Optional bound value. *)
let find_opt (tbl : ('a, 'b) t) (key : 'a) : 'b option =
  let d = tbl.data in
  match Array.unsafe_get d (key_index tbl.seed (Array.length d) key) with
  | Empty -> None
  | Cons { key = k1; data = d1; next = next1 } ->
    if k1 == key || k1 = key then
      Some d1
    else (
      match next1 with
      | Empty -> None
      | Cons { key = k2; data = d2; next = next2 } ->
        if k2 == key || k2 = key then Some d2 else find_opt_rec key next2)

(** Tail-recursively accumulates remaining values matching [key] in reverse order.
    @param key Lookup key.
    @param acc Reversed list of matched values.
    @param b Remaining bucket chain.
    @return List of matched values ordered newest-to-oldest. *)
let rec find_all_rev (key : 'a) (acc : 'b list) (b : ('a, 'b) bucketlist) : 'b list =
  match b with
  | Empty -> rev_list_into [] acc
  | Cons { key = k; data; next } ->
    if k == key || k = key then
      (find_all_rev [@tailcall]) key (data :: acc) next
    else
      (find_all_rev [@tailcall]) key acc next

(** Scans [b] for the first binding matching [key], avoiding [List.rev] when 0 or 1 hit occurs.
    @param key Lookup key.
    @param b Bucket chain.
    @return List of bound values ordered newest-to-oldest. *)
let rec find_in_bucket (key : 'a) (b : ('a, 'b) bucketlist) : 'b list =
  match b with
  | Empty -> []
  | Cons { key = k; data; next } ->
    if k == key || k = key then (
      match next with
      | Empty -> [ data ]
      | Cons _ -> find_all_rev key [ data ] next)
    else
      (find_in_bucket [@tailcall]) key next

(** Returns all values bound to [key] ordered from newest to oldest.
    @param tbl Source hash table.
    @param key Lookup key.
    @return List of bound values. *)
let find_all (tbl : ('a, 'b) t) (key : 'a) : 'b list =
  let d = tbl.data in
  let i = key_index tbl.seed (Array.length d) key in
  find_in_bucket key (Array.unsafe_get d i)

(** Replaces the newest binding of [key] in place along [b], returning [true] if found.
    @param key Lookup key.
    @param data Replacement value.
    @param b Bucket chain.
    @return [true] if an existing cell was updated in place. *)
let rec replace_in_bucket (key : 'a) (data : 'b) (b : ('a, 'b) bucketlist) : bool =
  match b with
  | Empty -> false
  | Cons cell ->
    let k = cell.key in
    if k == key || k = key then begin
      if k != key then cell.key <- key;
      cell.data <- data;
      true
    end else
      (replace_in_bucket [@tailcall]) key data cell.next

(** Replaces the newest binding of [key] with [data] in place, or inserts a single [Cons] cell.
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Replacement value. *)
let replace (tbl : ('a, 'b) t) (key : 'a) (data : 'b) : unit =
  let d = tbl.data in
  let nb = Array.length d in
  let i = key_index tbl.seed nb key in
  let l = Array.unsafe_get d i in
  match l with
  | Empty ->
    Array.unsafe_set d i (Cons { key; data; next = Empty });
    let new_size = tbl.size + 1 in
    tbl.size <- new_size;
    if new_size > nb lsl 1 then resize tbl
  | Cons cell ->
    let k1 = cell.key in
    if k1 == key || k1 = key then begin
      if k1 != key then cell.key <- key;
      cell.data <- data
    end else if not (replace_in_bucket key data cell.next) then begin
      Array.unsafe_set d i (Cons { key; data; next = l });
      let new_size = tbl.size + 1 in
      tbl.size <- new_size;
      if new_size > nb lsl 1 then resize tbl
    end

(** Replaces the newest binding of [key] in place along [b], returning [Some old_data] if found.
    @param key Lookup key.
    @param data Replacement value.
    @param b Bucket chain.
    @return Previous bound value if found. *)
let rec find_and_replace_in_bucket
    (key : 'a)
    (data : 'b)
    (b : ('a, 'b) bucketlist) : 'b option =
  match b with
  | Empty -> None
  | Cons cell ->
    let k = cell.key in
    if k == key || k = key then begin
      let old = cell.data in
      if k != key then cell.key <- key;
      cell.data <- data;
      Some old
    end else
      (find_and_replace_in_bucket [@tailcall]) key data cell.next

(** Replaces the newest binding of [key] with [data] and returns [Some old_data],
    or inserts [(key, data)] and returns [None] if [key] was unbound (OCaml 5.5+).
    @param tbl Target hash table.
    @param key Lookup key.
    @param data Replacement value.
    @return Previous bound value if present. *)
let find_and_replace (tbl : ('a, 'b) t) (key : 'a) (data : 'b) : 'b option =
  let d = tbl.data in
  let nb = Array.length d in
  let i = key_index tbl.seed nb key in
  let l = Array.unsafe_get d i in
  match l with
  | Empty ->
    Array.unsafe_set d i (Cons { key; data; next = Empty });
    let new_size = tbl.size + 1 in
    tbl.size <- new_size;
    if new_size > nb lsl 1 then resize tbl;
    None
  | Cons cell ->
    let k1 = cell.key in
    if k1 == key || k1 = key then begin
      let old = cell.data in
      if k1 != key then cell.key <- key;
      cell.data <- data;
      Some old
    end else (
      match find_and_replace_in_bucket key data cell.next with
      | Some _ as prev -> prev
      | None ->
        Array.unsafe_set d i (Cons { key; data; next = l });
        let new_size = tbl.size + 1 in
        tbl.size <- new_size;
        if new_size > nb lsl 1 then resize tbl;
        None)

(** Tail-recursive membership fallback along deeper collision chains.
    @param key Lookup key.
    @param b Remaining bucket chain.
    @return [true] if [key] occurs in [b]. *)
let rec mem_rec (key : 'a) (b : ('a, 'b) bucketlist) : bool =
  match b with
  | Empty -> false
  | Cons { key = k; next; _ } ->
    if k == key || k = key then true else (mem_rec [@tailcall]) key next

(** Tests whether [key] has at least one binding in [tbl].
    @param tbl Source hash table.
    @param key Lookup key.
    @return [true] if bound. *)
let mem (tbl : ('a, 'b) t) (key : 'a) : bool =
  let d = tbl.data in
  match Array.unsafe_get d (key_index tbl.seed (Array.length d) key) with
  | Empty -> false
  | Cons { key = k1; next = next1; _ } ->
    if k1 == key || k1 = key then true else mem_rec key next1

(** Traverses bucket chain [b], reading [next] prior to invoking [f].
    @param f Binding callback.
    @param b Current bucket cell. *)
let rec iter_bucket (f : 'a -> 'b -> unit) (b : ('a, 'b) bucketlist) : unit =
  match b with
  | Empty -> ()
  | Cons { key; data; next } ->
    f key data;
    (iter_bucket [@tailcall]) f next

(** Iterates [f key data] across all buckets and shadow chains.
    @param f Binding callback.
    @param tbl Source hash table. *)
let iter (f : 'a -> 'b -> unit) (tbl : ('a, 'b) t) : unit =
  let d = tbl.data in
  for i = 0 to Array.length d - 1 do
    iter_bucket f (Array.unsafe_get d i)
  done

(** Filters and updates cells of bucket [i] in place without [ref] or [option] allocations.
    @param f In-place partial transformer.
    @param tbl Target hash table.
    @param d Bucket array ([tbl.data]).
    @param i Bucket index in [d].
    @param prec Predecessor [Cons] cell, or [Empty] when [curr] is bucket head.
    @param curr Current cell being inspected. *)
let rec filter_bucket
    (f : 'a -> 'b -> 'b option)
    (tbl : ('a, 'b) t)
    (d : ('a, 'b) bucketlist array)
    (i : int)
    (prec : ('a, 'b) bucketlist)
    (curr : ('a, 'b) bucketlist) : unit =
  match curr with
  | Empty -> ()
  | Cons cell ->
    let next = cell.next in
    (match f cell.key cell.data with
     | None ->
       tbl.size <- tbl.size - 1;
       (match prec with
        | Empty -> Array.unsafe_set d i next
        | Cons prev_cell -> prev_cell.next <- next);
       (filter_bucket [@tailcall]) f tbl d i prec next
     | Some new_data ->
       cell.data <- new_data;
       (filter_bucket [@tailcall]) f tbl d i curr next)

(** Filters and updates bindings in place across [tbl].
    @param f In-place partial transformer.
    @param tbl Target hash table. *)
let filter_map_inplace (f : 'a -> 'b -> 'b option) (tbl : ('a, 'b) t) : unit =
  let d = tbl.data in
  for i = 0 to Array.length d - 1 do
    let head = Array.unsafe_get d i in
    match head with
    | Empty -> ()
    | Cons _ -> filter_bucket f tbl d i Empty head
  done

(** Folds [f] across a single bucket chain [b], reading [next] before calling [f].
    @param f Accumulator step.
    @param b Bucket chain.
    @param acc Running accumulator.
    @return Updated accumulator. *)
let rec fold_bucket
    (f : 'a -> 'b -> 'acc -> 'acc)
    (b : ('a, 'b) bucketlist)
    (acc : 'acc) : 'acc =
  match b with
  | Empty -> acc
  | Cons { key; data; next } ->
    (fold_bucket [@tailcall]) f next (f key data acc)

(** Tail-recursively folds [f] across buckets [i .. nb - 1] without allocating a [ref].
    @param f Accumulator step.
    @param d Bucket array.
    @param nb Total bucket count.
    @param i Current bucket index.
    @param acc Running accumulator.
    @return Final accumulator. *)
let rec fold_buckets
    (f : 'a -> 'b -> 'acc -> 'acc)
    (d : ('a, 'b) bucketlist array)
    (nb : int)
    (i : int)
    (acc : 'acc) : 'acc =
  if i >= nb then
    acc
  else
    let acc' = fold_bucket f (Array.unsafe_get d i) acc in
    (fold_buckets [@tailcall]) f d nb (i + 1) acc'

(** Folds [f key data acc] across all bindings in [tbl].
    @param f Accumulator step.
    @param tbl Source hash table.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold (f : 'a -> 'b -> 'acc -> 'acc) (tbl : ('a, 'b) t) (init : 'acc) : 'acc =
  let d = tbl.data in
  fold_buckets f d (Array.length d) 0 init

(** Rebuilds [tbl] into a fresh hash table without mutating [tbl], optionally
    toggling seed randomization.
    @param random Optional randomization override.
    @param tbl Source hash table.
    @return Rehashed fresh table preserving shadow order. *)
let rebuild ?(random : bool option) (tbl : ('a, 'b) t) : ('a, 'b) t =
  let use_random =
    match random with
    | Some flag -> flag
    | None -> tbl.seed <> 0 || is_randomized ()
  in
  let odata = tbl.data in
  let nb = Array.length odata in
  let nseed = if use_random then fresh_random_seed () else 0 in
  let ndata = make_vect nb Empty in
  for i = 0 to nb - 1 do
    reinsert_bucket_ordered nseed nb ndata (copy_bucket (Array.unsafe_get odata i))
  done;
  {
    size = tbl.size;
    data = ndata;
    seed = nseed;
    initial_size = tbl.initial_size;
  }

(** Counts the number of cells in flat bucket chain [b].
    @param acc Running length.
    @param b Bucket chain.
    @return Bucket length. *)
let rec bucket_length (acc : int) (b : ('a, 'b) bucketlist) : int =
  match b with
  | Empty -> acc
  | Cons { next; _ } -> (bucket_length [@tailcall]) (acc + 1) next

(** Computes the maximum bucket length across [d].
    @param d Bucket array.
    @param nb Bucket count.
    @param i Current index.
    @param max_len Running maximum length.
    @return Maximum chain length in [d]. *)
let rec max_bucket_len_loop
    (d : ('a, 'b) bucketlist array)
    (nb : int)
    (i : int)
    (max_len : int) : int =
  if i >= nb then
    max_len
  else
    let l = bucket_length 0 (Array.unsafe_get d i) in
    let next_max = if l > max_len then l else max_len in
    (max_bucket_len_loop [@tailcall]) d nb (i + 1) next_max

(** Computes {!statistics} over [tbl].
    @param tbl Source hash table.
    @return Bucket histogram statistics. *)
let stats (tbl : ('a, 'b) t) : statistics =
  let d = tbl.data in
  let nb = Array.length d in
  let mbl = max_bucket_len_loop d nb 0 0 in
  let histo = make_vect (mbl + 1) 0 in
  for i = 0 to nb - 1 do
    let l = bucket_length 0 (Array.unsafe_get d i) in
    Array.unsafe_set histo l (Array.unsafe_get histo l + 1)
  done;
  {
    num_bindings = tbl.size;
    num_buckets = nb;
    max_bucket_length = mbl;
    bucket_histogram = histo;
  }

(** Produces a persistent lazy sequence node stream of [(key, data)] pairs over [tbl_data].
    @param tbl_data Snapshot of bucket array.
    @param nb Length of [tbl_data].
    @param idx Next bucket index to inspect when [buck] is exhausted.
    @param buck Active bucket chain.
    @return Persistent lazy sequence. *)
let rec seq_pairs_of_buckets
    (tbl_data : ('a, 'b) bucketlist array)
    (nb : int)
    (idx : int)
    (buck : ('a, 'b) bucketlist) () : ('a * 'b) Seq.node =
  match buck with
  | Cons { key; data; next } ->
    Seq.Cons ((key, data), seq_pairs_of_buckets tbl_data nb idx next)
  | Empty ->
    if idx >= nb then
      Seq.Nil
    else
      seq_pairs_of_buckets tbl_data nb (idx + 1) (Array.unsafe_get tbl_data idx) ()

(** Produces a persistent lazy sequence node stream of keys over [tbl_data].
    @param tbl_data Snapshot of bucket array.
    @param nb Length of [tbl_data].
    @param idx Next bucket index to inspect when [buck] is exhausted.
    @param buck Active bucket chain.
    @return Persistent lazy key sequence. *)
let rec seq_keys_of_buckets
    (tbl_data : ('a, 'b) bucketlist array)
    (nb : int)
    (idx : int)
    (buck : ('a, 'b) bucketlist) () : 'a Seq.node =
  match buck with
  | Cons { key; next; _ } ->
    Seq.Cons (key, seq_keys_of_buckets tbl_data nb idx next)
  | Empty ->
    if idx >= nb then
      Seq.Nil
    else
      seq_keys_of_buckets tbl_data nb (idx + 1) (Array.unsafe_get tbl_data idx) ()

(** Produces a persistent lazy sequence node stream of values over [tbl_data].
    @param tbl_data Snapshot of bucket array.
    @param nb Length of [tbl_data].
    @param idx Next bucket index to inspect when [buck] is exhausted.
    @param buck Active bucket chain.
    @return Persistent lazy value sequence. *)
let rec seq_values_of_buckets
    (tbl_data : ('a, 'b) bucketlist array)
    (nb : int)
    (idx : int)
    (buck : ('a, 'b) bucketlist) () : 'b Seq.node =
  match buck with
  | Cons { data; next; _ } ->
    Seq.Cons (data, seq_values_of_buckets tbl_data nb idx next)
  | Empty ->
    if idx >= nb then
      Seq.Nil
    else
      seq_values_of_buckets tbl_data nb (idx + 1) (Array.unsafe_get tbl_data idx) ()

(** Produces a lazy sequence of [(key, data)] pairs over [tbl].
    @param tbl Source hash table.
    @return Lazy binding sequence. *)
let to_seq (tbl : ('a, 'b) t) : ('a * 'b) Seq.t =
  let tbl_data = tbl.data in
  seq_pairs_of_buckets tbl_data (Array.length tbl_data) 0 Empty

(** Produces a lazy sequence of keys over [tbl].
    @param tbl Source hash table.
    @return Lazy key sequence. *)
let to_seq_keys (tbl : ('a, 'b) t) : 'a Seq.t =
  let tbl_data = tbl.data in
  seq_keys_of_buckets tbl_data (Array.length tbl_data) 0 Empty

(** Produces a lazy sequence of values over [tbl].
    @param tbl Source hash table.
    @return Lazy value sequence. *)
let to_seq_values (tbl : ('a, 'b) t) : 'b Seq.t =
  let tbl_data = tbl.data in
  seq_values_of_buckets tbl_data (Array.length tbl_data) 0 Empty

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
  (** Equality predicate.
      @param k1 First key.
      @param k2 Second key.
      @return [true] iff [k1] and [k2] are equal. *)
  val equal : t -> t -> bool
  (** Unseeded hash function.
      @param k Key to hash.
      @return Non-negative integer hash. *)
  val hash : t -> int
end

(** Output signature of {!Make}. *)
module type S = sig
  (** Key type. *)
  type key
  (** Mutable hash table type. *)
  type 'a t = [ `Hashtbl_mono_t of 'a option ]
  (** Creates an empty table.
      @param n Initial expected binding count.
      @return Fresh empty table. *)
  val create : int -> 'a t
  (** Clears all bindings.
      @param tbl Target table. *)
  val clear : 'a t -> unit
  (** Clears and resets bucket capacity.
      @param tbl Target table. *)
  val reset : 'a t -> unit
  (** Clones a table.
      @param tbl Source table.
      @return Cloned table. *)
  val copy : 'a t -> 'a t
  (** Adds a binding shadowing prior ones.
      @param tbl Target table.
      @param k Key.
      @param v Bound value. *)
  val add : 'a t -> key -> 'a -> unit
  (** Removes newest binding for key.
      @param tbl Target table.
      @param k Key to remove once. *)
  val remove : 'a t -> key -> unit
  (** Removes newest binding for key and returns its previous value.
      @param tbl Target table.
      @param k Key to remove once.
      @return Previous bound value if present. *)
  val find_and_remove : 'a t -> key -> 'a option
  (** Finds newest binding or raises [Not_found].
      @param tbl Source table.
      @param k Lookup key.
      @return Bound value. *)
  val find : 'a t -> key -> 'a
  (** Optional lookup.
      @param tbl Source table.
      @param k Lookup key.
      @return Optional bound value. *)
  val find_opt : 'a t -> key -> 'a option
  (** Lists all bindings for key.
      @param tbl Source table.
      @param k Lookup key.
      @return Newest-to-oldest value list. *)
  val find_all : 'a t -> key -> 'a list
  (** Replaces newest binding or inserts.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value. *)
  val replace : 'a t -> key -> 'a -> unit
  (** Replaces newest binding or inserts, returning any previous bound value.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value.
      @return Previous bound value if present. *)
  val find_and_replace : 'a t -> key -> 'a -> 'a option
  (** Membership test.
      @param tbl Source table.
      @param k Lookup key.
      @return [true] if bound. *)
  val mem : 'a t -> key -> bool
  (** Iterates over bindings.
      @param f Callback.
      @param tbl Source table. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  (** Filters and maps bindings in place.
      @param f Partial value transformer.
      @param tbl Target table. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit
  (** Folds over bindings.
      @param f Accumulator step.
      @param tbl Source table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  (** Returns binding count.
      @param tbl Source table.
      @return Binding count. *)
  val length : 'a t -> int
  (** Computes bucket histogram statistics.
      @param tbl Source table.
      @return Bucket diagnostics. *)
  val stats : 'a t -> statistics
  (** Lazy sequence of bindings.
      @param tbl Source table.
      @return Lazy binding sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t
  (** Lazy sequence of keys.
      @param tbl Source table.
      @return Lazy key sequence. *)
  val to_seq_keys : 'a t -> key Seq.t
  (** Lazy sequence of values.
      @param tbl Source table.
      @return Lazy value sequence. *)
  val to_seq_values : 'a t -> 'a Seq.t
  (** Adds bindings from a sequence.
      @param tbl Target table.
      @param s Source sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Replaces bindings from a sequence.
      @param tbl Target table.
      @param s Source sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Builds a table from a sequence.
      @param s Source sequence.
      @return Fresh table. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Input signature for {!MakeSeeded}. *)
module type SeededHashedType = sig
  (** Key type. *)
  type t
  (** Equality predicate.
      @param k1 First key.
      @param k2 Second key.
      @return [true] iff [k1] and [k2] are equal. *)
  val equal : t -> t -> bool
  (** Seeded hash function.
      @param seed Per-table integer seed.
      @param k Key to hash.
      @return Non-negative integer hash. *)
  val seeded_hash : int -> t -> int
end

(** Output signature of {!MakeSeeded}. *)
module type SeededS = sig
  (** Key type. *)
  type key
  (** Mutable hash table type. *)
  type 'a t = [ `Hashtbl_mono_t of 'a option ]
  (** Creates an empty table with optional randomization.
      @param random Optional randomization flag.
      @param n Initial expected binding count.
      @return Fresh empty table. *)
  val create : ?random:bool -> int -> 'a t
  (** Clears all bindings.
      @param tbl Target table. *)
  val clear : 'a t -> unit
  (** Clears and resets bucket capacity.
      @param tbl Target table. *)
  val reset : 'a t -> unit
  (** Clones a table.
      @param tbl Source table.
      @return Cloned table. *)
  val copy : 'a t -> 'a t
  (** Adds a binding shadowing prior ones.
      @param tbl Target table.
      @param k Key.
      @param v Bound value. *)
  val add : 'a t -> key -> 'a -> unit
  (** Removes newest binding for key.
      @param tbl Target table.
      @param k Key to remove once. *)
  val remove : 'a t -> key -> unit
  (** Removes newest binding for key and returns its previous value.
      @param tbl Target table.
      @param k Key to remove once.
      @return Previous bound value if present. *)
  val find_and_remove : 'a t -> key -> 'a option
  (** Finds newest binding or raises [Not_found].
      @param tbl Source table.
      @param k Lookup key.
      @return Bound value. *)
  val find : 'a t -> key -> 'a
  (** Optional lookup.
      @param tbl Source table.
      @param k Lookup key.
      @return Optional bound value. *)
  val find_opt : 'a t -> key -> 'a option
  (** Lists all bindings for key.
      @param tbl Source table.
      @param k Lookup key.
      @return Newest-to-oldest value list. *)
  val find_all : 'a t -> key -> 'a list
  (** Replaces newest binding or inserts.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value. *)
  val replace : 'a t -> key -> 'a -> unit
  (** Replaces newest binding or inserts, returning any previous bound value.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value.
      @return Previous bound value if present. *)
  val find_and_replace : 'a t -> key -> 'a -> 'a option
  (** Membership test.
      @param tbl Source table.
      @param k Lookup key.
      @return [true] if bound. *)
  val mem : 'a t -> key -> bool
  (** Iterates over bindings.
      @param f Callback.
      @param tbl Source table. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  (** Filters and maps bindings in place.
      @param f Partial value transformer.
      @param tbl Target table. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit
  (** Folds over bindings.
      @param f Accumulator step.
      @param tbl Source table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc
  (** Returns binding count.
      @param tbl Source table.
      @return Binding count. *)
  val length : 'a t -> int
  (** Computes bucket histogram statistics.
      @param tbl Source table.
      @return Bucket diagnostics. *)
  val stats : 'a t -> statistics
  (** Lazy sequence of bindings.
      @param tbl Source table.
      @return Lazy binding sequence. *)
  val to_seq : 'a t -> (key * 'a) Seq.t
  (** Lazy sequence of keys.
      @param tbl Source table.
      @return Lazy key sequence. *)
  val to_seq_keys : 'a t -> key Seq.t
  (** Lazy sequence of values.
      @param tbl Source table.
      @return Lazy value sequence. *)
  val to_seq_values : 'a t -> 'a Seq.t
  (** Adds bindings from a sequence.
      @param tbl Target table.
      @param s Source sequence. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Replaces bindings from a sequence.
      @param tbl Target table.
      @param s Source sequence. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit
  (** Builds a table from a sequence.
      @param s Source sequence.
      @return Fresh table. *)
  val of_seq : (key * 'a) Seq.t -> 'a t
end

(** Functor building a seeded monomorphic-key hash table over [H] using
    1-block inline-record bucket chains. *)
module MakeSeeded (H : SeededHashedType) : SeededS with type key = H.t = struct
  (** Internal implementation specialized over [H.t] and 1-block [bucketlist] cells. *)
  module Impl = struct
    (** Key type alias. *)
    type key = H.t

    (** Singly-linked monomorphic-key bucket chain ordered newest-to-oldest. *)
    type 'a bucketlist =
      | Empty (** Empty monomorphic bucket chain sentinel. *)
      | Cons of {
          mutable key : key; (** Monomorphic entry lookup key. *)
          mutable data : 'a; (** Associated entry value. *)
          mutable next : 'a bucketlist; (** Tail link to older colliding or shadowed entries. *)
        } (** Single-block mutable bucket cell for functorial hash tables. *)

    (** Internal monomorphic-key hash table record decoupled from top-level [Hashtbl.t]. *)
    type 'a t = {
      mutable m_size : int; (** Total active and shadowed binding count. *)
      mutable m_data : 'a bucketlist array; (** Power-of-two array of bucket chains. *)
      m_seed : int; (** Per-table integer seed passed to [H.seeded_hash]. *)
      m_init : int; (** Initial power-of-two bucket count for {!reset}. *)
    }

    (** Computes bucket index for [k] using [H.seeded_hash].
        @param seed Table hash seed.
        @param nbuckets Power-of-two bucket count.
        @param k Lookup key.
        @return Bucket index in [0 .. nbuckets - 1]. *)
    let kindex (seed : int) (nbuckets : int) (k : key) : int =
      (H.seeded_hash seed k) land (nbuckets - 1)

    (** Tail-recursively clones remaining cells from [src] onto [dst] in place.
        @param dst Newly allocated predecessor [Cons] cell.
        @param src Remaining source bucket chain. *)
    let rec m_copy_bucket_into (dst : 'a bucketlist) (src : 'a bucketlist) : unit =
      match src with
      | Empty -> ()
      | Cons { key; data; next } ->
        let cell = Cons { key; data; next = Empty } in
        (match dst with
         | Empty -> ()
         | Cons dst_cell -> dst_cell.next <- cell);
        (m_copy_bucket_into [@tailcall]) cell next

    (** Clones a monomorphic bucket chain preserving newest-to-oldest shadow order.
        @param b Source bucket chain.
        @return Independent cloned bucket chain. *)
    let m_copy_bucket (b : 'a bucketlist) : 'a bucketlist =
      match b with
      | Empty -> Empty
      | Cons { key; data; next } ->
        let head = Cons { key; data; next = Empty } in
        m_copy_bucket_into head next;
        head

    (** Reverses a monomorphic bucket chain in place with zero allocations.
        @param acc Reversed prefix accumulated so far.
        @param curr Remaining forward chain.
        @return Oldest-to-newest chain head. *)
    let rec m_rev_bucket_inplace
        (acc : 'a bucketlist)
        (curr : 'a bucketlist) : 'a bucketlist =
      match curr with
      | Empty -> acc
      | Cons cell ->
        let next = cell.next in
        cell.next <- acc;
        (m_rev_bucket_inplace [@tailcall]) curr next

    (** Prepends an oldest-to-newest chain into [ndata] in place with zero allocations.
        @param seed Table hash seed.
        @param nsize Power-of-two length of [ndata].
        @param ndata Destination bucket array.
        @param curr Oldest-to-newest chain head. *)
    let rec m_relink_reversed_bucket
        (seed : int)
        (nsize : int)
        (ndata : 'a bucketlist array)
        (curr : 'a bucketlist) : unit =
      match curr with
      | Empty -> ()
      | Cons cell ->
        let next = cell.next in
        let nidx = kindex seed nsize cell.key in
        cell.next <- Array.unsafe_get ndata nidx;
        Array.unsafe_set ndata nidx curr;
        (m_relink_reversed_bucket [@tailcall]) seed nsize ndata next

    (** Relinks bucket [b] into [ndata] in place with zero fresh [Cons] allocations.
        @param seed Table hash seed.
        @param nsize Power-of-two length of [ndata].
        @param ndata New bucket array.
        @param b Old bucket chain. *)
    let m_reinsert_bucket_ordered
        (seed : int)
        (nsize : int)
        (ndata : 'a bucketlist array)
        (b : 'a bucketlist) : unit =
      match b with
      | Empty -> ()
      | Cons single ->
        if single.next == Empty then begin
          let nidx = kindex seed nsize single.key in
          single.next <- Array.unsafe_get ndata nidx;
          Array.unsafe_set ndata nidx b
        end else begin
          let oldest_first = m_rev_bucket_inplace Empty b in
          m_relink_reversed_bucket seed nsize ndata oldest_first
        end

    (** Doubles [tbl.m_data] in place with zero [Cons] allocations while preserving shadow order.
        @param tbl Target table. *)
    let m_resize (tbl : 'a t) : unit =
      let odata = tbl.m_data in
      let osize = Array.length odata in
      let nsize = osize lsl 1 in
      if nsize <= (1 lsl 29) && nsize > osize then begin
        let ndata = make_vect nsize Empty in
        let seed = tbl.m_seed in
        tbl.m_data <- ndata;
        for i = 0 to osize - 1 do
          m_reinsert_bucket_ordered seed nsize ndata (Array.unsafe_get odata i)
        done
      end

    (** Creates an empty table sized for [n] bindings.
        @param random Optional randomization flag.
        @param n Expected binding count.
        @return Fresh empty table. *)
    let create ?(random : bool option) (n : int) : 'a t =
      let use_random =
        match random with
        | Some flag -> flag
        | None -> is_randomized ()
      in
      let s = power_2_above n in
      let tbl_seed = if use_random then fresh_random_seed () else 0 in
      { m_size = 0; m_data = make_vect s Empty; m_seed = tbl_seed; m_init = s }

    (** Clears all bindings while keeping capacity.
        @param tbl Target table. *)
    let clear (tbl : 'a t) : unit =
      if tbl.m_size > 0 then begin
        tbl.m_size <- 0;
        fill_all tbl.m_data Empty
      end

    (** Clears all bindings and resets bucket array size.
        @param tbl Target table. *)
    let reset (tbl : 'a t) : unit =
      tbl.m_size <- 0;
      tbl.m_data <- make_vect tbl.m_init Empty

    (** Clones [tbl] preserving shadow chains.
        @param tbl Source table.
        @return Cloned table. *)
    let copy (tbl : 'a t) : 'a t =
      {
        m_size = tbl.m_size;
        m_data = map_array m_copy_bucket tbl.m_data;
        m_seed = tbl.m_seed;
        m_init = tbl.m_init;
      }

    (** Adds [(key, data)] as a single [Cons] block shadowing prior bindings of [key].
        @param tbl Target table.
        @param key Lookup key.
        @param data Bound value. *)
    let add (tbl : 'a t) (key : key) (data : 'a) : unit =
      let d = tbl.m_data in
      let nb = Array.length d in
      let i = kindex tbl.m_seed nb key in
      Array.unsafe_set d i (Cons { key; data; next = Array.unsafe_get d i });
      let new_size = tbl.m_size + 1 in
      tbl.m_size <- new_size;
      if new_size > nb lsl 1 then m_resize tbl

    (** Unlinks the first cell after [prev] matching [key] under [H.equal].
        @param tbl Target table.
        @param key Key to remove once.
        @param prev Predecessor [Cons] cell.
        @param curr Candidate cell. *)
    let rec m_remove_after
        (tbl : 'a t)
        (key : key)
        (prev : 'a bucketlist)
        (curr : 'a bucketlist) : unit =
      match curr with
      | Empty -> ()
      | Cons cell ->
        let next = cell.next in
        if H.equal cell.key key then begin
          tbl.m_size <- tbl.m_size - 1;
          match prev with
          | Empty -> ()
          | Cons prev_cell -> prev_cell.next <- next
        end else
          (m_remove_after [@tailcall]) tbl key curr next

    (** Removes the newest binding matching [H.equal _ key] in place.
        @param tbl Target table.
        @param key Key to remove once. *)
    let remove (tbl : 'a t) (key : key) : unit =
      let d = tbl.m_data in
      let i = kindex tbl.m_seed (Array.length d) key in
      let head = Array.unsafe_get d i in
      match head with
      | Empty -> ()
      | Cons cell ->
        if H.equal cell.key key then begin
          tbl.m_size <- tbl.m_size - 1;
          Array.unsafe_set d i cell.next
        end else
          m_remove_after tbl key head cell.next

    (** Unlinks the first cell after [prev] matching [key] under [H.equal] and returns [Some old_data].
        @param tbl Target table.
        @param key Key to remove once.
        @param prev Predecessor [Cons] cell.
        @param curr Candidate cell.
        @return Previous bound value if removed. *)
    let rec m_find_and_remove_after
        (tbl : 'a t)
        (key : key)
        (prev : 'a bucketlist)
        (curr : 'a bucketlist) : 'a option =
      match curr with
      | Empty -> None
      | Cons cell ->
        let next = cell.next in
        if H.equal cell.key key then begin
          tbl.m_size <- tbl.m_size - 1;
          (match prev with
           | Empty -> ()
           | Cons prev_cell -> prev_cell.next <- next);
          Some cell.data
        end else
          (m_find_and_remove_after [@tailcall]) tbl key curr next

    (** Removes the newest binding matching [H.equal _ key] and returns [Some old_data],
        or returns [None] if unbound.
        @param tbl Target table.
        @param key Key to remove once.
        @return Previous bound value if present. *)
    let find_and_remove (tbl : 'a t) (key : key) : 'a option =
      let d = tbl.m_data in
      let i = kindex tbl.m_seed (Array.length d) key in
      let head = Array.unsafe_get d i in
      match head with
      | Empty -> None
      | Cons cell ->
        if H.equal cell.key key then begin
          tbl.m_size <- tbl.m_size - 1;
          Array.unsafe_set d i cell.next;
          Some cell.data
        end else
          m_find_and_remove_after tbl key head cell.next

    (** Tail-recursive lookup fallback along chains of depth 3 or greater.
        @param key Lookup key.
        @param b Remaining bucket chain.
        @return Bound value. *)
    let rec m_find_rec (key : key) (b : 'a bucketlist) : 'a =
      match b with
      | Empty -> raise Not_found
      | Cons { key = k; data; next } ->
        if H.equal key k then data else (m_find_rec [@tailcall]) key next

    (** Returns the newest value bound to [key] via unrolled empty/1st/2nd probes,
        raising [Not_found] if absent.
        @param tbl Source table.
        @param key Lookup key.
        @return Bound value. *)
    let find (tbl : 'a t) (key : key) : 'a =
      let d = tbl.m_data in
      match Array.unsafe_get d (kindex tbl.m_seed (Array.length d) key) with
      | Empty -> raise Not_found
      | Cons { key = k1; data = d1; next = next1 } ->
        if H.equal key k1 then
          d1
        else (
          match next1 with
          | Empty -> raise Not_found
          | Cons { key = k2; data = d2; next = next2 } ->
            if H.equal key k2 then d2 else m_find_rec key next2)

    (** Tail-recursive optional lookup fallback along chains of depth 3 or greater.
        @param key Lookup key.
        @param b Remaining bucket chain.
        @return [Some data] if found, or [None]. *)
    let rec m_find_opt_rec (key : key) (b : 'a bucketlist) : 'a option =
      match b with
      | Empty -> None
      | Cons { key = k; data; next } ->
        if H.equal key k then Some data else (m_find_opt_rec [@tailcall]) key next

    (** Returns [Some v] for the newest binding of [key] via unrolled empty/1st/2nd probes,
        or [None] if absent.
        @param tbl Source table.
        @param key Lookup key.
        @return Optional bound value. *)
    let find_opt (tbl : 'a t) (key : key) : 'a option =
      let d = tbl.m_data in
      match Array.unsafe_get d (kindex tbl.m_seed (Array.length d) key) with
      | Empty -> None
      | Cons { key = k1; data = d1; next = next1 } ->
        if H.equal key k1 then
          Some d1
        else (
          match next1 with
          | Empty -> None
          | Cons { key = k2; data = d2; next = next2 } ->
            if H.equal key k2 then Some d2 else m_find_opt_rec key next2)

    (** Tail-recursively accumulates values matching [key] in reverse order.
        @param key Lookup key.
        @param acc Reversed list of matched values.
        @param b Remaining bucket chain.
        @return Matched values ordered newest-to-oldest. *)
    let rec m_find_all_rev (key : key) (acc : 'a list) (b : 'a bucketlist) : 'a list =
      match b with
      | Empty -> rev_list_into [] acc
      | Cons { key = k; data; next } ->
        if H.equal k key then
          (m_find_all_rev [@tailcall]) key (data :: acc) next
        else
          (m_find_all_rev [@tailcall]) key acc next

    (** Scans [b] for bindings matching [key], avoiding [List.rev] on 0 or 1 hit.
        @param key Lookup key.
        @param b Bucket chain.
        @return Newest-to-oldest value list. *)
    let rec m_find_in_bucket (key : key) (b : 'a bucketlist) : 'a list =
      match b with
      | Empty -> []
      | Cons { key = k; data; next } ->
        if H.equal k key then (
          match next with
          | Empty -> [ data ]
          | Cons _ -> m_find_all_rev key [ data ] next)
        else
          (m_find_in_bucket [@tailcall]) key next

    (** Returns all values bound to [key] from newest to oldest.
        @param tbl Source table.
        @param key Lookup key.
        @return List of bound values. *)
    let find_all (tbl : 'a t) (key : key) : 'a list =
      let d = tbl.m_data in
      let i = kindex tbl.m_seed (Array.length d) key in
      m_find_in_bucket key (Array.unsafe_get d i)

    (** Updates the newest matching cell in [b] in place.
        @param key Lookup key.
        @param data Replacement value.
        @param b Bucket chain.
        @return [true] if a matching cell was updated. *)
    let rec replace_custom (key : key) (data : 'a) (b : 'a bucketlist) : bool =
      match b with
      | Empty -> false
      | Cons cell ->
        let k = cell.key in
        if H.equal k key then begin
          if k != key then cell.key <- key;
          cell.data <- data;
          true
        end else
          (replace_custom [@tailcall]) key data cell.next

    (** Replaces newest binding of [key] in place or inserts a single [Cons] cell.
        @param tbl Target table.
        @param key Lookup key.
        @param data Replacement value. *)
    let replace (tbl : 'a t) (key : key) (data : 'a) : unit =
      let d = tbl.m_data in
      let nb = Array.length d in
      let i = kindex tbl.m_seed nb key in
      let l = Array.unsafe_get d i in
      match l with
      | Empty ->
        Array.unsafe_set d i (Cons { key; data; next = Empty });
        let new_size = tbl.m_size + 1 in
        tbl.m_size <- new_size;
        if new_size > nb lsl 1 then m_resize tbl
      | Cons cell ->
        let k1 = cell.key in
        if H.equal k1 key then begin
          if k1 != key then cell.key <- key;
          cell.data <- data
        end else if not (replace_custom key data cell.next) then begin
          Array.unsafe_set d i (Cons { key; data; next = l });
          let new_size = tbl.m_size + 1 in
          tbl.m_size <- new_size;
          if new_size > nb lsl 1 then m_resize tbl
        end

    (** Updates the newest matching cell in [b] in place and returns [Some old_data].
        @param key Lookup key.
        @param data Replacement value.
        @param b Bucket chain.
        @return Previous bound value if found. *)
    let rec find_and_replace_custom
        (key : key)
        (data : 'a)
        (b : 'a bucketlist) : 'a option =
      match b with
      | Empty -> None
      | Cons cell ->
        let k = cell.key in
        if H.equal k key then begin
          let old = cell.data in
          if k != key then cell.key <- key;
          cell.data <- data;
          Some old
        end else
          (find_and_replace_custom [@tailcall]) key data cell.next

    (** Replaces newest binding of [key] and returns [Some old_data], or inserts
        [(key, data)] and returns [None].
        @param tbl Target table.
        @param key Lookup key.
        @param data Replacement value.
        @return Previous bound value if present. *)
    let find_and_replace (tbl : 'a t) (key : key) (data : 'a) : 'a option =
      let d = tbl.m_data in
      let nb = Array.length d in
      let i = kindex tbl.m_seed nb key in
      let l = Array.unsafe_get d i in
      match l with
      | Empty ->
        Array.unsafe_set d i (Cons { key; data; next = Empty });
        let new_size = tbl.m_size + 1 in
        tbl.m_size <- new_size;
        if new_size > nb lsl 1 then m_resize tbl;
        None
      | Cons cell ->
        let k1 = cell.key in
        if H.equal k1 key then begin
          let old = cell.data in
          if k1 != key then cell.key <- key;
          cell.data <- data;
          Some old
        end else (
          match find_and_replace_custom key data cell.next with
          | Some _ as prev -> prev
          | None ->
            Array.unsafe_set d i (Cons { key; data; next = l });
            let new_size = tbl.m_size + 1 in
            tbl.m_size <- new_size;
            if new_size > nb lsl 1 then m_resize tbl;
            None)

    (** Tail-recursive membership fallback along deeper collision chains.
        @param key Lookup key.
        @param b Remaining bucket chain.
        @return [true] if [key] occurs in [b]. *)
    let rec m_mem_rec (key : key) (b : 'a bucketlist) : bool =
      match b with
      | Empty -> false
      | Cons { key = k; next; _ } ->
        if H.equal k key then true else (m_mem_rec [@tailcall]) key next

    (** Tests whether [key] is bound in [tbl] with unrolled 1st-probe fast path.
        @param tbl Source table.
        @param key Lookup key.
        @return [true] if bound. *)
    let mem (tbl : 'a t) (key : key) : bool =
      let d = tbl.m_data in
      match Array.unsafe_get d (kindex tbl.m_seed (Array.length d) key) with
      | Empty -> false
      | Cons { key = k1; next = next1; _ } ->
        if H.equal k1 key then true else m_mem_rec key next1

    (** Traverses bucket chain [b], reading [next] before calling [f].
        @param f Binding callback.
        @param b Current bucket cell. *)
    let rec m_iter_bucket (f : key -> 'a -> unit) (b : 'a bucketlist) : unit =
      match b with
      | Empty -> ()
      | Cons { key; data; next } ->
        f key data;
        (m_iter_bucket [@tailcall]) f next

    (** Iterates [f] over all bindings in [tbl].
        @param f Binding callback.
        @param tbl Source table. *)
    let iter (f : key -> 'a -> unit) (tbl : 'a t) : unit =
      let d = tbl.m_data in
      for i = 0 to Array.length d - 1 do
        m_iter_bucket f (Array.unsafe_get d i)
      done

    (** Filters and updates cells of bucket [i] in place without [ref] or [option] wrappers.
        @param f Partial value transformer.
        @param tbl Target table.
        @param d Bucket array ([tbl.m_data]).
        @param i Bucket index.
        @param prec Predecessor [Cons] cell, or [Empty] at head.
        @param curr Candidate cell. *)
    let rec m_filter_bucket
        (f : key -> 'a -> 'a option)
        (tbl : 'a t)
        (d : 'a bucketlist array)
        (i : int)
        (prec : 'a bucketlist)
        (curr : 'a bucketlist) : unit =
      match curr with
      | Empty -> ()
      | Cons cell ->
        let next = cell.next in
        (match f cell.key cell.data with
         | None ->
           tbl.m_size <- tbl.m_size - 1;
           (match prec with
            | Empty -> Array.unsafe_set d i next
            | Cons prev_cell -> prev_cell.next <- next);
           (m_filter_bucket [@tailcall]) f tbl d i prec next
         | Some new_data ->
           cell.data <- new_data;
           (m_filter_bucket [@tailcall]) f tbl d i curr next)

    (** Filters and maps bindings in [tbl] in place.
        @param f Partial value transformer.
        @param tbl Target table. *)
    let filter_map_inplace (f : key -> 'a -> 'a option) (tbl : 'a t) : unit =
      let d = tbl.m_data in
      for i = 0 to Array.length d - 1 do
        let head = Array.unsafe_get d i in
        match head with
        | Empty -> ()
        | Cons _ -> m_filter_bucket f tbl d i Empty head
      done

    (** Folds [f] across bucket chain [b], reading [next] before calling [f].
        @param f Accumulator step.
        @param b Bucket chain.
        @param acc Running accumulator.
        @return Updated accumulator. *)
    let rec m_fold_bucket
        (f : key -> 'a -> 'acc -> 'acc)
        (b : 'a bucketlist)
        (acc : 'acc) : 'acc =
      match b with
      | Empty -> acc
      | Cons { key; data; next } ->
        (m_fold_bucket [@tailcall]) f next (f key data acc)

    (** Tail-recursively folds [f] across buckets [i .. nb - 1] without allocating a [ref].
        @param f Accumulator step.
        @param d Bucket array.
        @param nb Bucket count.
        @param i Current bucket index.
        @param acc Running accumulator.
        @return Final accumulator. *)
    let rec m_fold_buckets
        (f : key -> 'a -> 'acc -> 'acc)
        (d : 'a bucketlist array)
        (nb : int)
        (i : int)
        (acc : 'acc) : 'acc =
      if i >= nb then
        acc
      else
        let acc' = m_fold_bucket f (Array.unsafe_get d i) acc in
        (m_fold_buckets [@tailcall]) f d nb (i + 1) acc'

    (** Folds [f] across all bindings in [tbl].
        @param f Accumulator step.
        @param tbl Source table.
        @param init Initial accumulator.
        @return Final accumulator. *)
    let fold (f : key -> 'a -> 'acc -> 'acc) (tbl : 'a t) (init : 'acc) : 'acc =
      let d = tbl.m_data in
      m_fold_buckets f d (Array.length d) 0 init

    (** Returns total binding count in [tbl].
        @param tbl Source table.
        @return Binding count. *)
    let length (tbl : 'a t) : int = tbl.m_size

    (** Counts the number of cells in monomorphic bucket chain [b].
        @param acc Running length.
        @param b Bucket chain.
        @return Bucket length. *)
    let rec m_bucket_length (acc : int) (b : 'a bucketlist) : int =
      match b with
      | Empty -> acc
      | Cons { next; _ } -> (m_bucket_length [@tailcall]) (acc + 1) next

    (** Computes maximum chain length across [d].
        @param d Bucket array.
        @param nb Bucket count.
        @param i Current bucket index.
        @param max_len Running maximum length.
        @return Maximum chain length. *)
    let rec m_max_bucket_len
        (d : 'a bucketlist array)
        (nb : int)
        (i : int)
        (max_len : int) : int =
      if i >= nb then
        max_len
      else
        let l = m_bucket_length 0 (Array.unsafe_get d i) in
        let next_max = if l > max_len then l else max_len in
        (m_max_bucket_len [@tailcall]) d nb (i + 1) next_max

    (** Returns bucket diagnostics for [tbl].
        @param tbl Source table.
        @return Bucket histogram statistics. *)
    let stats (tbl : 'a t) : statistics =
      let d = tbl.m_data in
      let nb = Array.length d in
      let mbl = m_max_bucket_len d nb 0 0 in
      let histo = make_vect (mbl + 1) 0 in
      for i = 0 to nb - 1 do
        let l = m_bucket_length 0 (Array.unsafe_get d i) in
        Array.unsafe_set histo l (Array.unsafe_get histo l + 1)
      done;
      {
        num_bindings = tbl.m_size;
        num_buckets = nb;
        max_bucket_length = mbl;
        bucket_histogram = histo;
      }

    (** Produces a persistent lazy sequence node stream of [(key, data)] pairs over [d].
        @param d Snapshot of bucket array.
        @param nb Length of [d].
        @param idx Next bucket index when [buck] is exhausted.
        @param buck Active bucket chain.
        @return Persistent lazy sequence. *)
    let rec m_seq_pairs
        (d : 'a bucketlist array)
        (nb : int)
        (idx : int)
        (buck : 'a bucketlist) () : (key * 'a) Seq.node =
      match buck with
      | Cons { key; data; next } ->
        Seq.Cons ((key, data), m_seq_pairs d nb idx next)
      | Empty ->
        if idx >= nb then
          Seq.Nil
        else
          m_seq_pairs d nb (idx + 1) (Array.unsafe_get d idx) ()

    (** Produces a persistent lazy sequence node stream of keys over [d].
        @param d Snapshot of bucket array.
        @param nb Length of [d].
        @param idx Next bucket index when [buck] is exhausted.
        @param buck Active bucket chain.
        @return Persistent lazy key sequence. *)
    let rec m_seq_keys
        (d : 'a bucketlist array)
        (nb : int)
        (idx : int)
        (buck : 'a bucketlist) () : key Seq.node =
      match buck with
      | Cons { key; next; _ } ->
        Seq.Cons (key, m_seq_keys d nb idx next)
      | Empty ->
        if idx >= nb then
          Seq.Nil
        else
          m_seq_keys d nb (idx + 1) (Array.unsafe_get d idx) ()

    (** Produces a persistent lazy sequence node stream of values over [d].
        @param d Snapshot of bucket array.
        @param nb Length of [d].
        @param idx Next bucket index when [buck] is exhausted.
        @param buck Active bucket chain.
        @return Persistent lazy value sequence. *)
    let rec m_seq_values
        (d : 'a bucketlist array)
        (nb : int)
        (idx : int)
        (buck : 'a bucketlist) () : 'a Seq.node =
      match buck with
      | Cons { data; next; _ } ->
        Seq.Cons (data, m_seq_values d nb idx next)
      | Empty ->
        if idx >= nb then
          Seq.Nil
        else
          m_seq_values d nb (idx + 1) (Array.unsafe_get d idx) ()

    (** Returns a lazy sequence of bindings in [tbl].
        @param tbl Source table.
        @return Lazy binding sequence. *)
    let to_seq (tbl : 'a t) : (key * 'a) Seq.t =
      let d = tbl.m_data in
      m_seq_pairs d (Array.length d) 0 Empty

    (** Returns a lazy sequence of keys in [tbl].
        @param tbl Source table.
        @return Lazy key sequence. *)
    let to_seq_keys (tbl : 'a t) : key Seq.t =
      let d = tbl.m_data in
      m_seq_keys d (Array.length d) 0 Empty

    (** Returns a lazy sequence of values in [tbl].
        @param tbl Source table.
        @return Lazy value sequence. *)
    let to_seq_values (tbl : 'a t) : 'a Seq.t =
      let d = tbl.m_data in
      m_seq_values d (Array.length d) 0 Empty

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

  (** Zero-cost projection from internal table to {!t}.
      @param tbl Internal representation.
      @return Abstract exported table handle. *)
  external of_impl : 'a Impl.t -> 'a t = "%identity"

  (** Zero-cost projection from {!t} to internal table.
      @param tbl Abstract exported table handle.
      @return Internal representation. *)
  external to_impl : 'a t -> 'a Impl.t = "%identity"

  (** Creates an empty table sized for [n] bindings.
      @param random Optional randomization flag.
      @param n Expected binding count.
      @return Fresh empty table. *)
  let create ?(random : bool option) (n : int) : 'a t = of_impl (Impl.create ?random n)

  (** Clears all bindings while keeping capacity.
      @param tbl Target table. *)
  let clear (tbl : 'a t) : unit = Impl.clear (to_impl tbl)

  (** Clears all bindings and resets bucket array size.
      @param tbl Target table. *)
  let reset (tbl : 'a t) : unit = Impl.reset (to_impl tbl)

  (** Clones [tbl].
      @param tbl Source table.
      @return Cloned table. *)
  let copy (tbl : 'a t) : 'a t = of_impl (Impl.copy (to_impl tbl))

  (** Adds [(k, v)] shadowing prior bindings of [k].
      @param tbl Target table.
      @param k Lookup key.
      @param v Bound value. *)
  let add (tbl : 'a t) (k : key) (v : 'a) : unit = Impl.add (to_impl tbl) k v

  (** Removes the newest binding matching [k].
      @param tbl Target table.
      @param k Key to remove once. *)
  let remove (tbl : 'a t) (k : key) : unit = Impl.remove (to_impl tbl) k

  (** Removes the newest binding matching [k] and returns [Some old_val], or [None].
      @param tbl Target table.
      @param k Key to remove once.
      @return Previous bound value if present. *)
  let find_and_remove (tbl : 'a t) (k : key) : 'a option =
    Impl.find_and_remove (to_impl tbl) k

  (** Finds the newest value bound to [k] or raises [Not_found].
      @param tbl Source table.
      @param k Lookup key.
      @return Bound value. *)
  let find (tbl : 'a t) (k : key) : 'a = Impl.find (to_impl tbl) k

  (** Finds [Some v] for the newest binding of [k], or [None].
      @param tbl Source table.
      @param k Lookup key.
      @return Optional bound value. *)
  let find_opt (tbl : 'a t) (k : key) : 'a option = Impl.find_opt (to_impl tbl) k

  (** Lists all values bound to [k] from newest to oldest.
      @param tbl Source table.
      @param k Lookup key.
      @return List of bound values. *)
  let find_all (tbl : 'a t) (k : key) : 'a list = Impl.find_all (to_impl tbl) k

  (** Replaces the newest binding of [k] or inserts [(k, v)].
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value. *)
  let replace (tbl : 'a t) (k : key) (v : 'a) : unit = Impl.replace (to_impl tbl) k v

  (** Replaces the newest binding of [k] or inserts [(k, v)], returning any previous value.
      @param tbl Target table.
      @param k Lookup key.
      @param v Replacement value.
      @return Previous bound value if present. *)
  let find_and_replace (tbl : 'a t) (k : key) (v : 'a) : 'a option =
    Impl.find_and_replace (to_impl tbl) k v

  (** Tests whether [k] is bound in [tbl].
      @param tbl Source table.
      @param k Lookup key.
      @return [true] if bound. *)
  let mem (tbl : 'a t) (k : key) : bool = Impl.mem (to_impl tbl) k

  (** Iterates [f] over all bindings in [tbl].
      @param f Binding callback.
      @param tbl Source table. *)
  let iter (f : key -> 'a -> unit) (tbl : 'a t) : unit = Impl.iter f (to_impl tbl)

  (** Filters and maps bindings in place.
      @param f Partial value transformer.
      @param tbl Target table. *)
  let filter_map_inplace (f : key -> 'a -> 'a option) (tbl : 'a t) : unit =
    Impl.filter_map_inplace f (to_impl tbl)

  (** Folds [f] over all bindings in [tbl].
      @param f Accumulator step.
      @param tbl Source table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  let fold (f : key -> 'a -> 'acc -> 'acc) (tbl : 'a t) (init : 'acc) : 'acc =
    Impl.fold f (to_impl tbl) init

  (** Returns total binding count in [tbl].
      @param tbl Source table.
      @return Binding count. *)
  let length (tbl : 'a t) : int = Impl.length (to_impl tbl)

  (** Returns bucket diagnostics for [tbl].
      @param tbl Source table.
      @return Bucket histogram statistics. *)
  let stats (tbl : 'a t) : statistics = Impl.stats (to_impl tbl)

  (** Returns a lazy sequence of bindings in [tbl].
      @param tbl Source table.
      @return Lazy binding sequence. *)
  let to_seq (tbl : 'a t) : (key * 'a) Seq.t = Impl.to_seq (to_impl tbl)

  (** Returns a lazy sequence of keys in [tbl].
      @param tbl Source table.
      @return Lazy key sequence. *)
  let to_seq_keys (tbl : 'a t) : key Seq.t = Impl.to_seq_keys (to_impl tbl)

  (** Returns a lazy sequence of values in [tbl].
      @param tbl Source table.
      @return Lazy value sequence. *)
  let to_seq_values (tbl : 'a t) : 'a Seq.t = Impl.to_seq_values (to_impl tbl)

  (** Adds each binding from [s] into [tbl].
      @param tbl Target table.
      @param s Source sequence. *)
  let add_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit = Impl.add_seq (to_impl tbl) s

  (** Replaces each binding from [s] in [tbl].
      @param tbl Target table.
      @param s Source sequence. *)
  let replace_seq (tbl : 'a t) (s : (key * 'a) Seq.t) : unit = Impl.replace_seq (to_impl tbl) s

  (** Creates a fresh table populated from [s].
      @param s Source sequence.
      @return Fresh table. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t = of_impl (Impl.of_seq s)
end

(** Functor building an unseeded monomorphic-key hash table over [H],
    delegating directly to {!MakeSeeded} over 1-block [bucketlist] cells
    with zero per-lookup closure allocations. *)
module Make (H : HashedType) : S with type key = H.t = struct
  (** Seeded adapter forwarding equality directly and ignoring the per-table seed. *)
  module SeededH = struct
    (** Key type forwarded from [H]. *)
    type t = H.t
    (** Equality predicate forwarded directly from [H.equal]. *)
    let equal : t -> t -> bool = H.equal
    (** Seed-ignoring hash adapter delegating to [H.hash].
        @param _seed Ignored table seed.
        @param x Key to hash.
        @return Non-negative integer hash from [H.hash]. *)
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

  (** Removes the newest binding of a key and returns its previous value. *)
  let find_and_remove : 'a t -> key -> 'a option = Base.find_and_remove

  (** Finds the newest binding of a key, raising [Not_found] if unbound. *)
  let find : 'a t -> key -> 'a = Base.find

  (** Finds [Some v] for the newest binding of a key, or [None]. *)
  let find_opt : 'a t -> key -> 'a option = Base.find_opt

  (** Returns all bindings of a key from newest to oldest. *)
  let find_all : 'a t -> key -> 'a list = Base.find_all

  (** Replaces the newest binding of a key or inserts a new one. *)
  let replace : 'a t -> key -> 'a -> unit = Base.replace

  (** Replaces the newest binding of a key or inserts a new one, returning any previous value. *)
  let find_and_replace : 'a t -> key -> 'a -> 'a option = Base.find_and_replace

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

  (** Builds a fresh table from a lazy sequence.
      @param s Source sequence.
      @return Fresh unseeded hash table. *)
  let of_seq (s : (key * 'a) Seq.t) : 'a t =
    let tbl = create 16 in
    replace_seq tbl s;
    tbl
end
