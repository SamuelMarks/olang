(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Ephemeron] — [olang-rt] ephemeron
    primitives (`caml_ephemeron_*`) and weak-key hash tables ([K1], [K2], [Kn]). *)

(** Re-exported {!Hashtbl.statistics} bucket distribution record. *)
type statistics = [ `Hashtbl_statistics of int ] = {
  num_bindings : int;
  num_buckets : int;
  max_bucket_length : int;
  bucket_histogram : int array;
}

(** Raw untyped ephemeron heap block managed by [olang-rt]'s fixed-point major GC marker. *)
type raw_ephem = [ `Ephem_kn of nativeint ]

(** Reserved header words (`link` + `data`) preceding key slots in [olang-rt] ephemerons (`2`). *)
let ephem_offset : int = 2

(** Allocates an [olang-rt] ephemeron block with [num_keys] weak key slots.
    @param num_keys Non-negative key arity.
    @return Allocated [raw_ephem] block. *)
external ephem_create : int -> raw_ephem = "caml_ephemeron_create"

(** Returns the number of weak key slots in [raw_ephem] [e].
    @param e Ephemeron block.
    @return Key slot count (`>= 0`). *)
let ephem_num_keys (e : raw_ephem) : int =
  let wosize = Obj.size (Obj.repr e) in
  if wosize <= ephem_offset then 0 else wosize - ephem_offset

(** Reads strong [Some k] or [None] from validated key slot [idx] of [e].
    @param e Ephemeron block.
    @param idx Zero-based key index.
    @return Optional strong key reference. *)
external ephem_get_key : raw_ephem -> int -> Obj.t option = "caml_ephemeron_get_key"

(** Reads undarkened shallow copy of validated key slot [idx] of [e].
    @param e Ephemeron block.
    @param idx Zero-based key index.
    @return Optional shallow key copy. *)
external ephem_get_key_copy : raw_ephem -> int -> Obj.t option = "caml_ephemeron_get_key_copy"

(** Sets validated key slot [idx] of [e] to [k].
    @param e Ephemeron block.
    @param idx Zero-based key index.
    @param k Key value word. *)
external ephem_set_key : raw_ephem -> int -> Obj.t -> unit = "caml_ephemeron_set_key"

(** Clears validated key slot [idx] of [e].
    @param e Ephemeron block.
    @param idx Zero-based key index. *)
external ephem_unset_key : raw_ephem -> int -> unit = "caml_ephemeron_unset_key"

(** Tests whether validated key slot [idx] of [e] is live.
    @param e Ephemeron block.
    @param idx Zero-based key index.
    @return [true] if live, [false] otherwise. *)
external ephem_check_key : raw_ephem -> int -> bool = "caml_ephemeron_check_key"

(** Copies [len] key slots from [src[srcoff..]] to [dst[dstoff..]].
    @param src Source ephemeron.
    @param srcoff Source key index.
    @param dst Destination ephemeron.
    @param dstoff Destination key index.
    @param len Key count. *)
external ephem_blit_key :
  raw_ephem -> int -> raw_ephem -> int -> int -> unit = "caml_ephemeron_blit_key"

(** Reads strong [Some d] or [None] from the data slot of [e].
    @param e Ephemeron block.
    @return Optional data value word. *)
external ephem_get_data : raw_ephem -> Obj.t option = "caml_ephemeron_get_data"

(** Reads undarkened shallow copy from the data slot of [e].
    @param e Ephemeron block.
    @return Optional shallow data copy. *)
external ephem_get_data_copy : raw_ephem -> Obj.t option = "caml_ephemeron_get_data_copy"

(** Sets the data slot of [e] to [d].
    @param e Ephemeron block.
    @param d Data value word. *)
external ephem_set_data : raw_ephem -> Obj.t -> unit = "caml_ephemeron_set_data"

(** Clears the data slot of [e].
    @param e Ephemeron block. *)
external ephem_unset_data : raw_ephem -> unit = "caml_ephemeron_unset_data"

(** Tests whether the data slot of [e] is currently live.
    @param e Ephemeron block.
    @return [true] if live, [false] otherwise. *)
external ephem_check_data : raw_ephem -> bool = "caml_ephemeron_check_data"

(** Copies the data slot from [src] to [dst].
    @param src Source ephemeron.
    @param dst Destination ephemeron. *)
external ephem_blit_data : raw_ephem -> raw_ephem -> unit = "caml_ephemeron_blit_data"

(** Output signature of unseeded weak-key hash tables. *)
module type S = sig
  (** Key type held weakly by each ephemeron binding. *)
  type key

  (** Mutable weak-key hash table mapping [key] to ['a]. *)
  type !'a t = [ `Ephem_table_t of 'a option ]

  (** [create n] allocates a weak-key hash table with initial hint [n]. *)
  val create : int -> 'a t

  (** [clear tbl] removes all bindings without shrinking [tbl]. *)
  val clear : 'a t -> unit

  (** [reset tbl] clears and shrinks [tbl] to initial capacity. *)
  val reset : 'a t -> unit

  (** [copy tbl] clones live bindings of [tbl]. *)
  val copy : 'a t -> 'a t

  (** [add tbl k d] binds [k] to [d]. *)
  val add : 'a t -> key -> 'a -> unit

  (** [remove tbl k] removes the newest live binding of [k]. *)
  val remove : 'a t -> key -> unit

  (** [find tbl k] returns the live value bound to [k] or raises [Not_found]. *)
  val find : 'a t -> key -> 'a

  (** [find_opt tbl k] returns [Some d] or [None]. *)
  val find_opt : 'a t -> key -> 'a option

  (** [find_all tbl k] lists all live values bound to [k]. *)
  val find_all : 'a t -> key -> 'a list

  (** [replace tbl k d] replaces or inserts [(k, d)]. *)
  val replace : 'a t -> key -> 'a -> unit

  (** [mem tbl k] tests whether [k] has a live binding. *)
  val mem : 'a t -> key -> bool

  (** [iter fn tbl] visits every live [(k, d)] binding. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** [filter_map_inplace fn tbl] transforms or drops live bindings in place. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** [fold fn tbl init] folds over all live [(k, d)] bindings. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** [length tbl] returns the upper-bound binding count. *)
  val length : 'a t -> int

  (** [stats tbl] returns bucket statistics including uncleaned cells. *)
  val stats : 'a t -> statistics

  (** [to_seq tbl] yields live [(k, d)] pairs lazily. *)
  val to_seq : 'a t -> (key * 'a) Seq.t

  (** [to_seq_keys tbl] yields live keys lazily. *)
  val to_seq_keys : _ t -> key Seq.t

  (** [to_seq_values tbl] yields live values lazily. *)
  val to_seq_values : 'a t -> 'a Seq.t

  (** [add_seq tbl seq] inserts all bindings from [seq]. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** [replace_seq tbl seq] replaces all bindings from [seq]. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** [of_seq seq] builds a fresh weak-key table from [seq]. *)
  val of_seq : (key * 'a) Seq.t -> 'a t

  (** [clean tbl] purges collected dead ephemerons from [tbl]. *)
  val clean : 'a t -> unit

  (** [stats_alive tbl] cleans dead cells and returns exact live statistics. *)
  val stats_alive : 'a t -> statistics
end

(** Output signature of seeded weak-key hash tables. *)
module type SeededS = sig
  (** Key type held weakly by each ephemeron binding. *)
  type key

  (** Mutable seeded weak-key hash table mapping [key] to ['a]. *)
  type !'a t = [ `Ephem_table_t of 'a option ]

  (** [create ?random n] allocates a weak-key hash table with optional random seed. *)
  val create : ?random:bool -> int -> 'a t

  (** [clear tbl] removes all bindings without shrinking [tbl]. *)
  val clear : 'a t -> unit

  (** [reset tbl] clears and shrinks [tbl] to initial capacity. *)
  val reset : 'a t -> unit

  (** [copy tbl] clones live bindings of [tbl]. *)
  val copy : 'a t -> 'a t

  (** [add tbl k d] binds [k] to [d]. *)
  val add : 'a t -> key -> 'a -> unit

  (** [remove tbl k] removes the newest live binding of [k]. *)
  val remove : 'a t -> key -> unit

  (** [find tbl k] returns the live value bound to [k] or raises [Not_found]. *)
  val find : 'a t -> key -> 'a

  (** [find_opt tbl k] returns [Some d] or [None]. *)
  val find_opt : 'a t -> key -> 'a option

  (** [find_all tbl k] lists all live values bound to [k]. *)
  val find_all : 'a t -> key -> 'a list

  (** [replace tbl k d] replaces or inserts [(k, d)]. *)
  val replace : 'a t -> key -> 'a -> unit

  (** [mem tbl k] tests whether [k] has a live binding. *)
  val mem : 'a t -> key -> bool

  (** [iter fn tbl] visits every live [(k, d)] binding. *)
  val iter : (key -> 'a -> unit) -> 'a t -> unit

  (** [filter_map_inplace fn tbl] transforms or drops live bindings in place. *)
  val filter_map_inplace : (key -> 'a -> 'a option) -> 'a t -> unit

  (** [fold fn tbl init] folds over all live [(k, d)] bindings. *)
  val fold : (key -> 'a -> 'acc -> 'acc) -> 'a t -> 'acc -> 'acc

  (** [length tbl] returns the upper-bound binding count. *)
  val length : 'a t -> int

  (** [stats tbl] returns bucket statistics including uncleaned cells. *)
  val stats : 'a t -> statistics

  (** [to_seq tbl] yields live [(k, d)] pairs lazily. *)
  val to_seq : 'a t -> (key * 'a) Seq.t

  (** [to_seq_keys tbl] yields live keys lazily. *)
  val to_seq_keys : _ t -> key Seq.t

  (** [to_seq_values tbl] yields live values lazily. *)
  val to_seq_values : 'a t -> 'a Seq.t

  (** [add_seq tbl seq] inserts all bindings from [seq]. *)
  val add_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** [replace_seq tbl seq] replaces all bindings from [seq]. *)
  val replace_seq : 'a t -> (key * 'a) Seq.t -> unit

  (** [of_seq seq] builds a fresh seeded weak-key table from [seq]. *)
  val of_seq : (key * 'a) Seq.t -> 'a t

  (** [clean tbl] purges collected dead ephemerons from [tbl]. *)
  val clean : 'a t -> unit

  (** [stats_alive tbl] cleans dead cells and returns exact live statistics. *)
  val stats_alive : 'a t -> statistics
end

(** Internal cell interface parameterizing generic weak-key hash tables across [K1], [K2], [Kn]. *)
module type CellSpec = sig
  (** Key type stored weakly in each cell. *)
  type key

  (** Ephemeron cell type storing [key] weakly and ['a] in its data slot. *)
  type 'a cell = raw_ephem

  (** [make_cell k d] allocates a populated ephemeron cell for [(k, d)]. *)
  val make_cell : key -> 'a -> 'a cell

  (** [read_cell c] returns [Some (k, d)] iff all keys and data of [c] remain live. *)
  val read_cell : 'a cell -> (key * 'a) option

  (** [is_alive c] checks whether [c]'s data (and therefore all keys) remain live. *)
  val is_alive : 'a cell -> bool

  (** [set_cell_data c d] updates the data slot of a live cell [c]. *)
  val set_cell_data : 'a cell -> 'a -> unit

  (** [clone_cell c] duplicates a cell if still live. *)
  val clone_cell : 'a cell -> 'a cell option

  (** [equal k1 k2] compares two keys for logical equality. *)
  val equal : key -> key -> bool

  (** [ seeded_hash seed k] computes a seeded integer hash of [k]. *)
  val seeded_hash : int -> key -> int
end

(** Shared seeded weak-key hash-table functor instantiated for [K1], [K2], and [Kn]. *)
module MakeTable (C : CellSpec) : SeededS with type key = C.key = struct
  (** Weakly held key type. *)
  type key = C.key

  (** Bucket node pairing a precomputed hash with its ephemeron cell. *)
  type 'a entry = {
    hcode : int;
    ephem : 'a C.cell;
  }

  (** Mutable weak-key hash table state. *)
  type !'a t = [ `Ephem_table_t of 'a option ] = {
    mutable buckets : 'a entry list array;
    mutable upper_len : int;
    initial_size : int;
    seed : int;
  }

  (** Rounds [n] up to a power of two in [[16, 1 lsl 24]].
      @param n Requested bucket count.
      @return Power-of-two bucket count. *)
  let pow2_size (n : int) : int =
    let target = if n < 16 then 16 else if n > 1 lsl 24 then 1 lsl 24 else n in
    let rec loop p = if p >= target then p else loop (p * 2) in
    loop 16

  (** Monotonic fallback seed counter for randomized tables. *)
  let seed_counter : int ref = ref 0x517cc1b7

  (** [create ?random n] allocates an empty weak-key table of [pow2_size n] buckets.
      @param random Whether to pick a fresh seed (`false` by default).
      @param n Initial size hint.
      @return Empty weak-key table. *)
  let create ?(random : bool = false) (n : int) : 'a t =
    let nb = pow2_size n in
    let sd =
      if random then (
        seed_counter := (!seed_counter * 1103515245 + 12345) land (-1 lsr 1);
        !seed_counter)
      else
        0
    in
    {
      buckets = Array.make nb [];
      upper_len = 0;
      initial_size = nb;
      seed = sd;
    }

  (** [clear tbl] empties every bucket in [tbl].
      @param tbl Weak-key table. *)
  let clear (tbl : 'a t) : unit =
    for i = 0 to Array.length tbl.buckets - 1 do
      tbl.buckets.(i) <- []
    done;
    tbl.upper_len <- 0

  (** [reset tbl] clears [tbl] and restores [tbl.initial_size] buckets.
      @param tbl Weak-key table. *)
  let reset (tbl : 'a t) : unit =
    tbl.buckets <- Array.make tbl.initial_size [];
    tbl.upper_len <- 0

  (** Filters dead ephemeron entries out of bucket list [b], decrementing [tbl.upper_len].
      @param tbl Owning table.
      @param b Bucket list.
      @return Filtered live bucket list preserving insertion order. *)
  let prune_bucket (tbl : 'a t) (b : 'a entry list) : 'a entry list =
    let rec loop acc = function
      | [] -> List.rev acc
      | e :: rest ->
          if C.is_alive e.ephem then
            loop (e :: acc) rest
          else (
            if tbl.upper_len > 0 then tbl.upper_len <- tbl.upper_len - 1;
            loop acc rest)
    in
    loop [] b

  (** [clean tbl] sweeps dead ephemerons from every bucket of [tbl].
      @param tbl Weak-key table. *)
  let clean (tbl : 'a t) : unit =
    let alive = ref 0 in
    for i = 0 to Array.length tbl.buckets - 1 do
      let pruned = prune_bucket tbl tbl.buckets.(i) in
      alive := !alive + List.length pruned;
      tbl.buckets.(i) <- pruned
    done;
    tbl.upper_len <- !alive

  (** Computes non-negative hash and bucket index for [k] in [tbl].
      @param tbl Weak-key table.
      @param k Lookup key.
      @return Pair [(hcode, bucket_idx)]. *)
  let locate (tbl : 'a t) (k : key) : int * int =
    let h = C.seeded_hash tbl.seed k land (-1 lsr 1) in
    (h, h land (Array.length tbl.buckets - 1))

  (** Doubles bucket capacity after cleaning if live load exceeds `2 * nb`.
      @param tbl Weak-key table. *)
  let maybe_resize (tbl : 'a t) : unit =
    let nb = Array.length tbl.buckets in
    if tbl.upper_len > nb * 2 && nb < 1 lsl 24 then (
      clean tbl;
      if tbl.upper_len > nb * 2 then (
        let next_nb = nb * 2 in
        let mask = next_nb - 1 in
        let next_b = Array.make next_nb [] in
        for i = 0 to nb - 1 do
          let rec reinsert = function
            | [] -> ()
            | e :: rest ->
                reinsert rest;
                if C.is_alive e.ephem then (
                  let idx = e.hcode land mask in
                  next_b.(idx) <- e :: next_b.(idx))
          in
          reinsert tbl.buckets.(i)
        done;
        tbl.buckets <- next_b))

  (** [add tbl k d] prepends a fresh ephemeron cell for [(k, d)] onto its bucket.
      @param tbl Weak-key table.
      @param k Key value.
      @param d Associated value. *)
  let add (tbl : 'a t) (k : key) (d : 'a) : unit =
    let h, idx = locate tbl k in
    let cell = C.make_cell k d in
    tbl.buckets.(idx) <- { hcode = h; ephem = cell } :: prune_bucket tbl tbl.buckets.(idx);
    tbl.upper_len <- tbl.upper_len + 1;
    maybe_resize tbl

  (** [find_opt tbl k] searches [k]'s bucket for the newest live binding equal to [k].
      @param tbl Weak-key table.
      @param k Lookup key.
      @return [Some d] if found, [None] otherwise. *)
  let find_opt (tbl : 'a t) (k : key) : 'a option =
    let h, idx = locate tbl k in
    let rec loop = function
      | [] -> None
      | e :: rest ->
          if e.hcode = h then
            match C.read_cell e.ephem with
            | Some (ek, ed) when C.equal ek k -> Some ed
            | _ -> loop rest
          else
            loop rest
    in
    loop tbl.buckets.(idx)

  (** [find tbl k] unwraps [find_opt tbl k] or raises [Not_found].
      @param tbl Weak-key table.
      @param k Lookup key.
      @return Bound value. *)
  let find (tbl : 'a t) (k : key) : 'a =
    match find_opt tbl k with
    | Some d -> d
    | None -> raise Not_found

  (** [find_all tbl k] collects all live values bound to [k] in newest-first order.
      @param tbl Weak-key table.
      @param k Lookup key.
      @return Matching values. *)
  let find_all (tbl : 'a t) (k : key) : 'a list =
    let h, idx = locate tbl k in
    let rec loop acc = function
      | [] -> List.rev acc
      | e :: rest ->
          if e.hcode = h then
            match C.read_cell e.ephem with
            | Some (ek, ed) when C.equal ek k -> loop (ed :: acc) rest
            | _ -> loop acc rest
          else
            loop acc rest
    in
    loop [] tbl.buckets.(idx)

  (** [mem tbl k] tests whether [find_opt tbl k] is [Some _].
      @param tbl Weak-key table.
      @param k Lookup key.
      @return [true] if bound, [false] otherwise. *)
  let mem (tbl : 'a t) (k : key) : bool =
    match find_opt tbl k with
    | Some _ -> true
    | None -> false

  (** [remove tbl k] drops the first live entry matching [k] (along with dead entries passed).
      @param tbl Weak-key table.
      @param k Key to remove. *)
  let remove (tbl : 'a t) (k : key) : unit =
    let h, idx = locate tbl k in
    let removed = ref false in
    let rec loop acc = function
      | [] -> List.rev acc
      | e :: rest -> (
          match C.read_cell e.ephem with
          | None ->
              if tbl.upper_len > 0 then tbl.upper_len <- tbl.upper_len - 1;
              loop acc rest
          | Some pair ->
              let ek, _ = pair in
              if (not !removed) && e.hcode = h && C.equal ek k then (
                removed := true;
                if tbl.upper_len > 0 then tbl.upper_len <- tbl.upper_len - 1;
                loop acc rest)
              else
                loop (e :: acc) rest)
    in
    tbl.buckets.(idx) <- loop [] tbl.buckets.(idx)

  (** [replace tbl k d] updates the newest live entry for [k] in place or inserts [(k, d)].
      @param tbl Weak-key table.
      @param k Key value.
      @param d Replacement data. *)
  let replace (tbl : 'a t) (k : key) (d : 'a) : unit =
    let h, idx = locate tbl k in
    let updated = ref false in
    let rec loop acc = function
      | [] -> List.rev acc
      | e :: rest -> (
          match C.read_cell e.ephem with
          | None ->
              if tbl.upper_len > 0 then tbl.upper_len <- tbl.upper_len - 1;
              loop acc rest
          | Some pair ->
              let ek, _ = pair in
              if (not !updated) && e.hcode = h && C.equal ek k then (
                updated := true;
                C.set_cell_data e.ephem d;
                loop (e :: acc) rest)
              else
                loop (e :: acc) rest)
    in
    let cleaned = loop [] tbl.buckets.(idx) in
    if !updated then
      tbl.buckets.(idx) <- cleaned
    else (
      tbl.buckets.(idx) <- { hcode = h; ephem = C.make_cell k d } :: cleaned;
      tbl.upper_len <- tbl.upper_len + 1;
      maybe_resize tbl)

  (** [copy tbl] clones all live ephemeron cells of [tbl] into an independent table.
      @param tbl Weak-key table to copy.
      @return Cloned table. *)
  let copy (tbl : 'a t) : 'a t =
    let nb = Array.length tbl.buckets in
    let next_b = Array.make nb [] in
    let alive = ref 0 in
    for i = 0 to nb - 1 do
      let rec dup_list acc = function
        | [] -> List.rev acc
        | e :: rest -> (
            match C.clone_cell e.ephem with
            | None -> dup_list acc rest
            | Some c ->
                incr alive;
                dup_list ({ hcode = e.hcode; ephem = c } :: acc) rest)
      in
      next_b.(i) <- dup_list [] tbl.buckets.(i)
    done;
    {
      buckets = next_b;
      upper_len = !alive;
      initial_size = tbl.initial_size;
      seed = tbl.seed;
    }

  (** [iter fn tbl] applies [fn k d] to every live binding in [tbl].
      @param fn Visitor callback.
      @param tbl Weak-key table. *)
  let iter (fn : key -> 'a -> unit) (tbl : 'a t) : unit =
    let snap = tbl.buckets in
    for i = 0 to Array.length snap - 1 do
      List.iter
        (fun e ->
          match C.read_cell e.ephem with
          | Some pair ->
              let k, d = pair in
              fn k d
          | None -> ())
        snap.(i)
    done

  (** [fold fn tbl init] folds [fn k d acc] over every live binding in [tbl].
      @param fn Step function.
      @param tbl Weak-key table.
      @param init Initial accumulator.
      @return Final accumulator. *)
  let fold (fn : key -> 'a -> 'acc -> 'acc) (tbl : 'a t) (init : 'acc) : 'acc =
    let snap = tbl.buckets in
    let acc = ref init in
    for i = 0 to Array.length snap - 1 do
      List.iter
        (fun e ->
          match C.read_cell e.ephem with
          | Some pair ->
              let k, d = pair in
              acc := fn k d !acc
          | None -> ())
        snap.(i)
    done;
    !acc

  (** [filter_map_inplace fn tbl] updates or drops live bindings in place across [tbl].
      @param fn In-place transformer.
      @param tbl Weak-key table. *)
  let filter_map_inplace (fn : key -> 'a -> 'a option) (tbl : 'a t) : unit =
    let alive = ref 0 in
    for i = 0 to Array.length tbl.buckets - 1 do
      let rec loop acc = function
        | [] -> List.rev acc
        | e :: rest -> (
            match C.read_cell e.ephem with
            | None -> loop acc rest
            | Some pair -> (
                let k, d = pair in
                match fn k d with
                | None -> loop acc rest
                | Some nd ->
                    C.set_cell_data e.ephem nd;
                    incr alive;
                    loop (e :: acc) rest))
      in
      tbl.buckets.(i) <- loop [] tbl.buckets.(i)
    done;
    tbl.upper_len <- !alive

  (** [length tbl] returns the upper-bound binding count of [tbl].
      @param tbl Weak-key table.
      @return Upper-bound binding count. *)
  let length (tbl : 'a t) : int = tbl.upper_len

  (** Computes [Hashtbl.statistics] from bucket list lengths.
      @param buckets Array of bucket lists.
      @return [Hashtbl.statistics] record. *)
  let compute_stats (buckets : 'a entry list array) : statistics =
    let nb = Array.length buckets in
    let lens = Array.map List.length buckets in
    let num_bindings = Array.fold_left ( + ) 0 lens in
    let max_bucket_length = Array.fold_left Stdlib.max 0 lens in
    let hist = Array.make (max_bucket_length + 1) 0 in
    for i = 0 to nb - 1 do
      let l = lens.(i) in
      hist.(l) <- hist.(l) + 1
    done;
    {
      num_bindings;
      num_buckets = nb;
      max_bucket_length;
      bucket_histogram = hist;
    }

  (** [stats tbl] returns bucket statistics including uncleaned dead cells.
      @param tbl Weak-key table.
      @return [Hashtbl.statistics] record. *)
  let stats (tbl : 'a t) : statistics = compute_stats tbl.buckets

  (** [stats_alive tbl] cleans dead cells first and returns exact live statistics.
      @param tbl Weak-key table.
      @return Exact live [Hashtbl.statistics] record. *)
  let stats_alive (tbl : 'a t) : statistics =
    clean tbl;
    compute_stats tbl.buckets

  (** [to_seq tbl] lazily traverses live [(k, d)] pairs across [tbl].
      @param tbl Weak-key table.
      @return Lazy sequence of live bindings. *)
  let to_seq (tbl : 'a t) : (key * 'a) Seq.t =
    let snap = tbl.buckets in
    let nb = Array.length snap in
    if nb = 0 then
      Seq.empty
    else
      fun () ->
        let bi = ref 0 in
        let cur = ref snap.(0) in
        let rec pull () =
          match !cur with
          | [] ->
              incr bi;
              if !bi >= nb then
                None
              else (
                cur := snap.(!bi);
                pull ())
          | e :: rest -> (
              cur := rest;
              match C.read_cell e.ephem with
              | Some pair -> Some pair
              | None -> pull ())
        in
        pull

  (** [to_seq_keys tbl] maps [fst] across [to_seq tbl].
      @param tbl Weak-key table.
      @return Sequence of live keys. *)
  let to_seq_keys (tbl : _ t) : key Seq.t = Seq.map fst (to_seq tbl)

  (** [to_seq_values tbl] maps [snd] across [to_seq tbl].
      @param tbl Weak-key table.
      @return Sequence of live values. *)
  let to_seq_values (tbl : 'a t) : 'a Seq.t = Seq.map snd (to_seq tbl)

  (** [add_seq tbl seq] adds every [(k, d)] pair from [seq] into [tbl].
      @param tbl Weak-key table.
      @param seq Source binding sequence. *)
  let add_seq (tbl : 'a t) (seq : (key * 'a) Seq.t) : unit =
    Seq.iter (fun (k, d) -> add tbl k d) seq

  (** [replace_seq tbl seq] replaces every [(k, d)] pair from [seq] in [tbl].
      @param tbl Weak-key table.
      @param seq Source binding sequence. *)
  let replace_seq (tbl : 'a t) (seq : (key * 'a) Seq.t) : unit =
    Seq.iter (fun (k, d) -> replace tbl k d) seq

  (** [of_seq seq] builds a fresh weak-key table populated from [seq].
      @param seq Source binding sequence.
      @return Populated weak-key table. *)
  let of_seq (seq : (key * 'a) Seq.t) : 'a t =
    let tbl = create 16 in
    replace_seq tbl seq;
    tbl
end

(** Adapts a [SeededS] implementation into an unseeded [S] table. *)
module Unseed (T : SeededS) : S with type key = T.key = struct
  (** Key type. *)
  type key = T.key

  (** Table type delegating to [T.t]. *)
  type !'a t = 'a T.t

  (** [create n] delegates to [T.create ~random:false n]. *)
  let create (n : int) : 'a t = T.create ~random:false n

  (** Re-exported [clear]. *)
  let clear = T.clear

  (** Re-exported [reset]. *)
  let reset = T.reset

  (** Re-exported [copy]. *)
  let copy = T.copy

  (** Re-exported [add]. *)
  let add = T.add

  (** Re-exported [remove]. *)
  let remove = T.remove

  (** Re-exported [find]. *)
  let find = T.find

  (** Re-exported [find_opt]. *)
  let find_opt = T.find_opt

  (** Re-exported [find_all]. *)
  let find_all = T.find_all

  (** Re-exported [replace]. *)
  let replace = T.replace

  (** Re-exported [mem]. *)
  let mem = T.mem

  (** Re-exported [iter]. *)
  let iter = T.iter

  (** Re-exported [filter_map_inplace]. *)
  let filter_map_inplace = T.filter_map_inplace

  (** Re-exported [fold]. *)
  let fold = T.fold

  (** Re-exported [length]. *)
  let length = T.length

  (** Re-exported [stats]. *)
  let stats = T.stats

  (** Re-exported [to_seq]. *)
  let to_seq = T.to_seq

  (** Re-exported [to_seq_keys]. *)
  let to_seq_keys = T.to_seq_keys

  (** Re-exported [to_seq_values]. *)
  let to_seq_values = T.to_seq_values

  (** Re-exported [add_seq]. *)
  let add_seq = T.add_seq

  (** Re-exported [replace_seq]. *)
  let replace_seq = T.replace_seq

  (** [of_seq seq] populates an unseeded table from [seq]. *)
  let of_seq (seq : (key * 'a) Seq.t) : 'a t =
    let tbl = create 16 in
    replace_seq tbl seq;
    tbl

  (** Re-exported [clean]. *)
  let clean = T.clean

  (** Re-exported [stats_alive]. *)
  let stats_alive = T.stats_alive
end

(** Single-key (`1`-key) ephemerons and weak-key hash tables. *)
module K1 = struct
  (** 1-key ephemeron handle matching [ephemeron.mli]. *)
  type ('k, 'd) t = [ `Ephem_k1 of ('k * 'd) option ]

  (** Zero-cost projection from [raw_ephem] to {!t}. *)
  external of_raw : raw_ephem -> ('k, 'd) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ephem]. *)
  external to_raw : ('k, 'd) t -> raw_ephem = "%identity"

  (** [create ()] allocates an empty 1-key ephemeron. *)
  let create () : ('k, 'd) t = of_raw (ephem_create 1)

  (** [get_key e] reads key 0 of [e]. *)
  let get_key (e : ('k, 'd) t) : 'k option =
    (Obj.magic (ephem_get_key (to_raw e) 0) : 'k option)

  (** [get_key_copy e] reads a shallow copy of key 0 of [e]. *)
  let get_key_copy (e : ('k, 'd) t) : 'k option =
    (Obj.magic (ephem_get_key_copy (to_raw e) 0) : 'k option)

  (** [set_key e k] sets key 0 of [e] to [k]. *)
  let set_key (e : ('k, 'd) t) (k : 'k) : unit = ephem_set_key (to_raw e) 0 (Obj.repr k)

  (** [unset_key e] clears key 0 of [e]. *)
  let unset_key (e : ('k, 'd) t) : unit = ephem_unset_key (to_raw e) 0

  (** [check_key e] checks liveness of key 0 of [e]. *)
  let check_key (e : ('k, 'd) t) : bool = ephem_check_key (to_raw e) 0

  (** [blit_key src dst] copies key 0 from [src] to [dst]. *)
  let blit_key (src : ('k, _) t) (dst : ('k, _) t) : unit =
    ephem_blit_key (to_raw src) 0 (to_raw dst) 0 1

  (** [get_data e] reads the data slot of [e]. *)
  let get_data (e : ('k, 'd) t) : 'd option =
    (Obj.magic (ephem_get_data (to_raw e)) : 'd option)

  (** [get_data_copy e] reads an undarkened shallow copy of [e]'s data slot. *)
  let get_data_copy (e : ('k, 'd) t) : 'd option =
    (Obj.magic (ephem_get_data_copy (to_raw e)) : 'd option)

  (** [set_data e d] sets the data slot of [e] to [d]. *)
  let set_data (e : ('k, 'd) t) (d : 'd) : unit = ephem_set_data (to_raw e) (Obj.repr d)

  (** [unset_data e] clears the data slot of [e]. *)
  let unset_data (e : ('k, 'd) t) : unit = ephem_unset_data (to_raw e)

  (** [check_data e] checks liveness of [e]'s data slot. *)
  let check_data (e : ('k, 'd) t) : bool = ephem_check_data (to_raw e)

  (** [blit_data src dst] copies the data slot from [src] to [dst]. *)
  let blit_data (src : (_, 'd) t) (dst : (_, 'd) t) : unit =
    ephem_blit_data (to_raw src) (to_raw dst)

  (** [make k d] allocates and initializes a 1-key ephemeron with [k] and [d]. *)
  let make (k : 'k) (d : 'd) : ('k, 'd) t =
    let e = create () in
    set_data e d;
    set_key e k;
    e

  (** [query e k] returns [Some d] iff [e]'s live key is physically [k]. *)
  let query (e : ('k, 'd) t) (k : 'k) : 'd option =
    match get_key e with
    | Some ek when ek == k -> get_data e
    | _ -> None

  (** Non-shadowed alias for {!make} used inside {!Bucket}. *)
  let make_ephem : 'k -> 'd -> ('k, 'd) t = make

  (** Mutable bag of 1-key ephemerons. *)
  module Bucket = struct
    (** List-backed mutable bucket of 1-key ephemerons. *)
    type nonrec ('k, 'd) t = ('k, 'd) t list ref

    (** [make ()] creates an empty bucket. *)
    let make () : ('k, 'd) t = ref []

    (** [add b k d] prepends [make_ephem k d] onto [b]. *)
    let add (b : ('k, 'd) t) (k : 'k) (d : 'd) : unit = b := make_ephem k d :: !b

    (** [remove b k] drops the newest live entry physically matching [k]. *)
    let remove (b : ('k, 'd) t) (k : 'k) : unit =
      let done_flag = ref false in
      let rec loop acc = function
        | [] -> List.rev acc
        | e :: rest ->
            if not (check_key e && check_data e) then
              loop acc rest
            else if (not !done_flag) && (match get_key e with Some ek -> ek == k | None -> false)
            then (
              done_flag := true;
              loop acc rest)
            else
              loop (e :: acc) rest
      in
      b := loop [] !b

    (** [find b k] returns the newest data physically associated with [k]. *)
    let find (b : ('k, 'd) t) (k : 'k) : 'd option =
      let rec loop = function
        | [] -> None
        | e :: rest -> (
            match query e k with
            | Some _ as ok -> ok
            | None -> loop rest)
      in
      loop !b

    (** [length b] counts live ephemerons in [b]. *)
    let length (b : ('k, 'd) t) : int =
      let alive = List.filter (fun e -> check_key e && check_data e) !b in
      b := alive;
      List.length alive

    (** [clear b] empties [b]. *)
    let clear (b : ('k, 'd) t) : unit = b := []
  end

  (** Seeded weak-key hash table functor for 1-key ephemerons. *)
  module MakeSeeded (H : Hashtbl.SeededHashedType) =
    MakeTable (struct
      type key = H.t
      type 'a cell = raw_ephem

      let make_cell k d = to_raw (make k d)

      let read_cell rc =
        let c = of_raw rc in
        match (get_key c, get_data c) with
        | Some k, Some d -> Some (k, d)
        | _ -> None

      let is_alive rc =
        let c = of_raw rc in
        check_key c && check_data c

      let set_cell_data rc d = set_data (of_raw rc) d

      let clone_cell rc =
        match read_cell rc with
        | Some pair ->
            let k, d = pair in
            Some (to_raw (make k d))
        | None -> None

      let equal = H.equal
      let seeded_hash = H.seeded_hash
    end)

  (** Unseeded weak-key hash table functor for 1-key ephemerons. *)
  module Make (H : Hashtbl.HashedType) : S with type key = H.t = struct
    module SeededH = struct
      type t = H.t
      let equal = H.equal
      let seeded_hash _ x = H.hash x
    end
    module Base = MakeSeeded (SeededH)
    include Unseed (Base)
  end
end

(** Two-key (`2`-key) conjunctive ephemerons and weak-key hash tables. *)
module K2 = struct
  (** 2-key ephemeron handle matching [ephemeron.mli]. *)
  type ('k1, 'k2, 'd) t = [ `Ephem_k2 of ('k1 * 'k2 * 'd) option ]

  (** Zero-cost projection from [raw_ephem] to {!t}. *)
  external of_raw : raw_ephem -> ('k1, 'k2, 'd) t = "%identity"

  (** Zero-cost projection from {!t} to [raw_ephem]. *)
  external to_raw : ('k1, 'k2, 'd) t -> raw_ephem = "%identity"

  (** [create ()] allocates an empty 2-key ephemeron. *)
  let create () : ('k1, 'k2, 'd) t = of_raw (ephem_create 2)

  (** [get_key1 e] reads key 0 of [e]. *)
  let get_key1 (e : ('k1, 'k2, 'd) t) : 'k1 option =
    (Obj.magic (ephem_get_key (to_raw e) 0) : 'k1 option)

  (** [get_key1_copy e] reads a shallow copy of key 0 of [e]. *)
  let get_key1_copy (e : ('k1, 'k2, 'd) t) : 'k1 option =
    (Obj.magic (ephem_get_key_copy (to_raw e) 0) : 'k1 option)

  (** [set_key1 e k1] sets key 0 of [e]. *)
  let set_key1 (e : ('k1, 'k2, 'd) t) (k1 : 'k1) : unit =
    ephem_set_key (to_raw e) 0 (Obj.repr k1)

  (** [unset_key1 e] clears key 0 of [e]. *)
  let unset_key1 (e : ('k1, 'k2, 'd) t) : unit = ephem_unset_key (to_raw e) 0

  (** [check_key1 e] checks liveness of key 0 of [e]. *)
  let check_key1 (e : ('k1, 'k2, 'd) t) : bool = ephem_check_key (to_raw e) 0

  (** [get_key2 e] reads key 1 of [e]. *)
  let get_key2 (e : ('k1, 'k2, 'd) t) : 'k2 option =
    (Obj.magic (ephem_get_key (to_raw e) 1) : 'k2 option)

  (** [get_key2_copy e] reads a shallow copy of key 1 of [e]. *)
  let get_key2_copy (e : ('k1, 'k2, 'd) t) : 'k2 option =
    (Obj.magic (ephem_get_key_copy (to_raw e) 1) : 'k2 option)

  (** [set_key2 e k2] sets key 1 of [e]. *)
  let set_key2 (e : ('k1, 'k2, 'd) t) (k2 : 'k2) : unit =
    ephem_set_key (to_raw e) 1 (Obj.repr k2)

  (** [unset_key2 e] clears key 1 of [e]. *)
  let unset_key2 (e : ('k1, 'k2, 'd) t) : unit = ephem_unset_key (to_raw e) 1

  (** [check_key2 e] checks liveness of key 1 of [e]. *)
  let check_key2 (e : ('k1, 'k2, 'd) t) : bool = ephem_check_key (to_raw e) 1

  (** [blit_key1 src dst] copies key 0 from [src] to [dst]. *)
  let blit_key1 (src : ('k1, _, _) t) (dst : ('k1, _, _) t) : unit =
    ephem_blit_key (to_raw src) 0 (to_raw dst) 0 1

  (** [blit_key2 src dst] copies key 1 from [src] to [dst]. *)
  let blit_key2 (src : (_, 'k2, _) t) (dst : (_, 'k2, _) t) : unit =
    ephem_blit_key (to_raw src) 1 (to_raw dst) 1 1

  (** [blit_key12 src dst] copies both keys from [src] to [dst]. *)
  let blit_key12 (src : ('k1, 'k2, _) t) (dst : ('k1, 'k2, _) t) : unit =
    ephem_blit_key (to_raw src) 0 (to_raw dst) 0 2

  (** [get_data e] reads the data slot of [e]. *)
  let get_data (e : ('k1, 'k2, 'd) t) : 'd option =
    (Obj.magic (ephem_get_data (to_raw e)) : 'd option)

  (** [get_data_copy e] reads a shallow copy of [e]'s data slot. *)
  let get_data_copy (e : ('k1, 'k2, 'd) t) : 'd option =
    (Obj.magic (ephem_get_data_copy (to_raw e)) : 'd option)

  (** [set_data e d] sets the data slot of [e]. *)
  let set_data (e : ('k1, 'k2, 'd) t) (d : 'd) : unit =
    ephem_set_data (to_raw e) (Obj.repr d)

  (** [unset_data e] clears the data slot of [e]. *)
  let unset_data (e : ('k1, 'k2, 'd) t) : unit = ephem_unset_data (to_raw e)

  (** [check_data e] checks liveness of [e]'s data slot. *)
  let check_data (e : ('k1, 'k2, 'd) t) : bool = ephem_check_data (to_raw e)

  (** [blit_data src dst] copies the data slot from [src] to [dst]. *)
  let blit_data (src : (_, _, 'd) t) (dst : (_, _, 'd) t) : unit =
    ephem_blit_data (to_raw src) (to_raw dst)

  (** [make k1 k2 d] allocates and initializes a 2-key ephemeron with [k1], [k2], and [d]. *)
  let make (k1 : 'k1) (k2 : 'k2) (d : 'd) : ('k1, 'k2, 'd) t =
    let e = create () in
    set_data e d;
    set_key1 e k1;
    set_key2 e k2;
    e

  (** [query e k1 k2] returns [Some d] iff [e]'s live keys are physically [k1] and [k2]. *)
  let query (e : ('k1, 'k2, 'd) t) (k1 : 'k1) (k2 : 'k2) : 'd option =
    match (get_key1 e, get_key2 e) with
    | Some ek1, Some ek2 when ek1 == k1 && ek2 == k2 -> get_data e
    | _ -> None

  (** Non-shadowed alias for {!make} used inside {!Bucket}. *)
  let make_ephem : 'k1 -> 'k2 -> 'd -> ('k1, 'k2, 'd) t = make

  (** Mutable bag of 2-key ephemerons. *)
  module Bucket = struct
    (** List-backed mutable bucket of 2-key ephemerons. *)
    type nonrec ('k1, 'k2, 'd) t = ('k1, 'k2, 'd) t list ref

    (** [make ()] creates an empty 2-key bucket. *)
    let make () : ('k1, 'k2, 'd) t = ref []

    (** [add b k1 k2 d] prepends [make_ephem k1 k2 d] onto [b]. *)
    let add (b : ('k1, 'k2, 'd) t) (k1 : 'k1) (k2 : 'k2) (d : 'd) : unit =
      b := make_ephem k1 k2 d :: !b

    (** [remove b k1 k2] drops the newest live entry physically matching [(k1, k2)]. *)
    let remove (b : ('k1, 'k2, 'd) t) (k1 : 'k1) (k2 : 'k2) : unit =
      let done_flag = ref false in
      let rec loop acc = function
        | [] -> List.rev acc
        | e :: rest ->
            if not (check_key1 e && check_key2 e && check_data e) then
              loop acc rest
            else if
              (not !done_flag)
              &&
              match (get_key1 e, get_key2 e) with
              | Some a, Some b_k -> a == k1 && b_k == k2
              | _ -> false
            then (
              done_flag := true;
              loop acc rest)
            else
              loop (e :: acc) rest
      in
      b := loop [] !b

    (** [find b k1 k2] returns the newest data physically bound to [k1] and [k2]. *)
    let find (b : ('k1, 'k2, 'd) t) (k1 : 'k1) (k2 : 'k2) : 'd option =
      let rec loop = function
        | [] -> None
        | e :: rest -> (
            match query e k1 k2 with
            | Some _ as ok -> ok
            | None -> loop rest)
      in
      loop !b

    (** [length b] counts live 2-key ephemerons in [b]. *)
    let length (b : ('k1, 'k2, 'd) t) : int =
      let alive = List.filter (fun e -> check_key1 e && check_key2 e && check_data e) !b in
      b := alive;
      List.length alive

    (** [clear b] empties [b]. *)
    let clear (b : ('k1, 'k2, 'd) t) : unit = b := []
  end

  (** Seeded 2-key weak hash table functor. *)
  module MakeSeeded
      (H1 : Hashtbl.SeededHashedType)
      (H2 : Hashtbl.SeededHashedType) =
    MakeTable (struct
      type key = H1.t * H2.t
      type 'a cell = raw_ephem

      let make_cell (k1, k2) d = to_raw (make k1 k2 d)

      let read_cell rc =
        let c = of_raw rc in
        match (get_key1 c, get_key2 c, get_data c) with
        | Some k1, Some k2, Some d -> Some ((k1, k2), d)
        | _ -> None

      let is_alive rc =
        let c = of_raw rc in
        check_key1 c && check_key2 c && check_data c

      let set_cell_data rc d = set_data (of_raw rc) d

      let clone_cell rc =
        match read_cell rc with
        | Some pair ->
            let kk, d = pair in
            let k1, k2 = kk in
            Some (to_raw (make k1 k2 d))
        | None -> None

      let equal (a1, a2) (b1, b2) = H1.equal a1 b1 && H2.equal a2 b2

      let seeded_hash sd (k1, k2) =
        let h1 = H1.seeded_hash sd k1 in
        H2.seeded_hash h1 k2
    end)

  (** Unseeded 2-key weak hash table functor. *)
  module Make (H1 : Hashtbl.HashedType) (H2 : Hashtbl.HashedType) :
    S with type key = H1.t * H2.t = struct
    module S1 = struct
      type t = H1.t
      let equal = H1.equal
      let seeded_hash _ x = H1.hash x
    end
    module S2 = struct
      type t = H2.t
      let equal = H2.equal
      let seeded_hash sd x = sd * 65599 + H2.hash x
    end
    module Base = MakeSeeded (S1) (S2)
    include Unseed (Base)
  end
end

(** Arity-[n] conjunctive ephemerons and weak-key hash tables. *)
module Kn = struct
  (** [n]-key ephemeron backed by [raw_ephem]. *)
  type ('k, 'd) t = raw_ephem

  (** [create n] validates [n] and allocates an [n]-key ephemeron. *)
  let create (n : int) : ('k, 'd) t =
    if n < 0 || n > Sys.max_array_length - ephem_offset then
      invalid_arg "Ephemeron.Kn.create";
    ephem_create n

  (** Validates 0-based key index [i] against [ephem_num_keys e]. *)
  let check_idx (fn_name : string) (e : ('k, 'd) t) (i : int) : unit =
    if i < 0 || i >= ephem_num_keys e then invalid_arg fn_name

  (** [get_key e i] bounds-checks [i] and reads key [i]. *)
  let get_key (e : ('k, 'd) t) (i : int) : 'k option =
    check_idx "Ephemeron.Kn.get_key" e i;
    (Obj.magic (ephem_get_key e i) : 'k option)

  (** [get_key_copy e i] bounds-checks [i] and reads a shallow copy of key [i]. *)
  let get_key_copy (e : ('k, 'd) t) (i : int) : 'k option =
    check_idx "Ephemeron.Kn.get_key_copy" e i;
    (Obj.magic (ephem_get_key_copy e i) : 'k option)

  (** [set_key e i k] bounds-checks [i] and sets key [i] to [k]. *)
  let set_key (e : ('k, 'd) t) (i : int) (k : 'k) : unit =
    check_idx "Ephemeron.Kn.set_key" e i;
    ephem_set_key e i (Obj.repr k)

  (** [unset_key e i] bounds-checks [i] and clears key [i]. *)
  let unset_key (e : ('k, 'd) t) (i : int) : unit =
    check_idx "Ephemeron.Kn.unset_key" e i;
    ephem_unset_key e i

  (** [check_key e i] bounds-checks [i] and checks liveness of key [i]. *)
  let check_key (e : ('k, 'd) t) (i : int) : bool =
    check_idx "Ephemeron.Kn.check_key" e i;
    ephem_check_key e i

  (** [blit_key src srcoff dst dstoff len] bounds-checks both ranges and blits [len] keys. *)
  let blit_key
      (src : ('k, _) t)
      (srcoff : int)
      (dst : ('k, _) t)
      (dstoff : int)
      (len : int) : unit =
    let slen = ephem_num_keys src in
    let dlen = ephem_num_keys dst in
    if len < 0 || srcoff < 0 || srcoff > slen - len || dstoff < 0 || dstoff > dlen - len then
      invalid_arg "Ephemeron.Kn.blit_key";
    if len > 0 then ephem_blit_key src srcoff dst dstoff len

  (** [get_data e] reads the data slot of [e]. *)
  let get_data (e : ('k, 'd) t) : 'd option = (Obj.magic (ephem_get_data e) : 'd option)

  (** [get_data_copy e] reads a shallow copy of [e]'s data slot. *)
  let get_data_copy (e : ('k, 'd) t) : 'd option =
    (Obj.magic (ephem_get_data_copy e) : 'd option)

  (** [set_data e d] sets the data slot of [e] to [d]. *)
  let set_data (e : ('k, 'd) t) (d : 'd) : unit = ephem_set_data e (Obj.repr d)

  (** [unset_data e] clears the data slot of [e]. *)
  let unset_data (e : ('k, 'd) t) : unit = ephem_unset_data e

  (** [check_data e] checks liveness of [e]'s data slot. *)
  let check_data (e : ('k, 'd) t) : bool = ephem_check_data e

  (** [blit_data src dst] copies the data slot from [src] to [dst]. *)
  let blit_data (src : ('k, 'd) t) (dst : ('k, 'd) t) : unit = ephem_blit_data src dst

  (** [make keys d] allocates an [Array.length keys]-key ephemeron populated with [keys] and [d]. *)
  let make (keys : 'k array) (d : 'd) : ('k, 'd) t =
    let n = Array.length keys in
    let e = create n in
    set_data e d;
    for i = 0 to n - 1 do
      ephem_set_key e i (Obj.repr keys.(i))
    done;
    e

  (** [query e keys] returns [Some d] iff [e] has [Array.length keys] live keys physically matching [keys]. *)
  let query (e : ('k, 'd) t) (keys : 'k array) : 'd option =
    let n = Array.length keys in
    if ephem_num_keys e <> n then
      None
    else
      let rec all_match i =
        if i >= n then
          get_data e
        else
          match (Obj.magic (ephem_get_key e i) : 'k option) with
          | Some ek when ek == keys.(i) -> all_match (i + 1)
          | _ -> None
      in
      all_match 0

  (** Checks whether all keys and data of [e] are currently live. *)
  let all_alive (e : ('k, 'd) t) : bool =
    if not (check_data e) then
      false
    else
      let n = ephem_num_keys e in
      let rec loop i = if i >= n then true else ephem_check_key e i && loop (i + 1) in
      loop 0

  (** Reads all live keys and data of [e] as [Some (keys, d)] or [None]. *)
  let read_all (e : ('k, 'd) t) : ('k array * 'd) option =
    match get_data e with
    | None -> None
    | Some d ->
        let n = ephem_num_keys e in
        if n = 0 then
          Some ([||], d)
        else (
          match (Obj.magic (ephem_get_key e 0) : 'k option) with
          | None -> None
          | Some k0 ->
              let arr = Array.make n k0 in
              let rec fill i =
                if i >= n then
                  Some (arr, d)
                else
                  match (Obj.magic (ephem_get_key e i) : 'k option) with
                  | None -> None
                  | Some ki ->
                      arr.(i) <- ki;
                      fill (i + 1)
              in
              fill 1)

  (** Non-shadowed alias for {!make} used inside {!Bucket}. *)
  let make_ephem : 'k array -> 'd -> ('k, 'd) t = make

  (** Mutable bag of [n]-key ephemerons. *)
  module Bucket = struct
    (** List-backed mutable bucket of [n]-key ephemerons. *)
    type nonrec ('k, 'd) t = ('k, 'd) t list ref

    (** [make ()] creates an empty [n]-key bucket. *)
    let make () : ('k, 'd) t = ref []

    (** [add b keys d] prepends [make_ephem keys d] onto [b]. *)
    let add (b : ('k, 'd) t) (keys : 'k array) (d : 'd) : unit =
      b := make_ephem keys d :: !b

    (** [remove b keys] drops the newest live entry physically matching [keys]. *)
    let remove (b : ('k, 'd) t) (keys : 'k array) : unit =
      let done_flag = ref false in
      let rec loop acc = function
        | [] -> List.rev acc
        | e :: rest ->
            if not (all_alive e) then
              loop acc rest
            else if (not !done_flag) && Option.is_some (query e keys) then (
              done_flag := true;
              loop acc rest)
            else
              loop (e :: acc) rest
      in
      b := loop [] !b

    (** [find b keys] finds the newest data physically bound to [keys]. *)
    let find (b : ('k, 'd) t) (keys : 'k array) : 'd option =
      let rec loop = function
        | [] -> None
        | e :: rest -> (
            match query e keys with
            | Some _ as ok -> ok
            | None -> loop rest)
      in
      loop !b

    (** [length b] counts live [n]-key ephemerons in [b]. *)
    let length (b : ('k, 'd) t) : int =
      let alive = List.filter all_alive !b in
      b := alive;
      List.length alive

    (** [clear b] empties [b]. *)
    let clear (b : ('k, 'd) t) : unit = b := []
  end

  (** Seeded [n]-key weak hash table functor. *)
  module MakeSeeded (H : Hashtbl.SeededHashedType) =
    MakeTable (struct
      type key = H.t array
      type 'a cell = (H.t, 'a) t

      let make_cell keys d = make keys d
      let read_cell c = read_all c
      let is_alive c = all_alive c
      let set_cell_data c d = set_data c d

      let clone_cell c =
        match read_all c with
        | Some pair ->
            let ks, d = pair in
            Some (make ks d)
        | None -> None

      let equal a b =
        let na = Array.length a in
        let nb = Array.length b in
        if na <> nb then
          false
        else
          let rec loop i = if i >= na then true else H.equal a.(i) b.(i) && loop (i + 1) in
          loop 0

      let seeded_hash sd ks =
        let h = ref sd in
        for i = 0 to Array.length ks - 1 do
          h := H.seeded_hash !h ks.(i)
        done;
        !h
    end)

  (** Unseeded [n]-key weak hash table functor. *)
  module Make (H : Hashtbl.HashedType) : S with type key = H.t array = struct
    module SeededH = struct
      type t = H.t
      let equal = H.equal
      let seeded_hash sd x = sd * 65599 + H.hash x
    end
    module Base = MakeSeeded (SeededH)
    include Unseed (Base)
  end
end
