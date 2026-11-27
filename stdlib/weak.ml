(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Weak] — [olang-rt] weak-array primitives
    (`caml_weak_*`) and bucketed weak hash-consing sets ([Make]). *)

(** Mutable array of weak references backed by an [olang-rt] ephemeron/weak block (`2` header words + `len` key slots). *)
type !'a t = [ `Weak_t of 'a option ]

(** Reserved ephemeron data+link prefix words in [olang-rt]'s weak block layout (`2`). *)
let additional_values : int = 2

(** Allocates a raw weak block with [len] user weak slots in [olang-rt].
    @param len Validated non-negative slot count.
    @return Allocated weak array. *)
external raw_create : int -> 'a t = "caml_weak_create"

(** Writes [el] into validated 0-based weak slot [n] of [ar].
    @param ar Target weak array.
    @param n Validated slot index.
    @param el Optional target value. *)
external raw_set : 'a t -> int -> 'a option -> unit = "caml_weak_set"

(** Reads strong [Some v] or [None] from validated weak slot [n] of [ar].
    @param ar Source weak array.
    @param n Validated slot index.
    @return Optional strong reference. *)
external raw_get : 'a t -> int -> 'a option = "caml_weak_get"

(** Reads a shallow copy from validated weak slot [n] of [ar] without darkening the target.
    @param ar Source weak array.
    @param n Validated slot index.
    @return Optional shallow copy. *)
external raw_get_copy : 'a t -> int -> 'a option = "caml_weak_get_copy"

(** Checks liveness of validated weak slot [n] of [ar] without creating a strong reference.
    @param ar Source weak array.
    @param n Validated slot index.
    @return [true] if populated, [false] if cleared. *)
external raw_check : 'a t -> int -> bool = "caml_weak_check"

(** Copies [len] weak slots from [src[srcoff..]] to [dst[dstoff..]] in [olang-rt].
    @param src Source weak array.
    @param srcoff Validated source offset.
    @param dst Destination weak array.
    @param dstoff Validated destination offset.
    @param len Validated slot count. *)
external raw_blit : 'a t -> int -> 'a t -> int -> int -> unit = "caml_weak_blit"

(** [length ar] returns the number of user weak slots in [ar].
    @param ar Weak array.
    @return User slot count (`>= 0`). *)
let length (ar : 'a t) : int =
  let wosize = Obj.size (Obj.repr ar) in
  if wosize <= additional_values then 0 else wosize - additional_values

(** [create len] validates [len] and allocates a weak array via [raw_create].
    @param len Requested slot count.
    @return Allocated weak array. *)
let create (len : int) : 'a t =
  if len < 0 || len > Sys.max_array_length - additional_values then
    invalid_arg "Weak.create";
  raw_create len

(** [set ar n el] bounds-checks [n] and stores [el] into [ar].
    @param ar Target weak array.
    @param n Zero-based slot index.
    @param el Optional target value. *)
let set (ar : 'a t) (n : int) (el : 'a option) : unit =
  if n < 0 || n >= length ar then invalid_arg "Weak.set";
  raw_set ar n el

(** [get ar n] bounds-checks [n] and reads strong [Some v] or [None] from [ar].
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return Optional strong target value. *)
let get (ar : 'a t) (n : int) : 'a option =
  if n < 0 || n >= length ar then invalid_arg "Weak.get";
  raw_get ar n

(** [get_copy ar n] bounds-checks [n] and returns an undarkened shallow copy if live.
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return Optional shallow copy. *)
let get_copy (ar : 'a t) (n : int) : 'a option =
  if n < 0 || n >= length ar then invalid_arg "Weak.get_copy";
  raw_get_copy ar n

(** [check ar n] bounds-checks [n] and tests whether slot [n] is currently live.
    @param ar Source weak array.
    @param n Zero-based slot index.
    @return [true] if live, [false] otherwise. *)
let check (ar : 'a t) (n : int) : bool =
  if n < 0 || n >= length ar then invalid_arg "Weak.check";
  raw_check ar n

(** [fill ar ofs len el] bounds-checks `[ofs .. ofs + len)` and fills each slot with [el].
    @param ar Target weak array.
    @param ofs Starting slot index.
    @param len Slot count.
    @param el Optional target value. *)
let fill (ar : 'a t) (ofs : int) (len : int) (el : 'a option) : unit =
  let total = length ar in
  if ofs < 0 || len < 0 || ofs > total - len then
    invalid_arg "Weak.fill";
  for i = ofs to ofs + len - 1 do
    raw_set ar i el
  done

(** [blit src srcoff dst dstoff len] bounds-checks both ranges and delegates to [raw_blit].
    @param src Source weak array.
    @param srcoff Source offset.
    @param dst Destination weak array.
    @param dstoff Destination offset.
    @param len Slot count. *)
let blit (src : 'a t) (srcoff : int) (dst : 'a t) (dstoff : int) (len : int) : unit =
  let slen = length src in
  let dlen = length dst in
  if len < 0 || srcoff < 0 || srcoff > slen - len || dstoff < 0 || dstoff > dlen - len then
    invalid_arg "Weak.blit";
  if len > 0 then raw_blit src srcoff dst dstoff len

(** Output signature of [Weak.Make]. *)
module type S = sig
  (** Element type stored weakly in the hash set. *)
  type data

  (** Mutable weak hash set of [data] elements. *)
  type t

  (** [create sz] allocates an empty weak hash set with capacity hint [sz]. *)
  val create : int -> t

  (** [clear tbl] empties [tbl]. *)
  val clear : t -> unit

  (** [merge tbl x] canonicalizes [x] in [tbl]. *)
  val merge : t -> data -> data

  (** [add tbl x] inserts [x] into [tbl]. *)
  val add : t -> data -> unit

  (** [remove tbl x] removes one matching binding from [tbl]. *)
  val remove : t -> data -> unit

  (** [find tbl x] finds a matching live element or raises [Not_found]. *)
  val find : t -> data -> data

  (** [find_opt tbl x] returns [Some d] if found or [None]. *)
  val find_opt : t -> data -> data option

  (** [find_all tbl x] lists all live elements equal to [x]. *)
  val find_all : t -> data -> data list

  (** [mem tbl x] checks membership of [x] in [tbl]. *)
  val mem : t -> data -> bool

  (** [iter fn tbl] visits every live element in [tbl]. *)
  val iter : (data -> unit) -> t -> unit

  (** [fold fn tbl init] folds over every live element in [tbl]. *)
  val fold : (data -> 'acc -> 'acc) -> t -> 'acc -> 'acc

  (** [count tbl] counts live elements in [tbl]. *)
  val count : t -> int

  (** [stats tbl] returns bucket occupancy statistics for [tbl]. *)
  val stats : t -> int * int * int * int * int * int
end

(** Non-shadowed alias for outer {!create} used inside {!Make}. *)
let weak_create : int -> 'a t = create

(** Functor constructing a weak hash-consing set over [H]. *)
module Make (H : Hashtbl.HashedType) = struct
  (** Element type stored weakly in each bucket. *)
  type data = H.t

  (** Single weak bucket storing parallel cached hashes and weak element pointers. *)
  type bucket = {
    mutable hashes : int array;
    mutable values : data t;
  }

  (** Dynamic power-of-two array of weak buckets. *)
  type t = {
    mutable buckets : bucket array;
    mutable live_estimate : int;
  }

  (** Shared empty weak bucket avoiding allocation for unpopulated hash slots. *)
  let empty_bucket () : bucket = { hashes = [||]; values = weak_create 0 }

  (** Rounds [n] up to a power of two in [[8, 1 lsl 24]].
      @param n Requested bucket count.
      @return Power-of-two bucket count. *)
  let norm_pow2 (n : int) : int =
    let target = if n < 8 then 8 else if n > 1 lsl 24 then 1 lsl 24 else n in
    let rec loop p = if p >= target then p else loop (p * 2) in
    loop 8

  (** Masks raw hash [h] to a non-negative 62-bit integer.
      @param x Element to hash.
      @return Non-negative hash code. *)
  let safe_hash (x : data) : int = H.hash x land (-1 lsr 1)

  (** [create sz] allocates a fresh weak hash set with [norm_pow2 sz] empty buckets.
      @param sz Initial size hint.
      @return Empty weak hash set. *)
  let create (sz : int) : t =
    let nb = norm_pow2 sz in
    { buckets = Array.init nb (fun _ -> empty_bucket ()); live_estimate = 0 }

  (** [clear tbl] resets all buckets in [tbl] to empty.
      @param tbl Weak hash set. *)
  let clear (tbl : t) : unit =
    let nb = Array.length tbl.buckets in
    for i = 0 to nb - 1 do
      tbl.buckets.(i) <- empty_bucket ()
    done;
    tbl.live_estimate <- 0

  (** Inserts [(h, d)] into [b], reusing any dead weak slot first before growing [b].
      @param b Target weak bucket.
      @param h Precomputed non-negative hash of [d].
      @param d Element to store.
      @return [true] if capacity grew or a fresh slot was populated. *)
  let bucket_insert (b : bucket) (h : int) (d : data) : unit =
    let len = length b.values in
    let rec find_free i =
      if i >= len then -1 else if not (check b.values i) then i else find_free (i + 1)
    in
    let slot = find_free 0 in
    if slot >= 0 then (
      b.hashes.(slot) <- h;
      set b.values slot (Some d))
    else (
      let new_len = if len = 0 then 4 else len * 2 in
      let new_hashes = Array.make new_len 0 in
      let new_vals = weak_create new_len in
      let out_idx = ref 0 in
      for i = 0 to len - 1 do
        if check b.values i then (
          let k = !out_idx in
          new_hashes.(k) <- b.hashes.(i);
          blit b.values i new_vals k 1;
          incr out_idx)
      done;
      let ins = !out_idx in
      new_hashes.(ins) <- h;
      set new_vals ins (Some d);
      b.hashes <- new_hashes;
      b.values <- new_vals)

  (** Doubles [tbl.buckets] when [tbl.live_estimate] exceeds twice the bucket array length.
      @param tbl Weak hash set to resize if needed. *)
  let maybe_resize (tbl : t) : unit =
    let old_nb = Array.length tbl.buckets in
    if tbl.live_estimate > old_nb * 2 && old_nb < 1 lsl 24 then (
      let new_nb = old_nb * 2 in
      let mask = new_nb - 1 in
      let next_buckets = Array.init new_nb (fun _ -> empty_bucket ()) in
      let alive = ref 0 in
      for bi = 0 to old_nb - 1 do
        let b = tbl.buckets.(bi) in
        let blen = length b.values in
        for si = 0 to blen - 1 do
          match get b.values si with
          | None -> ()
          | Some v ->
              let h = b.hashes.(si) in
              bucket_insert next_buckets.(h land mask) h v;
              incr alive
        done
      done;
      tbl.buckets <- next_buckets;
      tbl.live_estimate <- !alive)

  (** Selects the bucket for hash [h] in [tbl].
      @param tbl Weak hash set.
      @param h Non-negative hash code.
      @return Matching [bucket]. *)
  let bucket_for (tbl : t) (h : int) : bucket =
    tbl.buckets.(h land (Array.length tbl.buckets - 1))

  (** [add tbl x] inserts [x] into its hash bucket and triggers resize if needed.
      @param tbl Weak hash set.
      @param x Element to insert. *)
  let add (tbl : t) (x : data) : unit =
    let h = safe_hash x in
    bucket_insert (bucket_for tbl h) h x;
    tbl.live_estimate <- tbl.live_estimate + 1;
    maybe_resize tbl

  (** [find_opt tbl x] scans [x]'s bucket for a live element equal to [x].
      @param tbl Weak hash set.
      @param x Probe element.
      @return [Some v] if found, [None] otherwise. *)
  let find_opt (tbl : t) (x : data) : data option =
    let h = safe_hash x in
    let b = bucket_for tbl h in
    let len = length b.values in
    let rec loop i =
      if i >= len then
        None
      else if b.hashes.(i) = h then
        match get b.values i with
        | Some v when H.equal v x -> Some v
        | _ -> loop (i + 1)
      else
        loop (i + 1)
    in
    loop 0

  (** [find tbl x] unwraps [find_opt tbl x] or raises [Not_found].
      @param tbl Weak hash set.
      @param x Probe element.
      @return Matching live element. *)
  let find (tbl : t) (x : data) : data =
    match find_opt tbl x with
    | Some v -> v
    | None -> raise Not_found

  (** [merge tbl x] returns an existing equal element or inserts and returns [x].
      @param tbl Weak hash set.
      @param x Candidate element.
      @return Canonicalized element. *)
  let merge (tbl : t) (x : data) : data =
    match find_opt tbl x with
    | Some existing -> existing
    | None ->
        add tbl x;
        x

  (** [remove tbl x] clears the first live slot equal to [x] in [x]'s bucket.
      @param tbl Weak hash set.
      @param x Element to remove. *)
  let remove (tbl : t) (x : data) : unit =
    let h = safe_hash x in
    let b = bucket_for tbl h in
    let len = length b.values in
    let rec loop i =
      if i < len then
        if b.hashes.(i) = h then (
          match get b.values i with
          | Some v when H.equal v x ->
              set b.values i None;
              if tbl.live_estimate > 0 then tbl.live_estimate <- tbl.live_estimate - 1
          | _ -> loop (i + 1))
        else
          loop (i + 1)
    in
    loop 0

  (** [find_all tbl x] collects all live elements equal to [x] in [tbl].
      @param tbl Weak hash set.
      @param x Probe element.
      @return List of matching live elements. *)
  let find_all (tbl : t) (x : data) : data list =
    let h = safe_hash x in
    let b = bucket_for tbl h in
    let len = length b.values in
    let acc = ref [] in
    for i = len - 1 downto 0 do
      if b.hashes.(i) = h then
        match get b.values i with
        | Some v when H.equal v x -> acc := v :: !acc
        | _ -> ()
    done;
    !acc

  (** [mem tbl x] checks whether [find_opt tbl x] returns [Some _].
      @param tbl Weak hash set.
      @param x Probe element.
      @return [true] if present, [false] otherwise. *)
  let mem (tbl : t) (x : data) : bool =
    match find_opt tbl x with
    | Some _ -> true
    | None -> false

  (** [iter fn tbl] applies [fn] to every live element across all buckets of [tbl].
      @param fn Visitor callback.
      @param tbl Weak hash set. *)
  let iter (fn : data -> unit) (tbl : t) : unit =
    let snap = tbl.buckets in
    for bi = 0 to Array.length snap - 1 do
      let b = snap.(bi) in
      let blen = length b.values in
      for si = 0 to blen - 1 do
        match get b.values si with
        | Some v -> fn v
        | None -> ()
      done
    done

  (** [fold fn tbl init] folds [fn] over every live element across all buckets of [tbl].
      @param fn Step function.
      @param tbl Weak hash set.
      @param init Initial accumulator.
      @return Final accumulator. *)
  let fold (fn : data -> 'acc -> 'acc) (tbl : t) (init : 'acc) : 'acc =
    let snap = tbl.buckets in
    let acc = ref init in
    for bi = 0 to Array.length snap - 1 do
      let b = snap.(bi) in
      let blen = length b.values in
      for si = 0 to blen - 1 do
        match get b.values si with
        | Some v -> acc := fn v !acc
        | None -> ()
      done
    done;
    !acc

  (** Counts live slots inside a single bucket [b].
      @param b Weak bucket.
      @return Number of live weak references in [b]. *)
  let bucket_live_count (b : bucket) : int =
    let blen = length b.values in
    let n = ref 0 in
    for i = 0 to blen - 1 do
      if check b.values i then incr n
    done;
    !n

  (** [count tbl] sums live elements across all buckets of [tbl].
      @param tbl Weak hash set.
      @return Exact count of live elements. *)
  let count (tbl : t) : int =
    let total = ref 0 in
    for bi = 0 to Array.length tbl.buckets - 1 do
      total := !total + bucket_live_count tbl.buckets.(bi)
    done;
    tbl.live_estimate <- !total;
    !total

  (** [stats tbl] computes bucket occupancy metrics `(len, entries, sum_len, min_b, med_b, max_b)`.
      @param tbl Weak hash set.
      @return Six-tuple of occupancy metrics. *)
  let stats (tbl : t) : int * int * int * int * int * int =
    let nb = Array.length tbl.buckets in
    let lengths = Array.init nb (fun i -> bucket_live_count tbl.buckets.(i)) in
    Array.sort Int.compare lengths;
    let entries = Array.fold_left ( + ) 0 lengths in
    let sum_cap =
      Array.fold_left (fun acc b -> acc + length b.values) 0 tbl.buckets
    in
    let min_b = if nb = 0 then 0 else lengths.(0) in
    let med_b = if nb = 0 then 0 else lengths.(nb / 2) in
    let max_b = if nb = 0 then 0 else lengths.(nb - 1) in
    (nb, entries, sum_cap, min_b, med_b, max_b)
end
