(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Dynarray] — dynamically
    resized mutable contiguous arrays (OCaml 5.3+/5.5).

    Representation invariant:
    - [0 <= d.len <= Array.length d.arr].
    - [d.arr = [||]] (unallocated zero-length sentinel) until first non-zero capacity request.
    - Slots [0 .. d.len - 1] hold [Some v]; slots [d.len .. capacity - 1] hold [None]
      so popped/truncated values never leak across GC cycles. *)

(** Mutable dynamic array record with option-wrapped GC-clean slots. *)
type 'a t = [ `Dynarray_t of 'a option array ] = {
  mutable len : int;
  mutable arr : 'a option array;
}

(** Minimum non-zero growth capacity allocated on first insertion. *)
let min_nonzero_capacity : int = 4

(** Creates an empty dynamic array backed by the unallocated empty sentinel [[||]].
    @return Fresh empty dynamic array. *)
let create () : 'a t =
  { len = 0; arr = [||] }

(** Reads a live slot [i] known to satisfy [0 <= i < d.len].
    @param d Dynamic array.
    @param i Valid live index.
    @return Stored element at [i]. *)
let unsafe_read_live (d : 'a t) (i : int) : 'a =
  match Array.unsafe_get d.arr i with
  | Some v -> v
  | None -> invalid_arg "Dynarray: corrupted empty slot"

(** Verifies that [d.len] still equals [expected] during non-mutating traversal.
    @param fn_name Calling function label for diagnostics.
    @param d Dynamic array under iteration.
    @param expected Length observed at traversal start. *)
let check_same_length (fn_name : string) (d : 'a t) (expected : int) : unit =
  if d.len <> expected then
    invalid_arg (fn_name ^ ": length changed during iteration")

(** Returns the current number of live elements in [d].
    @param d Dynamic array.
    @return Element count (>= 0). *)
let length (d : 'a t) : int =
  d.len

(** Tests whether [d] currently holds zero elements.
    @param d Dynamic array.
    @return [true] iff [d.len = 0]. *)
let is_empty (d : 'a t) : bool =
  d.len = 0

(** Returns the current allocated backing capacity of [d].
    @param d Dynamic array.
    @return Backing array length. *)
let capacity (d : 'a t) : int =
  Array.length d.arr

(** Reallocates [d.arr] to exact capacity [new_cap] (where [new_cap >= d.len]).
    @param d Target dynamic array.
    @param new_cap Exact new capacity. *)
let realloc_exact (d : 'a t) (new_cap : int) : unit =
  if new_cap = 0 then
    d.arr <- [||]
  else begin
    let next = Array.make new_cap None in
    for i = 0 to d.len - 1 do
      Array.unsafe_set next i (Array.unsafe_get d.arr i)
    done;
    d.arr <- next
  end

(** Computes the next geometric capacity >= [needed] starting from [cur_cap].
    @param cur_cap Current capacity.
    @param needed Required minimum capacity.
    @return Geometric capacity >= [needed]. *)
let next_geometric_capacity (cur_cap : int) (needed : int) : int =
  let start = if cur_cap = 0 then min_nonzero_capacity else cur_cap in
  let rec grow (c : int) : int =
    if c >= needed then
      c
    else begin
      let doubled = c + (c lsr 1) + 2 in
      if doubled <= c then needed else grow doubled
    end
  in
  grow start

(** Ensures [capacity d >= n], growing geometrically when [n > capacity d].
    @param d Target dynamic array.
    @param n Minimum required capacity (>= 0). *)
let ensure_capacity (d : 'a t) (n : int) : unit =
  if n < 0 then
    invalid_arg "Dynarray.ensure_capacity"
  else begin
    let cur = capacity d in
    if n > cur then
      realloc_exact d (next_geometric_capacity cur n)
  end

(** Ensures [capacity d >= d.len + extra], checking for integer overflow.
    @param d Target dynamic array.
    @param extra Additional free slots required (>= 0). *)
let ensure_extra_capacity (d : 'a t) (extra : int) : unit =
  if extra < 0 then
    invalid_arg "Dynarray.ensure_extra_capacity"
  else if extra > 0 then begin
    let needed = d.len + extra in
    if needed < d.len then
      invalid_arg "Dynarray.ensure_extra_capacity: capacity overflow"
    else
      ensure_capacity d needed
  end

(** Shrinks [d.arr] so [capacity d = length d] (releasing to [[||]] when empty).
    @param d Target dynamic array. *)
let fit_capacity (d : 'a t) : unit =
  if capacity d <> d.len then
    realloc_exact d d.len

(** Sets exact capacity [n], truncating live elements first when [n < d.len].
    @param d Target dynamic array.
    @param n Exact target capacity (>= 0). *)
let set_capacity (d : 'a t) (n : int) : unit =
  if n < 0 then
    invalid_arg "Dynarray.set_capacity"
  else begin
    if n < d.len then
      d.len <- n;
    if capacity d <> n then
      realloc_exact d n
  end

(** Creates a dynamic array of length [n] filled with [x].
    @param n Initial length (>= 0).
    @param x Fill value.
    @return Fresh dynamic array. *)
let make (n : int) (x : 'a) : 'a t =
  if n < 0 then
    invalid_arg "Dynarray.make"
  else if n = 0 then
    create ()
  else
    { len = n; arr = Array.make n (Some x) }

(** Creates a dynamic array of length [n] initialized left-to-right with [f i].
    @param n Initial length (>= 0).
    @param f Index-to-element generator.
    @return Fresh dynamic array. *)
let init (n : int) (f : int -> 'a) : 'a t =
  if n < 0 then
    invalid_arg "Dynarray.init"
  else if n = 0 then
    create ()
  else begin
    let backing = Array.make n None in
    for i = 0 to n - 1 do
      Array.unsafe_set backing i (Some (f i))
    done;
    { len = n; arr = backing }
  end

(** Bounds-checked read of element [i] in [d].
    @param d Dynamic array.
    @param i Zero-based index.
    @return Element at [i]. *)
let get (d : 'a t) (i : int) : 'a =
  if i < 0 || i >= d.len then
    invalid_arg "Dynarray.get: index out of bounds"
  else
    unsafe_read_live d i

(** Bounds-checked write replacing element [i] in [d] with [v].
    @param d Dynamic array.
    @param i Zero-based index.
    @param v Replacement value. *)
let set (d : 'a t) (i : int) (v : 'a) : unit =
  if i < 0 || i >= d.len then
    invalid_arg "Dynarray.set: index out of bounds"
  else
    Array.unsafe_set d.arr i (Some v)

(** Returns the last element of [d].
    @param d Dynamic array.
    @return Last element. *)
let get_last (d : 'a t) : 'a =
  if d.len = 0 then
    invalid_arg "Dynarray.get_last: empty array"
  else
    unsafe_read_live d (d.len - 1)

(** Returns [Some (get_last d)] or [None] when [d] is empty.
    @param d Dynamic array.
    @return Optional last element. *)
let find_last (d : 'a t) : 'a option =
  if d.len = 0 then
    None
  else
    Array.unsafe_get d.arr (d.len - 1)

(** Returns an independent shallow copy of [d] with fitted capacity.
    @param d Dynamic array.
    @return Fresh dynamic array copy. *)
let copy (d : 'a t) : 'a t =
  if d.len = 0 then
    create ()
  else
    { len = d.len; arr = Array.sub d.arr 0 d.len }

(** Copies [len] live elements from [src] at [src_pos] into [dst] at [dst_pos].
    @param src Source dynamic array.
    @param src_pos Source start index.
    @param dst Destination dynamic array.
    @param dst_pos Destination start index.
    @param len Element count. *)
let blit (src : 'a t) (src_pos : int) (dst : 'a t) (dst_pos : int) (len : int) : unit =
  if len < 0
     || src_pos < 0
     || src_pos > src.len - len
     || dst_pos < 0
     || dst_pos > dst.len - len
  then
    invalid_arg "Dynarray.blit"
  else
    Array.blit src.arr src_pos dst.arr dst_pos len

(** Appends [x] to [d] in amortized [O(1)] time.
    @param d Target dynamic array.
    @param x Element to append. *)
let add_last (d : 'a t) (x : 'a) : unit =
  let i = d.len in
  if i >= capacity d then
    ensure_extra_capacity d 1;
  Array.unsafe_set d.arr i (Some x);
  d.len <- i + 1

(** Appends all elements of mutable array [a] onto [d].
    @param d Target dynamic array.
    @param a Source array. *)
let append_array (d : 'a t) (a : 'a array) : unit =
  let k = Array.length a in
  if k > 0 then begin
    ensure_extra_capacity d k;
    let base = d.len in
    for i = 0 to k - 1 do
      Array.unsafe_set d.arr (base + i) (Some (Array.unsafe_get a i))
    done;
    d.len <- base + k
  end

(** Appends all elements of immutable array [ia] onto [d] (OCaml 5.5+).
    @param d Target dynamic array.
    @param ia Source immutable array. *)
let append_iarray (d : 'a t) (ia : 'a iarray) : unit =
  let k = Iarray.length ia in
  if k > 0 then begin
    ensure_extra_capacity d k;
    let base = d.len in
    for i = 0 to k - 1 do
      Array.unsafe_set d.arr (base + i) (Some (Iarray.unsafe_get ia i))
    done;
    d.len <- base + k
  end

(** Appends all elements of list [l] onto [d].
    @param d Target dynamic array.
    @param l Source list. *)
let append_list (d : 'a t) (l : 'a list) : unit =
  let rec loop (xs : 'a list) : unit =
    match xs with
    | [] -> ()
    | hd :: tl ->
      add_last d hd;
      loop tl
  in
  loop l

(** Appends all elements of lazy sequence [s] onto [d].
    @param d Target dynamic array.
    @param s Source sequence. *)
let append_seq (d : 'a t) (s : 'a Seq.t) : unit =
  Seq.iter (fun x -> add_last d x) s

(** Appends live elements [0 .. length src - 1] of [src] onto [dst] (safe on [dst == src]).
    @param dst Destination dynamic array.
    @param src Source dynamic array. *)
let append (dst : 'a t) (src : 'a t) : unit =
  let k = src.len in
  if k > 0 then begin
    ensure_extra_capacity dst k;
    let base = dst.len in
    for i = 0 to k - 1 do
      Array.unsafe_set dst.arr (base + i) (Array.unsafe_get src.arr i)
    done;
    dst.len <- base + k
  end

(** Appends elements yielded by [iter_fn] over [c] onto [d].
    @param d Target dynamic array.
    @param iter_fn Higher-order iterator.
    @param c Collection passed to [iter_fn]. *)
let append_iter (d : 'a t) (iter_fn : ('a -> unit) -> 'c -> unit) (c : 'c) : unit =
  iter_fn (fun x -> add_last d x) c

(** Pops and returns [Some last], clearing its slot to [None], or [None] when empty.
    @param d Target dynamic array.
    @return Optional popped element. *)
let pop_last_opt (d : 'a t) : 'a option =
  let n = d.len in
  if n = 0 then
    None
  else begin
    let last_idx = n - 1 in
    let res = Array.unsafe_get d.arr last_idx in
    Array.unsafe_set d.arr last_idx None;
    d.len <- last_idx;
    res
  end

(** Pops and returns the last element of [d], raising [Not_found] when empty.
    @param d Target dynamic array.
    @return Popped last element. *)
let pop_last (d : 'a t) : 'a =
  match pop_last_opt d with
  | Some v -> v
  | None -> raise Not_found

(** Removes the last element of [d] if non-empty; no-op when empty.
    @param d Target dynamic array. *)
let remove_last (d : 'a t) : unit =
  let n = d.len in
  if n > 0 then begin
    let last_idx = n - 1 in
    Array.unsafe_set d.arr last_idx None;
    d.len <- last_idx
  end

(** Truncates [d] to at most [n] live elements, clearing dropped slots to [None].
    @param d Target dynamic array.
    @param n Target maximum length (>= 0). *)
let truncate (d : 'a t) (n : int) : unit =
  if n < 0 then
    invalid_arg "Dynarray.truncate"
  else if n < d.len then begin
    for i = n to d.len - 1 do
      Array.unsafe_set d.arr i None
    done;
    d.len <- n
  end

(** Clears all elements from [d] while keeping [capacity d].
    @param d Target dynamic array. *)
let clear (d : 'a t) : unit =
  truncate d 0

(** Clears all elements from [d] and releases [d.arr] back to [[||]].
    @param d Target dynamic array. *)
let reset (d : 'a t) : unit =
  d.len <- 0;
  d.arr <- [||]

(** Iterates [f] over [d] with modification-under-iteration detection.
    @param f Element callback.
    @param d Source dynamic array. *)
let iter (f : 'a -> unit) (d : 'a t) : unit =
  let n = d.len in
  for i = 0 to n - 1 do
    check_same_length "Dynarray.iter" d n;
    let v = unsafe_read_live d i in
    f v;
    check_same_length "Dynarray.iter" d n
  done

(** Iterates [f i x] over [d] with modification-under-iteration detection.
    @param f Indexed element callback.
    @param d Source dynamic array. *)
let iteri (f : int -> 'a -> unit) (d : 'a t) : unit =
  let n = d.len in
  for i = 0 to n - 1 do
    check_same_length "Dynarray.iteri" d n;
    let v = unsafe_read_live d i in
    f i v;
    check_same_length "Dynarray.iteri" d n
  done

(** Maps [f] over [d] into a fresh dynamic array with modification detection.
    @param f Mapping function.
    @param d Source dynamic array.
    @return Mapped fresh dynamic array. *)
let map (f : 'a -> 'b) (d : 'a t) : 'b t =
  let n = d.len in
  if n = 0 then
    create ()
  else begin
    let out = Array.make n None in
    for i = 0 to n - 1 do
      check_same_length "Dynarray.map" d n;
      let v = unsafe_read_live d i in
      let y = f v in
      check_same_length "Dynarray.map" d n;
      Array.unsafe_set out i (Some y)
    done;
    { len = n; arr = out }
  end

(** Maps [f i x] over [d] into a fresh dynamic array with modification detection.
    @param f Indexed mapping function.
    @param d Source dynamic array.
    @return Mapped fresh dynamic array. *)
let mapi (f : int -> 'a -> 'b) (d : 'a t) : 'b t =
  let n = d.len in
  if n = 0 then
    create ()
  else begin
    let out = Array.make n None in
    for i = 0 to n - 1 do
      check_same_length "Dynarray.mapi" d n;
      let v = unsafe_read_live d i in
      let y = f i v in
      check_same_length "Dynarray.mapi" d n;
      Array.unsafe_set out i (Some y)
    done;
    { len = n; arr = out }
  end

(** Left-to-right fold over [d] with modification detection.
    @param f Accumulator step.
    @param init Initial accumulator.
    @param d Source dynamic array.
    @return Final accumulator. *)
let fold_left (f : 'acc -> 'a -> 'acc) (init : 'acc) (d : 'a t) : 'acc =
  let n = d.len in
  let acc = ref init in
  for i = 0 to n - 1 do
    check_same_length "Dynarray.fold_left" d n;
    let v = unsafe_read_live d i in
    let next = f !acc v in
    check_same_length "Dynarray.fold_left" d n;
    acc := next
  done;
  !acc

(** Right-to-left fold over [d] with modification detection.
    @param f Accumulator step.
    @param d Source dynamic array.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold_right (f : 'a -> 'acc -> 'acc) (d : 'a t) (init : 'acc) : 'acc =
  let n = d.len in
  let acc = ref init in
  for i = n - 1 downto 0 do
    check_same_length "Dynarray.fold_right" d n;
    let v = unsafe_read_live d i in
    let next = f v !acc in
    check_same_length "Dynarray.fold_right" d n;
    acc := next
  done;
  !acc

(** Existential quantifier over [d] with modification detection.
    @param p Predicate.
    @param d Source dynamic array.
    @return [true] iff [p] holds for some element. *)
let exists (p : 'a -> bool) (d : 'a t) : bool =
  let n = d.len in
  let rec loop (i : int) : bool =
    if i >= n then
      false
    else begin
      check_same_length "Dynarray.exists" d n;
      let hit = p (unsafe_read_live d i) in
      check_same_length "Dynarray.exists" d n;
      if hit then true else loop (i + 1)
    end
  in
  loop 0

(** Universal quantifier over [d] with modification detection.
    @param p Predicate.
    @param d Source dynamic array.
    @return [true] iff [p] holds for every element. *)
let for_all (p : 'a -> bool) (d : 'a t) : bool =
  let n = d.len in
  let rec loop (i : int) : bool =
    if i >= n then
      true
    else begin
      check_same_length "Dynarray.for_all" d n;
      let ok = p (unsafe_read_live d i) in
      check_same_length "Dynarray.for_all" d n;
      if ok then loop (i + 1) else false
    end
  in
  loop 0

(** Binary existential quantifier over equal-length dynamic arrays [a] and [b].
    @param p Binary predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff [p] holds at some index. *)
let exists2 (p : 'a -> 'b -> bool) (a : 'a t) (b : 'b t) : bool =
  let n = a.len in
  if n <> b.len then
    invalid_arg "Dynarray.exists2: arrays must have the same length"
  else
    let rec loop (i : int) : bool =
      if i >= n then
        false
      else begin
        check_same_length "Dynarray.exists2" a n;
        check_same_length "Dynarray.exists2" b n;
        let hit = p (unsafe_read_live a i) (unsafe_read_live b i) in
        check_same_length "Dynarray.exists2" a n;
        check_same_length "Dynarray.exists2" b n;
        if hit then true else loop (i + 1)
      end
    in
    loop 0

(** Binary universal quantifier over equal-length dynamic arrays [a] and [b].
    @param p Binary predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff [p] holds at every index. *)
let for_all2 (p : 'a -> 'b -> bool) (a : 'a t) (b : 'b t) : bool =
  let n = a.len in
  if n <> b.len then
    invalid_arg "Dynarray.for_all2: arrays must have the same length"
  else
    let rec loop (i : int) : bool =
      if i >= n then
        true
      else begin
        check_same_length "Dynarray.for_all2" a n;
        check_same_length "Dynarray.for_all2" b n;
        let ok = p (unsafe_read_live a i) (unsafe_read_live b i) in
        check_same_length "Dynarray.for_all2" a n;
        check_same_length "Dynarray.for_all2" b n;
        if ok then loop (i + 1) else false
      end
    in
    loop 0

(** Filters [d] into a fresh dynamic array with modification detection.
    @param p Filter predicate.
    @param d Source dynamic array.
    @return Filtered dynamic array. *)
let filter (p : 'a -> bool) (d : 'a t) : 'a t =
  let n = d.len in
  let out = create () in
  for i = 0 to n - 1 do
    check_same_length "Dynarray.filter" d n;
    let v = unsafe_read_live d i in
    let keep = p v in
    check_same_length "Dynarray.filter" d n;
    if keep then add_last out v
  done;
  out

(** Filters and maps [d] into a fresh dynamic array with modification detection.
    @param f Partial mapper.
    @param d Source dynamic array.
    @return Filtered and mapped dynamic array. *)
let filter_map (f : 'a -> 'b option) (d : 'a t) : 'b t =
  let n = d.len in
  let out = create () in
  for i = 0 to n - 1 do
    check_same_length "Dynarray.filter_map" d n;
    let v = unsafe_read_live d i in
    let mapped = f v in
    check_same_length "Dynarray.filter_map" d n;
    match mapped with
    | Some y -> add_last out y
    | None -> ()
  done;
  out

(** Structural membership test ([=]).
    @param x Needle value.
    @param d Haystack dynamic array.
    @return [true] if found. *)
let mem (x : 'a) (d : 'a t) : bool =
  let n = d.len in
  let rec loop (i : int) : bool =
    if i >= n then false
    else if unsafe_read_live d i = x then true
    else loop (i + 1)
  in
  loop 0

(** Physical membership test ([==]).
    @param x Needle value.
    @param d Haystack dynamic array.
    @return [true] if physically found. *)
let memq (x : 'a) (d : 'a t) : bool =
  let n = d.len in
  let rec loop (i : int) : bool =
    if i >= n then false
    else if unsafe_read_live d i == x then true
    else loop (i + 1)
  in
  loop 0

(** Returns the first element satisfying [p], or [None].
    @param p Predicate.
    @param d Source dynamic array.
    @return Matching element option. *)
let find_opt (p : 'a -> bool) (d : 'a t) : 'a option =
  let n = d.len in
  let rec loop (i : int) : 'a option =
    if i >= n then
      None
    else begin
      check_same_length "Dynarray.find_opt" d n;
      let v = unsafe_read_live d i in
      let hit = p v in
      check_same_length "Dynarray.find_opt" d n;
      if hit then Some v else loop (i + 1)
    end
  in
  loop 0

(** Returns the first index [i] satisfying [p (get d i)], or [None].
    @param p Predicate.
    @param d Source dynamic array.
    @return Matching index option. *)
let find_index (p : 'a -> bool) (d : 'a t) : int option =
  let n = d.len in
  let rec loop (i : int) : int option =
    if i >= n then
      None
    else begin
      check_same_length "Dynarray.find_index" d n;
      let hit = p (unsafe_read_live d i) in
      check_same_length "Dynarray.find_index" d n;
      if hit then Some i else loop (i + 1)
    end
  in
  loop 0

(** Returns the first [Some y] returned by [f], or [None].
    @param f Partial mapper.
    @param d Source dynamic array.
    @return First [Some] result or [None]. *)
let find_map (f : 'a -> 'b option) (d : 'a t) : 'b option =
  let n = d.len in
  let rec loop (i : int) : 'b option =
    if i >= n then
      None
    else begin
      check_same_length "Dynarray.find_map" d n;
      let res = f (unsafe_read_live d i) in
      check_same_length "Dynarray.find_map" d n;
      match res with
      | Some _ as hit -> hit
      | None -> loop (i + 1)
    end
  in
  loop 0

(** Returns the first [Some y] returned by [f i (get d i)], or [None].
    @param f Indexed partial mapper.
    @param d Source dynamic array.
    @return First [Some] result or [None]. *)
let find_mapi (f : int -> 'a -> 'b option) (d : 'a t) : 'b option =
  let n = d.len in
  let rec loop (i : int) : 'b option =
    if i >= n then
      None
    else begin
      check_same_length "Dynarray.find_mapi" d n;
      let res = f i (unsafe_read_live d i) in
      check_same_length "Dynarray.find_mapi" d n;
      match res with
      | Some _ as hit -> hit
      | None -> loop (i + 1)
    end
  in
  loop 0

(** Pointwise equality test over [a] and [b] with modification detection.
    @param eq Element equality predicate.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return [true] iff lengths match and [eq] holds pointwise. *)
let equal (eq : 'a -> 'b -> bool) (a : 'a t) (b : 'b t) : bool =
  let na = a.len in
  let nb = b.len in
  if na <> nb then
    false
  else
    let rec loop (i : int) : bool =
      if i >= na then
        true
      else begin
        check_same_length "Dynarray.equal" a na;
        check_same_length "Dynarray.equal" b nb;
        let same = eq (unsafe_read_live a i) (unsafe_read_live b i) in
        check_same_length "Dynarray.equal" a na;
        check_same_length "Dynarray.equal" b nb;
        if same then loop (i + 1) else false
      end
    in
    loop 0

(** Lexicographic total-order comparison over [a] and [b] with modification detection.
    @param cmp Element comparator.
    @param a First dynamic array.
    @param b Second dynamic array.
    @return Negative, zero, or positive ordering integer. *)
let compare (cmp : 'a -> 'b -> int) (a : 'a t) (b : 'b t) : int =
  let na = a.len in
  let nb = b.len in
  let common = if na < nb then na else nb in
  let rec loop (i : int) : int =
    if i >= common then
      if na < nb then -1 else if na > nb then 1 else 0
    else begin
      check_same_length "Dynarray.compare" a na;
      check_same_length "Dynarray.compare" b nb;
      let c = cmp (unsafe_read_live a i) (unsafe_read_live b i) in
      check_same_length "Dynarray.compare" a na;
      check_same_length "Dynarray.compare" b nb;
      if c <> 0 then c else loop (i + 1)
    end
  in
  loop 0

(** Allocates a fresh dynamic array copied from mutable array [a].
    @param a Source array.
    @return Fresh dynamic array. *)
let of_array (a : 'a array) : 'a t =
  init (Array.length a) (fun i -> Array.unsafe_get a i)

(** Allocates a fresh mutable array containing the live elements of [d].
    @param d Source dynamic array.
    @return Fresh mutable array. *)
let to_array (d : 'a t) : 'a array =
  Array.init d.len (fun i -> unsafe_read_live d i)

(** Allocates a fresh dynamic array copied from immutable array [ia] (OCaml 5.5+).
    @param ia Source immutable array.
    @return Fresh dynamic array. *)
let of_iarray (ia : 'a iarray) : 'a t =
  init (Iarray.length ia) (fun i -> Iarray.unsafe_get ia i)

(** Allocates a fresh immutable array containing the live elements of [d] (OCaml 5.5+).
    @param d Source dynamic array.
    @return Fresh immutable array. *)
let to_iarray (d : 'a t) : 'a iarray =
  Iarray.init d.len (fun i -> unsafe_read_live d i)

(** Allocates a fresh dynamic array containing the elements of list [l].
    @param l Source list.
    @return Fresh dynamic array. *)
let of_list (l : 'a list) : 'a t =
  let d = create () in
  append_list d l;
  d

(** Converts [d] into a list preserving element order.
    @param d Source dynamic array.
    @return Element list. *)
let to_list (d : 'a t) : 'a list =
  let rec loop (i : int) (acc : 'a list) : 'a list =
    if i < 0 then acc else loop (i - 1) (unsafe_read_live d i :: acc)
  in
  loop (d.len - 1) []

(** Materializes lazy sequence [s] into a fresh dynamic array.
    @param s Source sequence.
    @return Fresh dynamic array. *)
let of_seq (s : 'a Seq.t) : 'a t =
  let d = create () in
  append_seq d s;
  d

(** Returns a modification-checked lazy sequence over [d].
    @param d Source dynamic array.
    @return Modification-checked lazy sequence. *)
let to_seq (d : 'a t) : 'a Seq.t =
  let n = d.len in
  Seq.unfold
    (fun i ->
      check_same_length "Dynarray.to_seq" d n;
      if i >= n then None else Some (unsafe_read_live d i, i + 1))
    0

(** Returns a re-entrant lazy sequence over [d] tolerating dynamic resizing.
    @param d Source dynamic array.
    @return Re-entrant lazy sequence. *)
let to_seq_reentrant (d : 'a t) : 'a Seq.t =
  Seq.unfold
    (fun i -> if i >= d.len then None else Some (unsafe_read_live d i, i + 1))
    0

(** Returns a modification-checked indexed lazy sequence over [d].
    @param d Source dynamic array.
    @return Modification-checked indexed lazy sequence. *)
let to_seqi (d : 'a t) : (int * 'a) Seq.t =
  let n = d.len in
  Seq.unfold
    (fun i ->
      check_same_length "Dynarray.to_seqi" d n;
      if i >= n then None else Some ((i, unsafe_read_live d i), i + 1))
    0

(** Returns a re-entrant indexed lazy sequence over [d].
    @param d Source dynamic array.
    @return Re-entrant indexed lazy sequence. *)
let to_seqi_reentrant (d : 'a t) : (int * 'a) Seq.t =
  Seq.unfold
    (fun i -> if i >= d.len then None else Some ((i, unsafe_read_live d i), i + 1))
    0
