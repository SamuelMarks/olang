(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Array] — mutable contiguous
    fixed-length arrays with dynamic [Double_array_tag = 254] flat float dispatch,
    guaranteed [O(n log n)] heap sort, and stable merge sort. *)

(** Alias for the built-in mutable array type ['a array]. *)
type 'a t = 'a array

(** Contiguous unboxed IEEE-754 64-bit float array ([Double_array_tag = 254]). *)
type floatarray = float array

(** Heap header tag identifying boxed 64-bit IEEE-754 floats ([Double_tag = 253]). *)
let double_tag : int = 253

(** Heap header tag identifying flat unboxed float arrays ([Double_array_tag = 254]). *)
let double_array_tag : int = 254

(** Inspects the runtime block header tag of an OCaml value (returns >= 1000 for immediates). *)
external obj_tag : 'a -> int = "caml_obj_tag" [@@noalloc]

(** Returns the logical element length of ['a array], accounting for [Double_array_tag]. *)
external length : 'a array -> int = "%array_length"

(** Reads field [i] of a uniform GC-scanned array block without bounds checking. *)
external raw_unsafe_get : 'a array -> int -> 'a = "%obj_field"

(** Writes field [i] of a uniform GC-scanned array block via [caml_modify]. *)
external raw_unsafe_set : 'a array -> int -> 'a -> unit = "%obj_set_field"

(** Views an ['a array] known to have [Double_array_tag = 254] as a [floatarray]. *)
external as_floatarray : 'a array -> floatarray = "%identity"

(** Views a freshly allocated [floatarray] as an ['a array]. *)
external of_floatarray : floatarray -> 'a array = "%identity"

(** Reinterprets a boxed [float] at polymorphic element type ['a]. *)
external box_float : float -> 'a = "%identity"

(** Reinterprets a polymorphic element known to have [Double_tag = 253] as [float]. *)
external unbox_float : 'a -> float = "%identity"

(** Allocates a flat unboxed [floatarray] of length [n]. *)
external raw_floatarray_create : int -> floatarray = "caml_floatarray_create"

(** Unchecked read of unboxed float at slot [i] of a [floatarray]. *)
external raw_floatarray_unsafe_get : floatarray -> int -> float = "%floatarray_unsafe_get"

(** Unchecked write of unboxed float at slot [i] of a [floatarray]. *)
external raw_floatarray_unsafe_set : floatarray -> int -> float -> unit = "%floatarray_unsafe_set"

(** Allocates a uniform GC-scanned array of length [n] filled with [x]. *)
external raw_make_vect : int -> 'a -> 'a array = "caml_make_vect"

(** Allocates a flat [Double_array_tag = 254] [float array] of length [n] filled with [0.0]. *)
external raw_create_float : int -> float array = "caml_make_float_vect"

(** Raises an OCaml exception directly via the runtime unwinder. *)
external array_raise : exn -> 'a = "%raise"

(** Unchecked element read dispatching dynamically on [Double_array_tag = 254].
    @param a Source array.
    @param i In-bounds index.
    @return Element at [i]. *)
let unsafe_get (a : 'a array) (i : int) : 'a =
  if obj_tag a = double_array_tag then
    box_float (raw_floatarray_unsafe_get (as_floatarray a) i)
  else
    raw_unsafe_get a i

(** Unchecked element write dispatching dynamically on [Double_array_tag = 254].
    @param a Target array.
    @param i In-bounds index.
    @param v Replacement value. *)
let unsafe_set (a : 'a array) (i : int) (v : 'a) : unit =
  if obj_tag a = double_array_tag then
    raw_floatarray_unsafe_set (as_floatarray a) i (unbox_float v)
  else
    raw_unsafe_set a i v

(** Bounds-checked element read at [i].
    @param a Source array.
    @param i Zero-based index.
    @return Element at [i]. *)
let get (a : 'a array) (i : int) : 'a =
  if i < 0 || i >= length a then
    invalid_arg "index out of bounds"
  else
    unsafe_get a i

(** Bounds-checked element write at [i].
    @param a Target array.
    @param i Zero-based index.
    @param v Replacement value. *)
let set (a : 'a array) (i : int) (v : 'a) : unit =
  if i < 0 || i >= length a then
    invalid_arg "index out of bounds"
  else
    unsafe_set a i v

(** Allocates an array of length [n] filled with [x], selecting [Double_array_tag = 254]
    when [n > 0] and [x] has runtime [Double_tag = 253].
    @param n Desired length (>= 0).
    @param x Initial fill value.
    @return Fresh array of length [n]. *)
let make (n : int) (x : 'a) : 'a array =
  if n < 0 then
    invalid_arg "Array.make"
  else if n = 0 then
    [||]
  else if obj_tag x = double_tag then begin
    let fa = raw_floatarray_create n in
    let fv = unbox_float x in
    for i = 0 to n - 1 do
      raw_floatarray_unsafe_set fa i fv
    done;
    of_floatarray fa
  end else
    raw_make_vect n x

(** Allocates a flat [float array] of length [n] initialized to [0.0].
    @param n Desired length (>= 0).
    @return Fresh [float array]. *)
let create_float (n : int) : float array =
  if n < 0 then
    invalid_arg "Array.create_float"
  else if n = 0 then
    [||]
  else
    raw_create_float n

(** Allocates an array of length [n] initialized left-to-right with [f i].
    @param n Desired length (>= 0).
    @param f Element generator.
    @return Fresh array of length [n]. *)
let init (n : int) (f : int -> 'a) : 'a array =
  if n < 0 then
    array_raise (Invalid_argument "Array.init")
  else if n = 0 then
    [||]
  else begin
    let first = f 0 in
    if obj_tag first = double_tag then begin
      let fa = raw_floatarray_create n in
      raw_floatarray_unsafe_set fa 0 (unbox_float first);
      for i = 1 to n - 1 do
        raw_floatarray_unsafe_set fa i (unbox_float (f i))
      done;
      of_floatarray fa
    end else begin
      let res = raw_make_vect n first in
      for i = 1 to n - 1 do
        raw_unsafe_set res i (f i)
      done;
      res
    end
  end

(** Allocates a [dimx] by [dimy] matrix with independent rows filled with [x].
    @param dimx Row count (>= 0).
    @param dimy Column count (>= 0).
    @param x Fill value.
    @return Matrix array. *)
let make_matrix (dimx : int) (dimy : int) (x : 'a) : 'a array array =
  if dimx < 0 || dimy < 0 then
    invalid_arg "Array.make_matrix"
  else if dimx = 0 then
    [||]
  else
    init dimx (fun _ -> make dimy x)

(** Allocates a [dimx] by [dimy] matrix initialized at [(r, c)] with [f r c].
    @param dimx Row count (>= 0).
    @param dimy Column count (>= 0).
    @param f Coordinate initializer.
    @return Matrix array. *)
let init_matrix (dimx : int) (dimy : int) (f : int -> int -> 'a) : 'a array array =
  if dimx < 0 || dimy < 0 then
    invalid_arg "Array.init_matrix"
  else if dimx = 0 then
    [||]
  else
    init dimx (fun r -> init dimy (fun c -> f r c))

(** Concatenates [a1] and [a2] into a fresh array.
    @param a1 Prefix array.
    @param a2 Suffix array.
    @return Concatenated array. *)
let append (a1 : 'a array) (a2 : 'a array) : 'a array =
  let l1 = length a1 in
  let l2 = length a2 in
  if l1 = 0 && l2 = 0 then
    [||]
  else begin
    let seed = if l1 > 0 then unsafe_get a1 0 else unsafe_get a2 0 in
    let res = make (l1 + l2) seed in
    for i = 0 to l1 - 1 do
      unsafe_set res i (unsafe_get a1 i)
    done;
    for j = 0 to l2 - 1 do
      unsafe_set res (l1 + j) (unsafe_get a2 j)
    done;
    res
  end

(** Computes the sum of array lengths in [al], checking against integer overflow.
    @param acc Running total.
    @param al Remaining array list.
    @return Total element count. *)
let rec sum_lengths (acc : int) (al : 'a array list) : int =
  match al with
  | [] -> acc
  | hd :: tl ->
    let n = length hd in
    let next = acc + n in
    if next < acc then
      invalid_arg "Array.concat"
    else
      sum_lengths next tl

(** Finds the first non-empty array element in [al] to seed [make].
    @param al List of arrays.
    @return [Some x] from the first non-empty array, or [None]. *)
let rec first_element (al : 'a array list) : 'a option =
  match al with
  | [] -> None
  | hd :: tl ->
    if length hd > 0 then
      Some (unsafe_get hd 0)
    else
      first_element tl

(** Concatenates a list of arrays [al] into a single fresh array.
    @param al List of arrays.
    @return Concatenated array. *)
let concat (al : 'a array list) : 'a array =
  let total = sum_lengths 0 al in
  match first_element al with
  | None -> [||]
  | Some seed ->
    let res = make total seed in
    let pos = ref 0 in
    let rec fill_all (xs : 'a array list) : unit =
      match xs with
      | [] -> ()
      | a :: rest ->
        let n = length a in
        let base = !pos in
        for i = 0 to n - 1 do
          unsafe_set res (base + i) (unsafe_get a i)
        done;
        pos := base + n;
        fill_all rest
    in
    fill_all al;
    res

(** Extracts a fresh subarray [a.(pos .. pos + len - 1)].
    @param a Source array.
    @param pos Starting index.
    @param len Subarray length.
    @return Fresh subarray. *)
let sub (a : 'a array) (pos : int) (len : int) : 'a array =
  let alen = length a in
  if pos < 0 || len < 0 || pos > alen - len then
    invalid_arg "Array.sub"
  else if len = 0 then
    [||]
  else begin
    let res = make len (unsafe_get a pos) in
    for i = 1 to len - 1 do
      unsafe_set res i (unsafe_get a (pos + i))
    done;
    res
  end

(** Returns a shallow copy of [a].
    @param a Source array.
    @return Fresh copy of [a]. *)
let copy (a : 'a array) : 'a array =
  let n = length a in
  if n = 0 then [||] else sub a 0 n

(** Fills [a.(pos .. pos + len - 1)] with [x].
    @param a Target array.
    @param pos Starting index.
    @param len Slot count.
    @param x Fill value. *)
let fill (a : 'a array) (pos : int) (len : int) (x : 'a) : unit =
  let alen = length a in
  if pos < 0 || len < 0 || pos > alen - len then
    invalid_arg "Array.fill"
  else
    for i = pos to pos + len - 1 do
      unsafe_set a i x
    done

(** Copies [len] elements from [src] at [src_pos] into [dst] at [dst_pos],
    iterating backward when [src == dst && dst_pos > src_pos].
    @param src Source array.
    @param src_pos Source start index.
    @param dst Destination array.
    @param dst_pos Destination start index.
    @param len Element count. *)
let blit (src : 'a array) (src_pos : int) (dst : 'a array) (dst_pos : int) (len : int) : unit =
  let slen = length src in
  let dlen = length dst in
  if len < 0 || src_pos < 0 || src_pos > slen - len || dst_pos < 0 || dst_pos > dlen - len then
    invalid_arg "Array.blit"
  else if src == dst && dst_pos > src_pos then
    for i = len - 1 downto 0 do
      unsafe_set dst (dst_pos + i) (unsafe_get src (src_pos + i))
    done
  else
    for i = 0 to len - 1 do
      unsafe_set dst (dst_pos + i) (unsafe_get src (src_pos + i))
    done

(** Converts [a] to a list right-to-left (tail-recursively) without reversing.
    @param a Source array.
    @return Element list. *)
let to_list (a : 'a array) : 'a list =
  let rec loop (i : int) (acc : 'a list) : 'a list =
    if i < 0 then acc else loop (i - 1) (unsafe_get a i :: acc)
  in
  loop (length a - 1) []

(** Computes the length of list [l] tail-recursively.
    @param acc Running count.
    @param l Remaining list.
    @return List length. *)
let rec list_length (acc : int) (l : 'a list) : int =
  match l with
  | [] -> acc
  | _ :: tl -> list_length (acc + 1) tl

(** Converts list [l] into a fresh array.
    @param l Source list.
    @return Fresh array. *)
let of_list (l : 'a list) : 'a array =
  match l with
  | [] -> [||]
  | hd :: tl ->
    let n = list_length 1 tl in
    let res = make n hd in
    let rec fill_tail (i : int) (xs : 'a list) : unit =
      match xs with
      | [] -> ()
      | x :: rest ->
        unsafe_set res i x;
        fill_tail (i + 1) rest
    in
    fill_tail 1 tl;
    res

(** Applies [f] sequentially to each element of [a].
    @param f Element callback.
    @param a Source array. *)
let iter (f : 'a -> unit) (a : 'a array) : unit =
  for i = 0 to length a - 1 do
    f (unsafe_get a i)
  done

(** Applies [f i a.(i)] sequentially across [a].
    @param f Indexed element callback.
    @param a Source array. *)
let iteri (f : int -> 'a -> unit) (a : 'a array) : unit =
  for i = 0 to length a - 1 do
    f i (unsafe_get a i)
  done

(** Maps [f] left-to-right over [a] into a fresh array.
    @param f Mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
let map (f : 'a -> 'b) (a : 'a array) : 'b array =
  let n = length a in
  if n = 0 then
    [||]
  else begin
    let r0 = f (unsafe_get a 0) in
    let res = make n r0 in
    for i = 1 to n - 1 do
      unsafe_set res i (f (unsafe_get a i))
    done;
    res
  end

(** Maps [f] in place over [a].
    @param f Endomorphism.
    @param a Target array. *)
let map_inplace (f : 'a -> 'a) (a : 'a array) : unit =
  for i = 0 to length a - 1 do
    unsafe_set a i (f (unsafe_get a i))
  done

(** Maps [f i a.(i)] left-to-right over [a] into a fresh array.
    @param f Indexed mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
let mapi (f : int -> 'a -> 'b) (a : 'a array) : 'b array =
  let n = length a in
  if n = 0 then
    [||]
  else begin
    let r0 = f 0 (unsafe_get a 0) in
    let res = make n r0 in
    for i = 1 to n - 1 do
      unsafe_set res i (f i (unsafe_get a i))
    done;
    res
  end

(** Maps [f i a.(i)] in place over [a].
    @param f Indexed endomorphism.
    @param a Target array. *)
let mapi_inplace (f : int -> 'a -> 'a) (a : 'a array) : unit =
  for i = 0 to length a - 1 do
    unsafe_set a i (f i (unsafe_get a i))
  done

(** Left-to-right fold over [a].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param a Source array.
    @return Final accumulator. *)
let fold_left (f : 'acc -> 'a -> 'acc) (init : 'acc) (a : 'a array) : 'acc =
  let acc = ref init in
  for i = 0 to length a - 1 do
    acc := f !acc (unsafe_get a i)
  done;
  !acc

(** Combined left fold and map over [a].
    @param f Step returning [(acc', elem')].
    @param init Initial accumulator.
    @param a Source array.
    @return Pair [(final_acc, mapped_array)]. *)
let fold_left_map (f : 'acc -> 'a -> 'acc * 'b) (init : 'acc) (a : 'a array) : 'acc * 'b array =
  let n = length a in
  if n = 0 then
    (init, [||])
  else begin
    let (acc0, y0) = f init (unsafe_get a 0) in
    let res = make n y0 in
    let acc = ref acc0 in
    for i = 1 to n - 1 do
      let (acc_next, yi) = f !acc (unsafe_get a i) in
      acc := acc_next;
      unsafe_set res i yi
    done;
    (!acc, res)
  end

(** Right-to-left fold over [a].
    @param f Accumulator step.
    @param a Source array.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold_right (f : 'a -> 'acc -> 'acc) (a : 'a array) (init : 'acc) : 'acc =
  let acc = ref init in
  for i = length a - 1 downto 0 do
    acc := f (unsafe_get a i) !acc
  done;
  !acc

(** Simultaneous iteration over equal-length arrays [a] and [b].
    @param f Binary callback.
    @param a First array.
    @param b Second array. *)
let iter2 (f : 'a -> 'b -> unit) (a : 'a array) (b : 'b array) : unit =
  let n = length a in
  if n <> length b then
    invalid_arg "Array.iter2: arrays must have the same length"
  else
    for i = 0 to n - 1 do
      f (unsafe_get a i) (unsafe_get b i)
    done

(** Simultaneous map over equal-length arrays [a] and [b].
    @param f Binary mapping function.
    @param a First array.
    @param b Second array.
    @return Mapped fresh array. *)
let map2 (f : 'a -> 'b -> 'c) (a : 'a array) (b : 'b array) : 'c array =
  let n = length a in
  if n <> length b then
    invalid_arg "Array.map2: arrays must have the same length"
  else if n = 0 then
    [||]
  else begin
    let r0 = f (unsafe_get a 0) (unsafe_get b 0) in
    let res = make n r0 in
    for i = 1 to n - 1 do
      unsafe_set res i (f (unsafe_get a i) (unsafe_get b i))
    done;
    res
  end

(** Universal quantifier over [a].
    @param p Predicate.
    @param a Source array.
    @return [true] if [p] holds for every element. *)
let for_all (p : 'a -> bool) (a : 'a array) : bool =
  let n = length a in
  let rec loop (i : int) : bool =
    if i >= n then true
    else if p (unsafe_get a i) then loop (i + 1)
    else false
  in
  loop 0

(** Existential quantifier over [a].
    @param p Predicate.
    @param a Source array.
    @return [true] if [p] holds for at least one element. *)
let exists (p : 'a -> bool) (a : 'a array) : bool =
  let n = length a in
  let rec loop (i : int) : bool =
    if i >= n then false
    else if p (unsafe_get a i) then true
    else loop (i + 1)
  in
  loop 0

(** Binary universal quantifier over equal-length arrays [a] and [b].
    @param p Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [p] holds for all index pairs. *)
let for_all2 (p : 'a -> 'b -> bool) (a : 'a array) (b : 'b array) : bool =
  let n = length a in
  if n <> length b then
    invalid_arg "Array.for_all2: arrays must have the same length"
  else
    let rec loop (i : int) : bool =
      if i >= n then true
      else if p (unsafe_get a i) (unsafe_get b i) then loop (i + 1)
      else false
    in
    loop 0

(** Binary existential quantifier over equal-length arrays [a] and [b].
    @param p Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [p] holds for some index pair. *)
let exists2 (p : 'a -> 'b -> bool) (a : 'a array) (b : 'b array) : bool =
  let n = length a in
  if n <> length b then
    invalid_arg "Array.exists2: arrays must have the same length"
  else
    let rec loop (i : int) : bool =
      if i >= n then false
      else if p (unsafe_get a i) (unsafe_get b i) then true
      else loop (i + 1)
    in
    loop 0

(** Structural membership test ([=]).
    @param x Needle value.
    @param a Haystack array.
    @return [true] if [x] appears in [a]. *)
let mem (x : 'a) (a : 'a array) : bool =
  let n = length a in
  let rec loop (i : int) : bool =
    if i >= n then false
    else if unsafe_get a i = x then true
    else loop (i + 1)
  in
  loop 0

(** Physical membership test ([==]).
    @param x Needle value.
    @param a Haystack array.
    @return [true] if [x] physically appears in [a]. *)
let memq (x : 'a) (a : 'a array) : bool =
  let n = length a in
  let rec loop (i : int) : bool =
    if i >= n then false
    else if unsafe_get a i == x then true
    else loop (i + 1)
  in
  loop 0

(** Returns the first element satisfying [p], or [None].
    @param p Predicate.
    @param a Source array.
    @return Matching element option. *)
let find_opt (p : 'a -> bool) (a : 'a array) : 'a option =
  let n = length a in
  let rec loop (i : int) : 'a option =
    if i >= n then None
    else begin
      let v = unsafe_get a i in
      if p v then Some v else loop (i + 1)
    end
  in
  loop 0

(** Returns the first index [i] satisfying [p a.(i)], or [None].
    @param p Predicate.
    @param a Source array.
    @return Matching index option. *)
let find_index (p : 'a -> bool) (a : 'a array) : int option =
  let n = length a in
  let rec loop (i : int) : int option =
    if i >= n then None
    else if p (unsafe_get a i) then Some i
    else loop (i + 1)
  in
  loop 0

(** Returns the first [Some y] produced by [f], or [None].
    @param f Partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
let find_map (f : 'a -> 'b option) (a : 'a array) : 'b option =
  let n = length a in
  let rec loop (i : int) : 'b option =
    if i >= n then None
    else
      match f (unsafe_get a i) with
      | Some _ as hit -> hit
      | None -> loop (i + 1)
  in
  loop 0

(** Returns the first [Some y] produced by [f i a.(i)], or [None].
    @param f Indexed partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
let find_mapi (f : int -> 'a -> 'b option) (a : 'a array) : 'b option =
  let n = length a in
  let rec loop (i : int) : 'b option =
    if i >= n then None
    else
      match f i (unsafe_get a i) with
      | Some _ as hit -> hit
      | None -> loop (i + 1)
  in
  loop 0

(** Splits an array of pairs into a pair of arrays.
    @param a Array of pairs.
    @return Pair of component arrays. *)
let split (a : ('a * 'b) array) : 'a array * 'b array =
  let n = length a in
  if n = 0 then
    ([||], [||])
  else begin
    let (x0, y0) = unsafe_get a 0 in
    let xs = make n x0 in
    let ys = make n y0 in
    for i = 1 to n - 1 do
      let (xi, yi) = unsafe_get a i in
      unsafe_set xs i xi;
      unsafe_set ys i yi
    done;
    (xs, ys)
  end

(** Combines two equal-length arrays into an array of pairs.
    @param a First array.
    @param b Second array.
    @return Array of pairs. *)
let combine (a : 'a array) (b : 'b array) : ('a * 'b) array =
  let n = length a in
  if n <> length b then
    invalid_arg "Array.combine: arrays must have the same length"
  else if n = 0 then
    [||]
  else begin
    let res = make n (unsafe_get a 0, unsafe_get b 0) in
    for i = 1 to n - 1 do
      unsafe_set res i (unsafe_get a i, unsafe_get b i)
    done;
    res
  end

(** Fisher-Yates in-place shuffle validating [0 <= j < k] on every step.
    @param rand Index generator for upper bound [k >= 2].
    @param a Target array. *)
let shuffle ~(rand : int -> int) (a : 'a array) : unit =
  for i = length a - 1 downto 1 do
    let bound = i + 1 in
    let j = rand bound in
    if j < 0 || j >= bound then
      invalid_arg "Array.shuffle: rand returned out-of-range index"
    else if j <> i then begin
      let tmp = unsafe_get a i in
      unsafe_set a i (unsafe_get a j);
      unsafe_set a j tmp
    end
  done

(** Restores the max-heap invariant for subtree rooted at [root] within [0 .. limit - 1].
    @param cmp Comparator.
    @param a Array backing the heap.
    @param root Subtree root index.
    @param limit Exclusive heap upper bound. *)
let heap_sift_down (cmp : 'a -> 'a -> int) (a : 'a array) (root : int) (limit : int) : unit =
  let parent = ref root in
  let value = unsafe_get a root in
  let cont = ref true in
  while !cont do
    let left = (!parent lsl 1) + 1 in
    if left >= limit then
      cont := false
    else begin
      let right = left + 1 in
      let child =
        if right < limit && cmp (unsafe_get a left) (unsafe_get a right) < 0 then
          right
        else
          left
      in
      let child_val = unsafe_get a child in
      if cmp value child_val < 0 then begin
        unsafe_set a !parent child_val;
        parent := child
      end else
        cont := false
    end
  done;
  unsafe_set a !parent value

(** Guaranteed [O(n log n)] worst-case constant-space in-place heap sort.
    @param cmp Comparator.
    @param a Target array mutated in place. *)
let sort (cmp : 'a -> 'a -> int) (a : 'a array) : unit =
  let n = length a in
  if n > 1 then begin
    for start = (n lsr 1) - 1 downto 0 do
      heap_sift_down cmp a start n
    done;
    for end_idx = n - 1 downto 1 do
      let top = unsafe_get a 0 in
      unsafe_set a 0 (unsafe_get a end_idx);
      unsafe_set a end_idx top;
      heap_sift_down cmp a 0 end_idx
    done
  end

(** Sorts small subarray [a.(lo .. hi - 1)] stably in place via insertion sort.
    @param cmp Comparator.
    @param a Target array.
    @param lo Inclusive lower bound.
    @param hi Exclusive upper bound. *)
let insertion_sort_range (cmp : 'a -> 'a -> int) (a : 'a array) (lo : int) (hi : int) : unit =
  for i = lo + 1 to hi - 1 do
    let key = unsafe_get a i in
    let j = ref (i - 1) in
    while !j >= lo && cmp (unsafe_get a !j) key > 0 do
      unsafe_set a (!j + 1) (unsafe_get a !j);
      decr j
    done;
    unsafe_set a (!j + 1) key
  done

(** Merges adjacent sorted runs [src.(lo .. mid - 1)] and [src.(mid .. hi - 1)] into [dst.(lo .. hi - 1)].
    @param cmp Comparator.
    @param src Source array.
    @param dst Destination array.
    @param lo Inclusive left start.
    @param mid Exclusive left end / inclusive right start.
    @param hi Exclusive right end. *)
let merge_runs
    (cmp : 'a -> 'a -> int)
    (src : 'a array)
    (dst : 'a array)
    (lo : int)
    (mid : int)
    (hi : int) : unit =
  let i = ref lo in
  let j = ref mid in
  for k = lo to hi - 1 do
    if !i < mid && (!j >= hi || cmp (unsafe_get src !i) (unsafe_get src !j) <= 0) then begin
      unsafe_set dst k (unsafe_get src !i);
      incr i
    end else begin
      unsafe_set dst k (unsafe_get src !j);
      incr j
    end
  done

(** Bottom-up stable merge sort seeded with 16-element insertion-sorted runs.
    @param cmp Comparator.
    @param a Target array mutated in place. *)
let stable_sort (cmp : 'a -> 'a -> int) (a : 'a array) : unit =
  let n = length a in
  if n <= 16 then
    insertion_sort_range cmp a 0 n
  else begin
    let run = 16 in
    let start = ref 0 in
    while !start < n do
      let stop = if !start + run < n then !start + run else n in
      insertion_sort_range cmp a !start stop;
      start := stop
    done;
    let scratch = copy a in
    let width = ref run in
    let in_a = ref true in
    while !width < n do
      let src = if !in_a then a else scratch in
      let dst = if !in_a then scratch else a in
      let lo = ref 0 in
      let step = !width lsl 1 in
      while !lo < n do
        let mid = if !lo + !width < n then !lo + !width else n in
        let hi = if !lo + step < n then !lo + step else n in
        if mid < hi then
          merge_runs cmp src dst !lo mid hi
        else
          blit src !lo dst !lo (hi - !lo);
        lo := hi
      done;
      width := step;
      in_a := not !in_a
    done;
    if not !in_a then
      blit scratch 0 a 0 n
  end

(** Fast hybrid insertion + merge sort (guaranteed [O(n log n)] and stable).
    @param cmp Comparator.
    @param a Target array mutated in place. *)
let fast_sort (cmp : 'a -> 'a -> int) (a : 'a array) : unit =
  stable_sort cmp a

(** Produces a lazy sequence reading [a] live on demand.
    @param a Source array.
    @return Lazy sequence. *)
let to_seq (a : 'a array) : 'a Seq.t =
  fun () ->
    let idx = ref 0 in
    fun () ->
      let cur = !idx in
      if cur >= length a then
        None
      else begin
        idx := cur + 1;
        Some (unsafe_get a cur)
      end

(** Produces an indexed lazy sequence reading [a] live on demand.
    @param a Source array.
    @return Indexed lazy sequence. *)
let to_seqi (a : 'a array) : (int * 'a) Seq.t =
  fun () ->
    let idx = ref 0 in
    fun () ->
      let cur = !idx in
      if cur >= length a then
        None
      else begin
        idx := cur + 1;
        Some (cur, unsafe_get a cur)
      end

(** Materializes lazy sequence [s] into a fresh array via reversed list accumulation.
    @param s Source sequence.
    @return Fresh array. *)
let of_seq (s : 'a Seq.t) : 'a array =
  let next = s () in
  let rec collect (count : int) (rev_acc : 'a list) : int * 'a list =
    match next () with
    | None -> (count, rev_acc)
    | Some x -> collect (count + 1) (x :: rev_acc)
  in
  let (n, rev_items) = collect 0 [] in
  match rev_items with
  | [] -> [||]
  | last :: rest ->
    let res = make n last in
    let rec write_back (idx : int) (xs : 'a list) : unit =
      match xs with
      | [] -> ()
      | x :: tl ->
        unsafe_set res idx x;
        write_back (idx - 1) tl
    in
    write_back (n - 2) rest;
    res

(** Monomorphic unboxed [floatarray] operations ([Double_array_tag = 254]). *)
module Floatarray = struct
  (** Alias for flat unboxed [floatarray]. *)
  type t = floatarray

  (** Allocates a flat [floatarray] of length [n] via runtime primitive. *)
  external raw_create : int -> floatarray = "caml_floatarray_create"

  (** Returns the number of unboxed doubles in [a]. *)
  external length : floatarray -> int = "%floatarray_length"

  (** Unchecked unboxed float read at [i]. *)
  external unsafe_get : floatarray -> int -> float = "%floatarray_unsafe_get"

  (** Unchecked unboxed float write at [i]. *)
  external unsafe_set : floatarray -> int -> float -> unit = "%floatarray_unsafe_set"

  (** Allocates a flat [floatarray] of length [n] after checking [n >= 0].
      @param n Desired length (>= 0).
      @return Fresh [floatarray]. *)
  let create (n : int) : floatarray =
    if n < 0 then
      invalid_arg "Floatarray.create"
    else
      raw_create n

  (** Bounds-checked read of unboxed float at [i].
      @param a Flat float array.
      @param i Zero-based index.
      @return Float at [i]. *)
  let get (a : floatarray) (i : int) : float =
    if i < 0 || i >= length a then
      invalid_arg "index out of bounds"
    else
      unsafe_get a i

  (** Bounds-checked write of unboxed float [v] at [i].
      @param a Flat float array.
      @param i Zero-based index.
      @param v Float value to store. *)
  let set (a : floatarray) (i : int) (v : float) : unit =
    if i < 0 || i >= length a then
      invalid_arg "index out of bounds"
    else
      unsafe_set a i v
end
