(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Iarray] — covariant immutable
    contiguous arrays (OCaml 5.4+) with defensive copies across mutable boundaries. *)

(** Covariant alias for the built-in immutable array type [+'a iarray]. *)
type +'a t = 'a iarray

(** Freezes a freshly allocated private ['a array] that never escapes mutably. *)
external freeze_fresh : 'a array -> 'a iarray = "%identity"

(** Borrows an ['a iarray] strictly for read-only {!Array} inspection helpers. *)
external readonly_view : 'a iarray -> 'a array = "%identity"

(** Returns the number of elements in immutable array [ia].
    @param ia Source immutable array.
    @return Element count (>= 0). *)
let length (ia : 'a iarray) : int =
  Array.length (readonly_view ia)

(** Tests whether [ia] has zero elements.
    @param ia Source immutable array.
    @return [true] iff [length ia = 0]. *)
let is_empty (ia : 'a iarray) : bool =
  length ia = 0

(** Unchecked element read at [i].
    @param ia Source immutable array.
    @param i In-bounds index.
    @return Element at [i]. *)
let unsafe_get (ia : 'a iarray) (i : int) : 'a =
  Array.unsafe_get (readonly_view ia) i

(** Bounds-checked element read at [i].
    @param ia Source immutable array.
    @param i Zero-based index.
    @return Element at [i]. *)
let get (ia : 'a iarray) (i : int) : 'a =
  Array.get (readonly_view ia) i

(** Allocates an immutable array of length [n] initialized with [f i].
    @param n Desired length (>= 0).
    @param f Index-to-element generator.
    @return Fresh immutable array. *)
let init (n : int) (f : int -> 'a) : 'a iarray =
  if n < 0 then
    invalid_arg "Iarray.init"
  else if n = 0 then
    freeze_fresh [||]
  else
    freeze_fresh (Array.init n f)

(** Concatenates immutable arrays [a1] and [a2].
    @param a1 Prefix immutable array.
    @param a2 Suffix immutable array.
    @return Fresh concatenated immutable array. *)
let append (a1 : 'a iarray) (a2 : 'a iarray) : 'a iarray =
  if is_empty a1 && is_empty a2 then
    freeze_fresh [||]
  else
    freeze_fresh (Array.append (readonly_view a1) (readonly_view a2))

(** Projects read-only views for a list of immutable arrays.
    @param al List of immutable arrays.
    @return List of read-only views in the same order. *)
let rec map_readonly_views (al : 'a iarray list) : 'a array list =
  match al with
  | [] -> []
  | hd :: tl -> readonly_view hd :: map_readonly_views tl

(** Concatenates a list of immutable arrays [al].
    @param al List of immutable arrays.
    @return Fresh concatenated immutable array. *)
let concat (al : 'a iarray list) : 'a iarray =
  freeze_fresh (Array.concat (map_readonly_views al))

(** Extracts immutable subarray [ia.(pos .. pos + len - 1)].
    @param ia Source immutable array.
    @param pos Start index.
    @param len Subarray length.
    @return Fresh immutable subarray. *)
let sub (ia : 'a iarray) (pos : int) (len : int) : 'a iarray =
  let alen = length ia in
  if pos < 0 || len < 0 || pos > alen - len then
    invalid_arg "Iarray.sub"
  else if len = 0 then
    freeze_fresh [||]
  else
    freeze_fresh (Array.sub (readonly_view ia) pos len)

(** Converts [ia] to a list preserving element order.
    @param ia Source immutable array.
    @return Element list. *)
let to_list (ia : 'a iarray) : 'a list =
  Array.to_list (readonly_view ia)

(** Allocates an immutable array containing the elements of list [l].
    @param l Source list.
    @return Fresh immutable array. *)
let of_list (l : 'a list) : 'a iarray =
  match l with
  | [] -> freeze_fresh [||]
  | _ -> freeze_fresh (Array.of_list l)

(** Allocates a defensive mutable copy of [ia].
    @param ia Source immutable array.
    @return Fresh mutable array copy. *)
let to_array (ia : 'a iarray) : 'a array =
  let n = length ia in
  if n = 0 then
    [||]
  else
    Array.sub (readonly_view ia) 0 n

(** Allocates a defensive immutable copy of mutable array [a].
    @param a Source mutable array.
    @return Fresh immutable array copy. *)
let of_array (a : 'a array) : 'a iarray =
  let n = Array.length a in
  if n = 0 then
    freeze_fresh [||]
  else
    freeze_fresh (Array.sub a 0 n)

(** Applies [f] sequentially to each element of [ia].
    @param f Element callback.
    @param ia Source immutable array. *)
let iter (f : 'a -> unit) (ia : 'a iarray) : unit =
  Array.iter f (readonly_view ia)

(** Applies [f i (get ia i)] sequentially across [ia].
    @param f Indexed element callback.
    @param ia Source immutable array. *)
let iteri (f : int -> 'a -> unit) (ia : 'a iarray) : unit =
  Array.iteri f (readonly_view ia)

(** Maps [f] left-to-right over [ia] into a fresh immutable array.
    @param f Mapping function.
    @param ia Source immutable array.
    @return Mapped immutable array. *)
let map (f : 'a -> 'b) (ia : 'a iarray) : 'b iarray =
  if is_empty ia then
    freeze_fresh [||]
  else
    freeze_fresh (Array.map f (readonly_view ia))

(** Maps [f i (get ia i)] left-to-right over [ia] into a fresh immutable array.
    @param f Indexed mapping function.
    @param ia Source immutable array.
    @return Mapped immutable array. *)
let mapi (f : int -> 'a -> 'b) (ia : 'a iarray) : 'b iarray =
  if is_empty ia then
    freeze_fresh [||]
  else
    freeze_fresh (Array.mapi f (readonly_view ia))

(** Left-to-right fold over [ia].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param ia Source immutable array.
    @return Final accumulator. *)
let fold_left (f : 'acc -> 'a -> 'acc) (init : 'acc) (ia : 'a iarray) : 'acc =
  Array.fold_left f init (readonly_view ia)

(** Combined left fold and map over [ia].
    @param f Step returning [(acc', elem')].
    @param init Initial accumulator.
    @param ia Source immutable array.
    @return Pair [(final_acc, mapped_iarray)]. *)
let fold_left_map (f : 'acc -> 'a -> 'acc * 'b) (init : 'acc) (ia : 'a iarray) : 'acc * 'b iarray =
  let (acc, mapped) = Array.fold_left_map f init (readonly_view ia) in
  (acc, freeze_fresh mapped)

(** Right-to-left fold over [ia].
    @param f Accumulator step.
    @param ia Source immutable array.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold_right (f : 'a -> 'acc -> 'acc) (ia : 'a iarray) (init : 'acc) : 'acc =
  Array.fold_right f (readonly_view ia) init

(** Simultaneous iteration over equal-length immutable arrays [a] and [b].
    @param f Binary callback.
    @param a First immutable array.
    @param b Second immutable array. *)
let iter2 (f : 'a -> 'b -> unit) (a : 'a iarray) (b : 'b iarray) : unit =
  if length a <> length b then
    invalid_arg "Iarray.iter2: arrays must have the same length"
  else
    Array.iter2 f (readonly_view a) (readonly_view b)

(** Simultaneous map over equal-length immutable arrays [a] and [b].
    @param f Binary mapping function.
    @param a First immutable array.
    @param b Second immutable array.
    @return Mapped immutable array. *)
let map2 (f : 'a -> 'b -> 'c) (a : 'a iarray) (b : 'b iarray) : 'c iarray =
  if length a <> length b then
    invalid_arg "Iarray.map2: arrays must have the same length"
  else if is_empty a then
    freeze_fresh [||]
  else
    freeze_fresh (Array.map2 f (readonly_view a) (readonly_view b))

(** Universal quantifier over [ia].
    @param p Predicate.
    @param ia Source immutable array.
    @return [true] iff [p] holds for every element. *)
let for_all (p : 'a -> bool) (ia : 'a iarray) : bool =
  Array.for_all p (readonly_view ia)

(** Existential quantifier over [ia].
    @param p Predicate.
    @param ia Source immutable array.
    @return [true] iff [p] holds for at least one element. *)
let exists (p : 'a -> bool) (ia : 'a iarray) : bool =
  Array.exists p (readonly_view ia)

(** Binary universal quantifier over equal-length immutable arrays [a] and [b].
    @param p Binary predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [p] holds at every index. *)
let for_all2 (p : 'a -> 'b -> bool) (a : 'a iarray) (b : 'b iarray) : bool =
  if length a <> length b then
    invalid_arg "Iarray.for_all2: arrays must have the same length"
  else
    Array.for_all2 p (readonly_view a) (readonly_view b)

(** Binary existential quantifier over equal-length immutable arrays [a] and [b].
    @param p Binary predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [p] holds at some index. *)
let exists2 (p : 'a -> 'b -> bool) (a : 'a iarray) (b : 'b iarray) : bool =
  if length a <> length b then
    invalid_arg "Iarray.exists2: arrays must have the same length"
  else
    Array.exists2 p (readonly_view a) (readonly_view b)

(** Structural membership test ([=]).
    @param x Needle value.
    @param ia Haystack immutable array.
    @return [true] if found. *)
let mem (x : 'a) (ia : 'a iarray) : bool =
  Array.mem x (readonly_view ia)

(** Physical membership test ([==]).
    @param x Needle value.
    @param ia Haystack immutable array.
    @return [true] if physically found. *)
let memq (x : 'a) (ia : 'a iarray) : bool =
  Array.memq x (readonly_view ia)

(** Returns the first element satisfying [p], or [None].
    @param p Predicate.
    @param ia Source immutable array.
    @return Matching element option. *)
let find_opt (p : 'a -> bool) (ia : 'a iarray) : 'a option =
  Array.find_opt p (readonly_view ia)

(** Returns the first index [i] where [p (get ia i)] holds, or [None].
    @param p Predicate.
    @param ia Source immutable array.
    @return Matching index option. *)
let find_index (p : 'a -> bool) (ia : 'a iarray) : int option =
  Array.find_index p (readonly_view ia)

(** Returns the first [Some y] produced by [f], or [None].
    @param f Partial mapper.
    @param ia Source immutable array.
    @return First [Some] result or [None]. *)
let find_map (f : 'a -> 'b option) (ia : 'a iarray) : 'b option =
  Array.find_map f (readonly_view ia)

(** Returns the first [Some y] produced by [f i (get ia i)], or [None].
    @param f Indexed partial mapper.
    @param ia Source immutable array.
    @return First [Some] result or [None]. *)
let find_mapi (f : int -> 'a -> 'b option) (ia : 'a iarray) : 'b option =
  Array.find_mapi f (readonly_view ia)

(** Splits an immutable array of pairs into a pair of immutable arrays.
    @param ia Immutable array of pairs.
    @return Pair of projected immutable arrays. *)
let split (ia : ('a * 'b) iarray) : 'a iarray * 'b iarray =
  let (xs, ys) = Array.split (readonly_view ia) in
  (freeze_fresh xs, freeze_fresh ys)

(** Zips two equal-length immutable arrays into an immutable array of pairs.
    @param a First immutable array.
    @param b Second immutable array.
    @return Immutable array of pairs. *)
let combine (a : 'a iarray) (b : 'b iarray) : ('a * 'b) iarray =
  if length a <> length b then
    invalid_arg "Iarray.combine: arrays must have the same length"
  else if is_empty a then
    freeze_fresh [||]
  else
    freeze_fresh (Array.combine (readonly_view a) (readonly_view b))

(** Returns a fresh heap-sorted immutable copy of [ia].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Sorted immutable array. *)
let sort (cmp : 'a -> 'a -> int) (ia : 'a iarray) : 'a iarray =
  if length ia <= 1 then
    ia
  else begin
    let tmp = to_array ia in
    Array.sort cmp tmp;
    freeze_fresh tmp
  end

(** Returns a fresh stably sorted immutable copy of [ia].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Stably sorted immutable array. *)
let stable_sort (cmp : 'a -> 'a -> int) (ia : 'a iarray) : 'a iarray =
  if length ia <= 1 then
    ia
  else begin
    let tmp = to_array ia in
    Array.stable_sort cmp tmp;
    freeze_fresh tmp
  end

(** Returns a fresh fast-sorted immutable copy of [ia].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Sorted immutable array. *)
let fast_sort (cmp : 'a -> 'a -> int) (ia : 'a iarray) : 'a iarray =
  stable_sort cmp ia

(** Lexicographic equality predicate over two immutable arrays.
    @param eq Element equality predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [length a = length b] and [eq] holds pointwise. *)
let equal (eq : 'a -> 'b -> bool) (a : 'a iarray) (b : 'b iarray) : bool =
  let na = length a in
  if na <> length b then
    false
  else
    let rec loop (i : int) : bool =
      if i >= na then true
      else if eq (unsafe_get a i) (unsafe_get b i) then loop (i + 1)
      else false
    in
    loop 0

(** Lexicographic total-order comparison over two immutable arrays.
    @param cmp Element comparator.
    @param a First immutable array.
    @param b Second immutable array.
    @return Negative, zero, or positive ordering result. *)
let compare (cmp : 'a -> 'b -> int) (a : 'a iarray) (b : 'b iarray) : int =
  let na = length a in
  let nb = length b in
  let common = if na < nb then na else nb in
  let rec loop (i : int) : int =
    if i >= common then
      if na < nb then -1 else if na > nb then 1 else 0
    else begin
      let c = cmp (unsafe_get a i) (unsafe_get b i) in
      if c <> 0 then c else loop (i + 1)
    end
  in
  loop 0

(** Produces a lazy sequence over [ia].
    @param ia Source immutable array.
    @return Lazy sequence. *)
let to_seq (ia : 'a iarray) : 'a Seq.t =
  let n = length ia in
  Seq.unfold
    (fun i -> if i >= n then None else Some (unsafe_get ia i, i + 1))
    0

(** Produces an indexed lazy sequence over [ia].
    @param ia Source immutable array.
    @return Indexed lazy sequence. *)
let to_seqi (ia : 'a iarray) : (int * 'a) Seq.t =
  let n = length ia in
  Seq.unfold
    (fun i -> if i >= n then None else Some ((i, unsafe_get ia i), i + 1))
    0

(** Materializes lazy sequence [s] into a fresh immutable array.
    @param s Source sequence.
    @return Fresh immutable array. *)
let of_seq (s : 'a Seq.t) : 'a iarray =
  freeze_fresh (Array.of_seq s)
