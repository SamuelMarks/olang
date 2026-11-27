(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [ArrayLabels] — labeled
    wrappers delegating to {!Array}. *)

(** Alias for the built-in mutable array type ['a array]. *)
type 'a t = 'a array

(** Alias for flat unboxed [Array.floatarray]. *)
type floatarray = Array.floatarray

(** Returns the number of elements in array [a].
    @param a Source array.
    @return Element count. *)
let length (a : 'a array) : int = Array.length a

(** Bounds-checked element read at index [i].
    @param a Source array.
    @param i Zero-based index.
    @return Element at [i]. *)
let get (a : 'a array) (i : int) : 'a = Array.get a i

(** Bounds-checked element write at index [i].
    @param a Target array.
    @param i Zero-based index.
    @param v Replacement value. *)
let set (a : 'a array) (i : int) (v : 'a) : unit = Array.set a i v

(** Allocates a fresh array of length [n] filled with [x].
    @param n Desired length (>= 0).
    @param x Initial value.
    @return Fresh array. *)
let make (n : int) (x : 'a) : 'a array = Array.make n x

(** Allocates a fresh flat [float array] of length [n] filled with [0.0].
    @param n Desired length (>= 0).
    @return Fresh [float array]. *)
let create_float (n : int) : float array = Array.create_float n

(** Allocates an array of length [n] initialized with [f i].
    @param n Desired length (>= 0).
    @param f Index-to-element generator.
    @return Fresh array. *)
let init (n : int) ~(f : int -> 'a) : 'a array = Array.init n f

(** Allocates a two-dimensional [dimx] by [dimy] matrix filled with [x].
    @param dimx Outer dimension.
    @param dimy Inner dimension.
    @param x Fill value.
    @return Matrix array. *)
let make_matrix ~(dimx : int) ~(dimy : int) (x : 'a) : 'a array array =
  Array.make_matrix dimx dimy x

(** Allocates a two-dimensional [dimx] by [dimy] matrix initialized with [f i j].
    @param dimx Outer dimension.
    @param dimy Inner dimension.
    @param f Coordinate initializer.
    @return Matrix array. *)
let init_matrix ~(dimx : int) ~(dimy : int) ~(f : int -> int -> 'a) : 'a array array =
  Array.init_matrix dimx dimy f

(** Concatenates [a1] and [a2] into a fresh array.
    @param a1 Prefix array.
    @param a2 Suffix array.
    @return Concatenated array. *)
let append (a1 : 'a array) (a2 : 'a array) : 'a array = Array.append a1 a2

(** Concatenates a list of arrays into a single fresh array.
    @param al List of arrays.
    @return Concatenated array. *)
let concat (al : 'a array list) : 'a array = Array.concat al

(** Extracts subarray [a.(pos .. pos + len - 1)].
    @param a Source array.
    @param pos Start index.
    @param len Subarray length.
    @return Fresh subarray. *)
let sub (a : 'a array) ~(pos : int) ~(len : int) : 'a array = Array.sub a pos len

(** Returns a shallow copy of [a].
    @param a Source array.
    @return Fresh copy. *)
let copy (a : 'a array) : 'a array = Array.copy a

(** Fills [a.(pos .. pos + len - 1)] with [x].
    @param a Target array.
    @param pos Start index.
    @param len Element count.
    @param x Fill value. *)
let fill (a : 'a array) ~(pos : int) ~(len : int) (x : 'a) : unit =
  Array.fill a pos len x

(** Copies [len] elements from [src] at [src_pos] into [dst] at [dst_pos].
    @param src Source array.
    @param src_pos Source start index.
    @param dst Destination array.
    @param dst_pos Destination start index.
    @param len Element count. *)
let blit
    ~(src : 'a array)
    ~(src_pos : int)
    ~(dst : 'a array)
    ~(dst_pos : int)
    ~(len : int) : unit =
  Array.blit src src_pos dst dst_pos len

(** Converts [a] to a list.
    @param a Source array.
    @return Element list. *)
let to_list (a : 'a array) : 'a list = Array.to_list a

(** Converts list [l] to a fresh array.
    @param l Source list.
    @return Fresh array. *)
let of_list (l : 'a list) : 'a array = Array.of_list l

(** Applies [f] sequentially to each element of [a].
    @param f Element callback.
    @param a Source array. *)
let iter ~(f : 'a -> unit) (a : 'a array) : unit = Array.iter f a

(** Applies [f i a.(i)] sequentially across [a].
    @param f Indexed element callback.
    @param a Source array. *)
let iteri ~(f : int -> 'a -> unit) (a : 'a array) : unit = Array.iteri f a

(** Maps [f] over [a] into a fresh array.
    @param f Mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
let map ~(f : 'a -> 'b) (a : 'a array) : 'b array = Array.map f a

(** Maps [f] in place over [a].
    @param f In-place endomorphism.
    @param a Target array. *)
let map_inplace ~(f : 'a -> 'a) (a : 'a array) : unit = Array.map_inplace f a

(** Maps [f i a.(i)] over [a] into a fresh array.
    @param f Indexed mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
let mapi ~(f : int -> 'a -> 'b) (a : 'a array) : 'b array = Array.mapi f a

(** Maps [f i a.(i)] in place over [a].
    @param f Indexed endomorphism.
    @param a Target array. *)
let mapi_inplace ~(f : int -> 'a -> 'a) (a : 'a array) : unit = Array.mapi_inplace f a

(** Left-to-right fold over [a].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param a Source array.
    @return Final accumulator. *)
let fold_left ~(f : 'acc -> 'a -> 'acc) ~(init : 'acc) (a : 'a array) : 'acc =
  Array.fold_left f init a

(** Combined left fold and map over [a].
    @param f Step returning [(acc', elem')].
    @param init Initial accumulator.
    @param a Source array.
    @return Pair [(final_acc, mapped_array)]. *)
let fold_left_map
    ~(f : 'acc -> 'a -> 'acc * 'b)
    ~(init : 'acc)
    (a : 'a array) : 'acc * 'b array =
  Array.fold_left_map f init a

(** Right-to-left fold over [a].
    @param f Accumulator step.
    @param a Source array.
    @param init Initial accumulator.
    @return Final accumulator. *)
let fold_right ~(f : 'a -> 'acc -> 'acc) (a : 'a array) ~(init : 'acc) : 'acc =
  Array.fold_right f a init

(** Simultaneous iteration over equal-length arrays [a] and [b].
    @param f Binary callback.
    @param a First array.
    @param b Second array. *)
let iter2 ~(f : 'a -> 'b -> unit) (a : 'a array) (b : 'b array) : unit =
  Array.iter2 f a b

(** Simultaneous map over equal-length arrays [a] and [b].
    @param f Binary mapping function.
    @param a First array.
    @param b Second array.
    @return Mapped fresh array. *)
let map2 ~(f : 'a -> 'b -> 'c) (a : 'a array) (b : 'b array) : 'c array =
  Array.map2 f a b

(** Universal quantifier over [a].
    @param f Predicate.
    @param a Source array.
    @return [true] if [f] holds for every element. *)
let for_all ~(f : 'a -> bool) (a : 'a array) : bool = Array.for_all f a

(** Existential quantifier over [a].
    @param f Predicate.
    @param a Source array.
    @return [true] if [f] holds for at least one element. *)
let exists ~(f : 'a -> bool) (a : 'a array) : bool = Array.exists f a

(** Binary universal quantifier over equal-length arrays [a] and [b].
    @param f Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [f] holds for all index pairs. *)
let for_all2 ~(f : 'a -> 'b -> bool) (a : 'a array) (b : 'b array) : bool =
  Array.for_all2 f a b

(** Binary existential quantifier over equal-length arrays [a] and [b].
    @param f Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [f] holds for some index pair. *)
let exists2 ~(f : 'a -> 'b -> bool) (a : 'a array) (b : 'b array) : bool =
  Array.exists2 f a b

(** Structural membership test ([=]).
    @param x Needle value.
    @param set Haystack array.
    @return [true] if [x] appears in [set]. *)
let mem (x : 'a) ~(set : 'a array) : bool = Array.mem x set

(** Physical membership test ([==]).
    @param x Needle value.
    @param set Haystack array.
    @return [true] if [x] physically appears in [set]. *)
let memq (x : 'a) ~(set : 'a array) : bool = Array.memq x set

(** Returns the first element satisfying [f], or [None].
    @param f Predicate.
    @param a Source array.
    @return Matching element option. *)
let find_opt ~(f : 'a -> bool) (a : 'a array) : 'a option = Array.find_opt f a

(** Returns the first index [i] satisfying [f a.(i)], or [None].
    @param f Predicate.
    @param a Source array.
    @return Matching index option. *)
let find_index ~(f : 'a -> bool) (a : 'a array) : int option = Array.find_index f a

(** Returns the first [Some y] produced by [f], or [None].
    @param f Partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
let find_map ~(f : 'a -> 'b option) (a : 'a array) : 'b option = Array.find_map f a

(** Returns the first [Some y] produced by [f i a.(i)], or [None].
    @param f Indexed partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
let find_mapi ~(f : int -> 'a -> 'b option) (a : 'a array) : 'b option =
  Array.find_mapi f a

(** Splits an array of pairs into a pair of arrays.
    @param a Array of pairs.
    @return Pair of component arrays. *)
let split (a : ('a * 'b) array) : 'a array * 'b array = Array.split a

(** Combines two equal-length arrays into an array of pairs.
    @param a First array.
    @param b Second array.
    @return Array of pairs. *)
let combine (a : 'a array) (b : 'b array) : ('a * 'b) array = Array.combine a b

(** Fisher-Yates in-place shuffle driven by [rand].
    @param rand Index generator.
    @param a Target array. *)
let shuffle ~(rand : int -> int) (a : 'a array) : unit = Array.shuffle ~rand a

(** In-place [O(n log n)] heap sort.
    @param cmp Comparator.
    @param a Target array. *)
let sort ~(cmp : 'a -> 'a -> int) (a : 'a array) : unit = Array.sort cmp a

(** In-place [O(n log n)] stable merge sort.
    @param cmp Comparator.
    @param a Target array. *)
let stable_sort ~(cmp : 'a -> 'a -> int) (a : 'a array) : unit = Array.stable_sort cmp a

(** In-place fast hybrid sort.
    @param cmp Comparator.
    @param a Target array. *)
let fast_sort ~(cmp : 'a -> 'a -> int) (a : 'a array) : unit = Array.fast_sort cmp a

(** Returns a lazy sequence over [a].
    @param a Source array.
    @return Lazy sequence. *)
let to_seq (a : 'a array) : 'a Seq.t = Array.to_seq a

(** Returns an indexed lazy sequence over [a].
    @param a Source array.
    @return Indexed lazy sequence. *)
let to_seqi (a : 'a array) : (int * 'a) Seq.t = Array.to_seqi a

(** Materializes lazy sequence [s] into a fresh array.
    @param s Source sequence.
    @return Fresh array. *)
let of_seq (s : 'a Seq.t) : 'a array = Array.of_seq s

(** Unchecked element read at [i].
    @param a Source array.
    @param i In-bounds index.
    @return Element at [i]. *)
let unsafe_get (a : 'a array) (i : int) : 'a = Array.unsafe_get a i

(** Unchecked element write at [i].
    @param a Target array.
    @param i In-bounds index.
    @param v Replacement value. *)
let unsafe_set (a : 'a array) (i : int) (v : 'a) : unit = Array.unsafe_set a i v

(** Re-export of {!Array.Floatarray}. *)
module Floatarray = Array.Floatarray
