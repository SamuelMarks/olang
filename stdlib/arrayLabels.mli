(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [ArrayLabels] — labeled
    counterparts to {!Array} operations. *)

(** Alias for the built-in mutable array type ['a array]. *)
type 'a t = 'a array

(** Alias for flat unboxed [Array.floatarray]. *)
type floatarray = Array.floatarray

(** Returns the number of elements in array [a].
    @param a Source array.
    @return Element count. *)
val length : 'a array -> int

(** Bounds-checked element read at index [i].
    @param a Source array.
    @param i Zero-based index.
    @return Element at [i]. *)
val get : 'a array -> int -> 'a

(** Bounds-checked element write at index [i].
    @param a Target array.
    @param i Zero-based index.
    @param v Replacement value. *)
val set : 'a array -> int -> 'a -> unit

(** Allocates a fresh array of length [n] filled with [x].
    @param n Desired length (>= 0).
    @param x Initial value.
    @return Fresh array. *)
val make : int -> 'a -> 'a array

(** Allocates a fresh flat [float array] of length [n] filled with [0.0].
    @param n Desired length (>= 0).
    @return Fresh [float array]. *)
val create_float : int -> float array

(** Allocates an array of length [n] initialized with [f i].
    @param n Desired length (>= 0).
    @param f Index-to-element generator.
    @return Fresh array. *)
val init : int -> f:(int -> 'a) -> 'a array

(** Allocates a two-dimensional [dimx] by [dimy] matrix filled with [x].
    @param dimx Outer dimension.
    @param dimy Inner dimension.
    @param x Fill value.
    @return Matrix array. *)
val make_matrix : dimx:int -> dimy:int -> 'a -> 'a array array

(** Allocates a two-dimensional [dimx] by [dimy] matrix initialized with [f i j].
    @param dimx Outer dimension.
    @param dimy Inner dimension.
    @param f Coordinate initializer.
    @return Matrix array. *)
val init_matrix : dimx:int -> dimy:int -> f:(int -> int -> 'a) -> 'a array array

(** Concatenates [a1] and [a2] into a fresh array.
    @param a1 Prefix array.
    @param a2 Suffix array.
    @return Concatenated array. *)
val append : 'a array -> 'a array -> 'a array

(** Concatenates a list of arrays into a single fresh array.
    @param al List of arrays.
    @return Concatenated array. *)
val concat : 'a array list -> 'a array

(** Extracts subarray [a.(pos .. pos + len - 1)].
    @param a Source array.
    @param pos Start index.
    @param len Subarray length.
    @return Fresh subarray. *)
val sub : 'a array -> pos:int -> len:int -> 'a array

(** Returns a shallow copy of [a].
    @param a Source array.
    @return Fresh copy. *)
val copy : 'a array -> 'a array

(** Fills [a.(pos .. pos + len - 1)] with [x].
    @param a Target array.
    @param pos Start index.
    @param len Element count.
    @param x Fill value. *)
val fill : 'a array -> pos:int -> len:int -> 'a -> unit

(** Copies [len] elements from [src] at [src_pos] into [dst] at [dst_pos].
    @param src Source array.
    @param src_pos Source start index.
    @param dst Destination array.
    @param dst_pos Destination start index.
    @param len Element count. *)
val blit : src:'a array -> src_pos:int -> dst:'a array -> dst_pos:int -> len:int -> unit

(** Converts [a] to a list.
    @param a Source array.
    @return Element list. *)
val to_list : 'a array -> 'a list

(** Converts list [l] to a fresh array.
    @param l Source list.
    @return Fresh array. *)
val of_list : 'a list -> 'a array

(** Applies [f] sequentially to each element of [a].
    @param f Element callback.
    @param a Source array. *)
val iter : f:('a -> unit) -> 'a array -> unit

(** Applies [f i a.(i)] sequentially across [a].
    @param f Indexed element callback.
    @param a Source array. *)
val iteri : f:(int -> 'a -> unit) -> 'a array -> unit

(** Maps [f] over [a] into a fresh array.
    @param f Mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
val map : f:('a -> 'b) -> 'a array -> 'b array

(** Maps [f] in place over [a].
    @param f In-place endomorphism.
    @param a Target array. *)
val map_inplace : f:('a -> 'a) -> 'a array -> unit

(** Maps [f i a.(i)] over [a] into a fresh array.
    @param f Indexed mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
val mapi : f:(int -> 'a -> 'b) -> 'a array -> 'b array

(** Maps [f i a.(i)] in place over [a].
    @param f Indexed endomorphism.
    @param a Target array. *)
val mapi_inplace : f:(int -> 'a -> 'a) -> 'a array -> unit

(** Left-to-right fold over [a].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param a Source array.
    @return Final accumulator. *)
val fold_left : f:('acc -> 'a -> 'acc) -> init:'acc -> 'a array -> 'acc

(** Combined left fold and map over [a].
    @param f Step returning [(acc', elem')].
    @param init Initial accumulator.
    @param a Source array.
    @return Pair [(final_acc, mapped_array)]. *)
val fold_left_map : f:('acc -> 'a -> 'acc * 'b) -> init:'acc -> 'a array -> 'acc * 'b array

(** Right-to-left fold over [a].
    @param f Accumulator step.
    @param a Source array.
    @param init Initial accumulator.
    @return Final accumulator. *)
val fold_right : f:('a -> 'acc -> 'acc) -> 'a array -> init:'acc -> 'acc

(** Simultaneous iteration over equal-length arrays [a] and [b].
    @param f Binary callback.
    @param a First array.
    @param b Second array. *)
val iter2 : f:('a -> 'b -> unit) -> 'a array -> 'b array -> unit

(** Simultaneous map over equal-length arrays [a] and [b].
    @param f Binary mapping function.
    @param a First array.
    @param b Second array.
    @return Mapped fresh array. *)
val map2 : f:('a -> 'b -> 'c) -> 'a array -> 'b array -> 'c array

(** Universal quantifier over [a].
    @param f Predicate.
    @param a Source array.
    @return [true] if [f] holds for every element. *)
val for_all : f:('a -> bool) -> 'a array -> bool

(** Existential quantifier over [a].
    @param f Predicate.
    @param a Source array.
    @return [true] if [f] holds for at least one element. *)
val exists : f:('a -> bool) -> 'a array -> bool

(** Binary universal quantifier over equal-length arrays [a] and [b].
    @param f Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [f] holds for all index pairs. *)
val for_all2 : f:('a -> 'b -> bool) -> 'a array -> 'b array -> bool

(** Binary existential quantifier over equal-length arrays [a] and [b].
    @param f Binary predicate.
    @param a First array.
    @param b Second array.
    @return [true] if [f] holds for some index pair. *)
val exists2 : f:('a -> 'b -> bool) -> 'a array -> 'b array -> bool

(** Structural membership test ([=]).
    @param x Needle value.
    @param set Haystack array.
    @return [true] if [x] appears in [set]. *)
val mem : 'a -> set:'a array -> bool

(** Physical membership test ([==]).
    @param x Needle value.
    @param set Haystack array.
    @return [true] if [x] physically appears in [set]. *)
val memq : 'a -> set:'a array -> bool

(** Returns the first element satisfying [f], or [None].
    @param f Predicate.
    @param a Source array.
    @return Matching element option. *)
val find_opt : f:('a -> bool) -> 'a array -> 'a option

(** Returns the first index [i] satisfying [f a.(i)], or [None].
    @param f Predicate.
    @param a Source array.
    @return Matching index option. *)
val find_index : f:('a -> bool) -> 'a array -> int option

(** Returns the first [Some y] produced by [f], or [None].
    @param f Partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
val find_map : f:('a -> 'b option) -> 'a array -> 'b option

(** Returns the first [Some y] produced by [f i a.(i)], or [None].
    @param f Indexed partial mapper.
    @param a Source array.
    @return First [Some] result or [None]. *)
val find_mapi : f:(int -> 'a -> 'b option) -> 'a array -> 'b option

(** Splits an array of pairs into a pair of arrays.
    @param a Array of pairs.
    @return Pair of component arrays. *)
val split : ('a * 'b) array -> 'a array * 'b array

(** Combines two equal-length arrays into an array of pairs.
    @param a First array.
    @param b Second array.
    @return Array of pairs. *)
val combine : 'a array -> 'b array -> ('a * 'b) array

(** Fisher-Yates in-place shuffle driven by [rand].
    @param rand Index generator.
    @param a Target array. *)
val shuffle : rand:(int -> int) -> 'a array -> unit

(** In-place [O(n log n)] heap sort.
    @param cmp Comparator.
    @param a Target array. *)
val sort : cmp:('a -> 'a -> int) -> 'a array -> unit

(** In-place [O(n log n)] stable merge sort.
    @param cmp Comparator.
    @param a Target array. *)
val stable_sort : cmp:('a -> 'a -> int) -> 'a array -> unit

(** In-place fast hybrid sort.
    @param cmp Comparator.
    @param a Target array. *)
val fast_sort : cmp:('a -> 'a -> int) -> 'a array -> unit

(** Returns a lazy sequence over [a].
    @param a Source array.
    @return Lazy sequence. *)
val to_seq : 'a array -> unit -> unit -> 'a option

(** Returns an indexed lazy sequence over [a].
    @param a Source array.
    @return Indexed lazy sequence. *)
val to_seqi : 'a array -> unit -> unit -> (int * 'a) option

(** Materializes lazy sequence [s] into a fresh array.
    @param s Source sequence.
    @return Fresh array. *)
val of_seq : (unit -> unit -> 'a option) -> 'a array

(** Unchecked element read at [i].
    @param a Source array.
    @param i In-bounds index.
    @return Element at [i]. *)
val unsafe_get : 'a array -> int -> 'a

(** Unchecked element write at [i].
    @param a Target array.
    @param i In-bounds index.
    @param v Replacement value. *)
val unsafe_set : 'a array -> int -> 'a -> unit

(** Re-export of {!Array.Floatarray}. *)
module rec Floatarray : sig
  (** Alias for flat unboxed [floatarray]. *)
  type t = floatarray

  (** Allocates a flat [floatarray] of length [n].
      @param n Desired length (>= 0).
      @return Fresh [floatarray]. *)
  val create : int -> floatarray

  (** Returns the number of floats in [a].
      @param a Flat float array.
      @return Element count. *)
  val length : floatarray -> int

  (** Bounds-checked float read at [i].
      @param a Flat float array.
      @param i Zero-based index.
      @return Float at [i]. *)
  val get : floatarray -> int -> float

  (** Bounds-checked float write at [i].
      @param a Flat float array.
      @param i Zero-based index.
      @param v Float value. *)
  val set : floatarray -> int -> float -> unit

  (** Unchecked float read at [i].
      @param a Flat float array.
      @param i In-bounds index.
      @return Float at [i]. *)
  val unsafe_get : floatarray -> int -> float

  (** Unchecked float write at [i].
      @param a Flat float array.
      @param i In-bounds index.
      @param v Float value. *)
  val unsafe_set : floatarray -> int -> float -> unit
end
