(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Array] — mutable contiguous
    fixed-length arrays with dynamic [Double_array_tag = 254] flat float dispatch. *)

(** Alias for the built-in mutable array type ['a array]. *)
type 'a t = 'a array

(** Contiguous unboxed IEEE-754 64-bit float array ([Double_array_tag = 254]). *)
type floatarray = float array

(** Returns the number of elements in array [a].
    @param a The array to measure.
    @return Element count (>= 0). *)
val length : 'a array -> int

(** Returns element number [i] of array [a] (0-indexed), unboxing transparently
    when [a] carries [Double_array_tag = 254].
    @param a Source array.
    @param i Zero-based element index.
    @return Element at index [i].
    @raise Invalid_argument if [i < 0 || i >= length a]. *)
val get : 'a array -> int -> 'a

(** Modifies array [a] in place, replacing element [i] with [v] and applying the
    generational write barrier or unboxed float store as dictated by [a]'s tag.
    @param a Target array.
    @param i Zero-based element index.
    @param v Replacement element value.
    @raise Invalid_argument if [i < 0 || i >= length a]. *)
val set : 'a array -> int -> 'a -> unit

(** Allocates a fresh array of length [n] initialized with [x] in every slot,
    selecting flat [Double_array_tag = 254] storage when [x] is a boxed float.
    @param n Desired length (>= 0).
    @param x Initial fill value.
    @return Freshly allocated array of length [n].
    @raise Invalid_argument if [n < 0]. *)
val make : int -> 'a -> 'a array

(** Allocates a fresh flat [float] array of length [n] initialized with [0.0].
    @param n Desired length (>= 0).
    @return Freshly allocated [float array] of length [n].
    @raise Invalid_argument if [n < 0]. *)
val create_float : int -> float array

(** Allocates a fresh array of length [n] whose element [i] is [f i], evaluated
    in increasing index order [0 .. n - 1].
    @param n Desired length (>= 0).
    @param f Generator function mapping index [i] to element value.
    @return Freshly allocated array of length [n].
    @raise Invalid_argument if [n < 0]. *)
val init : int -> (int -> 'a) -> 'a array

(** Allocates a two-dimensional array of dimensions [dimx] by [dimy] where each
    row is an independent array initialized with [x].
    @param dimx Outer dimension (>= 0).
    @param dimy Inner dimension (>= 0).
    @param x Initial fill value.
    @return Two-dimensional matrix array.
    @raise Invalid_argument if [dimx < 0 || dimy < 0]. *)
val make_matrix : int -> int -> 'a -> 'a array array

(** Allocates a two-dimensional array of dimensions [dimx] by [dimy] initialized
    at coordinates [(i, j)] with [f i j] (OCaml 5.2+).
    @param dimx Outer dimension (>= 0).
    @param dimy Inner dimension (>= 0).
    @param f Coordinate initializer [f row col].
    @return Two-dimensional matrix array.
    @raise Invalid_argument if [dimx < 0 || dimy < 0]. *)
val init_matrix : int -> int -> (int -> int -> 'a) -> 'a array array

(** Returns a fresh array containing the elements of [a1] followed by those of [a2].
    @param a1 Prefix array.
    @param a2 Suffix array.
    @return Concatenated fresh array. *)
val append : 'a array -> 'a array -> 'a array

(** Concatenates a list of arrays [al] into a single fresh array.
    @param al List of arrays to concatenate in order.
    @return Concatenated fresh array. *)
val concat : 'a array list -> 'a array

(** Extracts a fresh subarray of length [len] from [a] starting at [pos].
    @param a Source array.
    @param pos Starting index (>= 0).
    @param len Subarray length (>= 0).
    @return Fresh subarray [a.(pos .. pos + len - 1)].
    @raise Invalid_argument if [pos < 0 || len < 0 || pos + len > length a]. *)
val sub : 'a array -> int -> int -> 'a array

(** Returns a shallow copy of array [a].
    @param a Source array.
    @return Fresh array containing the same elements as [a]. *)
val copy : 'a array -> 'a array

(** Stores value [x] in slots [pos .. pos + len - 1] of array [a].
    @param a Target array.
    @param pos Starting index (>= 0).
    @param len Number of slots to fill (>= 0).
    @param x Value to store.
    @raise Invalid_argument if [pos < 0 || len < 0 || pos + len > length a]. *)
val fill : 'a array -> int -> int -> 'a -> unit

(** Copies [len] elements from [src] starting at [src_pos] into [dst] starting
    at [dst_pos], correctly handling overlapping regions when [src == dst].
    @param src Source array.
    @param src_pos Starting index in [src].
    @param dst Destination array.
    @param dst_pos Starting index in [dst].
    @param len Number of elements to copy.
    @raise Invalid_argument if the source or destination range is out of bounds. *)
val blit : 'a array -> int -> 'a array -> int -> int -> unit

(** Converts array [a] into a list preserving element order.
    @param a Source array.
    @return List of elements in [a]. *)
val to_list : 'a array -> 'a list

(** Allocates a fresh array containing the elements of list [l] in order.
    @param l Source list.
    @return Fresh array of elements from [l]. *)
val of_list : 'a list -> 'a array

(** Applies [f] sequentially to [a.(0), ..., a.(length a - 1)].
    @param f Side-effecting element callback.
    @param a Source array. *)
val iter : ('a -> unit) -> 'a array -> unit

(** Applies [f i a.(i)] sequentially for [i = 0 .. length a - 1].
    @param f Indexed side-effecting callback.
    @param a Source array. *)
val iteri : (int -> 'a -> unit) -> 'a array -> unit

(** Builds a fresh array [b] with [b.(i) = f a.(i)] evaluated left-to-right.
    @param f Element mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
val map : ('a -> 'b) -> 'a array -> 'b array

(** Replaces each element [a.(i)] in place with [f a.(i)] left-to-right (OCaml 5.1+).
    @param f In-place element endomorphism.
    @param a Target array. *)
val map_inplace : ('a -> 'a) -> 'a array -> unit

(** Builds a fresh array [b] with [b.(i) = f i a.(i)] evaluated left-to-right.
    @param f Indexed mapping function.
    @param a Source array.
    @return Mapped fresh array. *)
val mapi : (int -> 'a -> 'b) -> 'a array -> 'b array

(** Replaces each element [a.(i)] in place with [f i a.(i)] left-to-right (OCaml 5.1+).
    @param f Indexed in-place element endomorphism.
    @param a Target array. *)
val mapi_inplace : (int -> 'a -> 'a) -> 'a array -> unit

(** Computes [f (... (f (f init a.(0)) a.(1)) ...) a.(n - 1)].
    @param f Left-associative accumulator step.
    @param init Initial accumulator value.
    @param a Source array.
    @return Final accumulator value. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a array -> 'acc

(** Combines [fold_left] and [map] in a single left-to-right pass.
    @param f Step function returning updated accumulator and mapped element.
    @param init Initial accumulator value.
    @param a Source array.
    @return Pair [(final_acc, mapped_array)]. *)
val fold_left_map : ('acc -> 'a -> 'acc * 'b) -> 'acc -> 'a array -> 'acc * 'b array

(** Computes [f a.(0) (f a.(1) (... (f a.(n - 1) init) ...))].
    @param f Right-associative accumulator step.
    @param a Source array.
    @param init Initial accumulator value.
    @return Final accumulator value. *)
val fold_right : ('a -> 'acc -> 'acc) -> 'a array -> 'acc -> 'acc

(** Applies [f a.(i) b.(i)] sequentially across two equal-length arrays.
    @param f Binary side-effecting callback.
    @param a First array.
    @param b Second array.
    @raise Invalid_argument if [length a <> length b]. *)
val iter2 : ('a -> 'b -> unit) -> 'a array -> 'b array -> unit

(** Builds a fresh array [c] with [c.(i) = f a.(i) b.(i)] across two equal-length arrays.
    @param f Binary mapping function.
    @param a First array.
    @param b Second array.
    @return Mapped fresh array.
    @raise Invalid_argument if [length a <> length b]. *)
val map2 : ('a -> 'b -> 'c) -> 'a array -> 'b array -> 'c array

(** Checks whether all elements of [a] satisfy predicate [p] (short-circuiting).
    @param p Element predicate.
    @param a Source array.
    @return [true] iff [p x] holds for every element [x] in [a]. *)
val for_all : ('a -> bool) -> 'a array -> bool

(** Checks whether at least one element of [a] satisfies predicate [p] (short-circuiting).
    @param p Element predicate.
    @param a Source array.
    @return [true] iff [p x] holds for some element [x] in [a]. *)
val exists : ('a -> bool) -> 'a array -> bool

(** Checks whether [p a.(i) b.(i)] holds for all indices [i].
    @param p Binary element predicate.
    @param a First array.
    @param b Second array.
    @return [true] iff [p] holds at every index.
    @raise Invalid_argument if [length a <> length b]. *)
val for_all2 : ('a -> 'b -> bool) -> 'a array -> 'b array -> bool

(** Checks whether [p a.(i) b.(i)] holds for at least one index [i].
    @param p Binary element predicate.
    @param a First array.
    @param b Second array.
    @return [true] iff [p] holds at some index.
    @raise Invalid_argument if [length a <> length b]. *)
val exists2 : ('a -> 'b -> bool) -> 'a array -> 'b array -> bool

(** Tests whether [x] is structurally equal ([=]) to some element of [a].
    @param x Needle value.
    @param a Haystack array.
    @return [true] if found. *)
val mem : 'a -> 'a array -> bool

(** Tests whether [x] is physically equal ([==]) to some element of [a].
    @param x Needle value.
    @param a Haystack array.
    @return [true] if found. *)
val memq : 'a -> 'a array -> bool

(** Returns the first element of [a] satisfying [p], or [None].
    @param p Element predicate.
    @param a Source array.
    @return [Some x] for the first matching element, or [None]. *)
val find_opt : ('a -> bool) -> 'a array -> 'a option

(** Returns the first zero-based index [i] where [p a.(i)] holds, or [None] (OCaml 5.1+).
    @param p Element predicate.
    @param a Source array.
    @return [Some i] or [None]. *)
val find_index : ('a -> bool) -> 'a array -> int option

(** Applies [f] left-to-right and returns the first [Some y] result, or [None].
    @param f Partial mapping function.
    @param a Source array.
    @return First [Some y] or [None]. *)
val find_map : ('a -> 'b option) -> 'a array -> 'b option

(** Applies [f i a.(i)] left-to-right and returns the first [Some y] result (OCaml 5.1+).
    @param f Indexed partial mapping function.
    @param a Source array.
    @return First [Some y] or [None]. *)
val find_mapi : (int -> 'a -> 'b option) -> 'a array -> 'b option

(** Unzips an array of pairs into a pair of arrays of matching length.
    @param a Array of pairs.
    @return Pair of projected arrays. *)
val split : ('a * 'b) array -> 'a array * 'b array

(** Zips two equal-length arrays into a fresh array of pairs.
    @param a First array.
    @param b Second array.
    @return Array of pairs.
    @raise Invalid_argument if [length a <> length b]. *)
val combine : 'a array -> 'b array -> ('a * 'b) array

(** Permutes [a] in place using the Fisher-Yates shuffle driven by [rand] (OCaml 5.2+).
    For each [k = length a downto 2], calls [rand k] expecting an integer in [0 .. k - 1].
    @param rand Uniform index generator returning [0 .. bound - 1] for [bound >= 2].
    @param a Target array mutated in place.
    @raise Invalid_argument if [rand bound] returns an out-of-range index. *)
val shuffle : rand:(int -> int) -> 'a array -> unit

(** Sorts [a] in place in increasing order according to [cmp] using guaranteed
    [O(n log n)] worst-case constant-space heap sort.
    @param cmp Total-order comparator returning negative, zero, or positive [int].
    @param a Target array mutated in place. *)
val sort : ('a -> 'a -> int) -> 'a array -> unit

(** Sorts [a] in place in increasing order according to [cmp] while preserving
    the relative order of equal elements via [O(n log n)] merge sort.
    @param cmp Total-order comparator.
    @param a Target array mutated in place. *)
val stable_sort : ('a -> 'a -> int) -> 'a array -> unit

(** Sorts [a] in place in increasing order according to [cmp] using a fast
    hybrid insertion + merge sort.
    @param cmp Total-order comparator.
    @param a Target array mutated in place. *)
val fast_sort : ('a -> 'a -> int) -> 'a array -> unit

(** Returns a lazy sequence reading live elements of [a] from index [0] upward.
    @param a Source array.
    @return Lazy sequence over [a]. *)
val to_seq : 'a array -> unit -> unit -> 'a option

(** Returns a lazy sequence of [(index, element)] pairs over [a].
    @param a Source array.
    @return Indexed lazy sequence over [a]. *)
val to_seqi : 'a array -> unit -> unit -> (int * 'a) option

(** Materializes lazy sequence [s] into a fresh array.
    @param s Source sequence.
    @return Fresh array of consumed elements. *)
val of_seq : (unit -> unit -> 'a option) -> 'a array

(** Unchecked element read at [i]; dispatches on [Double_array_tag = 254].
    @param a Source array.
    @param i In-bounds index.
    @return Element at [i]. *)
val unsafe_get : 'a array -> int -> 'a

(** Unchecked element write at [i]; dispatches on [Double_array_tag = 254].
    @param a Target array.
    @param i In-bounds index.
    @param v Replacement value. *)
val unsafe_set : 'a array -> int -> 'a -> unit

(** Monomorphic unboxed [floatarray] operations ([Double_array_tag = 254]). *)
module rec Floatarray : sig
  (** Alias for flat unboxed [floatarray]. *)
  type t = floatarray

  (** Allocates an uninitialized/zeroed flat [floatarray] of length [n].
      @param n Desired length (>= 0).
      @return Fresh [floatarray].
      @raise Invalid_argument if [n < 0]. *)
  val create : int -> floatarray

  (** Returns the number of floats in [a].
      @param a Flat float array.
      @return Element count. *)
  val length : floatarray -> int

  (** Bounds-checked read of unboxed float at index [i].
      @param a Flat float array.
      @param i Zero-based index.
      @return Float at [i].
      @raise Invalid_argument if [i < 0 || i >= length a]. *)
  val get : floatarray -> int -> float

  (** Bounds-checked write of unboxed float [v] at index [i].
      @param a Flat float array.
      @param i Zero-based index.
      @param v Float value to store.
      @raise Invalid_argument if [i < 0 || i >= length a]. *)
  val set : floatarray -> int -> float -> unit

  (** Unchecked read of unboxed float at index [i].
      @param a Flat float array.
      @param i In-bounds index.
      @return Float at [i]. *)
  val unsafe_get : floatarray -> int -> float

  (** Unchecked write of unboxed float [v] at index [i].
      @param a Flat float array.
      @param i In-bounds index.
      @param v Float value to store. *)
  val unsafe_set : floatarray -> int -> float -> unit
end
