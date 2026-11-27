(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Iarray] — covariant immutable
    contiguous arrays (OCaml 5.4+) with defensive array conversion copies. *)

(** Covariant alias for the built-in immutable array type [+'a iarray]. *)
type +'a t = 'a iarray

(** Returns the number of elements in immutable array [ia].
    @param ia Source immutable array.
    @return Element count (>= 0). *)
val length : 'a iarray -> int

(** Tests whether [ia] contains zero elements.
    @param ia Source immutable array.
    @return [true] iff [length ia = 0]. *)
val is_empty : 'a iarray -> bool

(** Bounds-checked read of element [i] in [ia].
    @param ia Source immutable array.
    @param i Zero-based element index.
    @return Element at [i].
    @raise Invalid_argument if [i < 0 || i >= length ia]. *)
val get : 'a iarray -> int -> 'a

(** Allocates an immutable array of length [n] whose element [i] is [f i],
    evaluated left-to-right.
    @param n Desired length (>= 0).
    @param f Index-to-element generator.
    @return Fresh immutable array of length [n].
    @raise Invalid_argument if [n < 0]. *)
val init : int -> (int -> 'a) -> 'a iarray

(** Concatenates immutable arrays [a1] and [a2].
    @param a1 Prefix immutable array.
    @param a2 Suffix immutable array.
    @return Fresh concatenated immutable array. *)
val append : 'a iarray -> 'a iarray -> 'a iarray

(** Concatenates a list of immutable arrays [al] in order.
    @param al List of immutable arrays.
    @return Fresh concatenated immutable array. *)
val concat : 'a iarray list -> 'a iarray

(** Extracts immutable subarray [ia.(pos .. pos + len - 1)].
    @param ia Source immutable array.
    @param pos Start index (>= 0).
    @param len Subarray length (>= 0).
    @return Fresh immutable subarray.
    @raise Invalid_argument if [pos < 0 || len < 0 || pos + len > length ia]. *)
val sub : 'a iarray -> int -> int -> 'a iarray

(** Converts [ia] to a list preserving element order.
    @param ia Source immutable array.
    @return List of elements in [ia]. *)
val to_list : 'a iarray -> 'a list

(** Allocates an immutable array containing the elements of list [l].
    @param l Source list.
    @return Fresh immutable array. *)
val of_list : 'a list -> 'a iarray

(** Allocates a fresh mutable copy of [ia] so mutations never affect [ia].
    @param ia Source immutable array.
    @return Fresh mutable array copy. *)
val to_array : 'a iarray -> 'a array

(** Allocates a fresh immutable copy of mutable array [a] so subsequent
    mutations to [a] never observe through the returned [iarray].
    @param a Source mutable array.
    @return Fresh immutable array copy. *)
val of_array : 'a array -> 'a iarray

(** Applies [f] sequentially to each element of [ia].
    @param f Element callback.
    @param ia Source immutable array. *)
val iter : ('a -> unit) -> 'a iarray -> unit

(** Applies [f i (get ia i)] sequentially across [ia].
    @param f Indexed element callback.
    @param ia Source immutable array. *)
val iteri : (int -> 'a -> unit) -> 'a iarray -> unit

(** Maps [f] left-to-right over [ia] into a fresh immutable array.
    @param f Mapping function.
    @param ia Source immutable array.
    @return Mapped immutable array. *)
val map : ('a -> 'b) -> 'a iarray -> 'b iarray

(** Maps [f i (get ia i)] left-to-right over [ia] into a fresh immutable array.
    @param f Indexed mapping function.
    @param ia Source immutable array.
    @return Mapped immutable array. *)
val mapi : (int -> 'a -> 'b) -> 'a iarray -> 'b iarray

(** Left-to-right fold over [ia].
    @param f Accumulator step.
    @param init Initial accumulator.
    @param ia Source immutable array.
    @return Final accumulator. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a iarray -> 'acc

(** Combined left fold and map over [ia].
    @param f Step returning [(acc', elem')].
    @param init Initial accumulator.
    @param ia Source immutable array.
    @return Pair [(final_acc, mapped_iarray)]. *)
val fold_left_map : ('acc -> 'a -> 'acc * 'b) -> 'acc -> 'a iarray -> 'acc * 'b iarray

(** Right-to-left fold over [ia].
    @param f Accumulator step.
    @param ia Source immutable array.
    @param init Initial accumulator.
    @return Final accumulator. *)
val fold_right : ('a -> 'acc -> 'acc) -> 'a iarray -> 'acc -> 'acc

(** Simultaneous iteration over equal-length immutable arrays [a] and [b].
    @param f Binary callback.
    @param a First immutable array.
    @param b Second immutable array.
    @raise Invalid_argument if [length a <> length b]. *)
val iter2 : ('a -> 'b -> unit) -> 'a iarray -> 'b iarray -> unit

(** Simultaneous map over equal-length immutable arrays [a] and [b].
    @param f Binary mapping function.
    @param a First immutable array.
    @param b Second immutable array.
    @return Mapped immutable array.
    @raise Invalid_argument if [length a <> length b]. *)
val map2 : ('a -> 'b -> 'c) -> 'a iarray -> 'b iarray -> 'c iarray

(** Universal quantifier over [ia].
    @param p Predicate.
    @param ia Source immutable array.
    @return [true] iff [p] holds for every element. *)
val for_all : ('a -> bool) -> 'a iarray -> bool

(** Existential quantifier over [ia].
    @param p Predicate.
    @param ia Source immutable array.
    @return [true] iff [p] holds for at least one element. *)
val exists : ('a -> bool) -> 'a iarray -> bool

(** Binary universal quantifier over equal-length immutable arrays [a] and [b].
    @param p Binary predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [p] holds at every index.
    @raise Invalid_argument if [length a <> length b]. *)
val for_all2 : ('a -> 'b -> bool) -> 'a iarray -> 'b iarray -> bool

(** Binary existential quantifier over equal-length immutable arrays [a] and [b].
    @param p Binary predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [p] holds at some index.
    @raise Invalid_argument if [length a <> length b]. *)
val exists2 : ('a -> 'b -> bool) -> 'a iarray -> 'b iarray -> bool

(** Structural membership test ([=]).
    @param x Needle value.
    @param ia Haystack immutable array.
    @return [true] if found. *)
val mem : 'a -> 'a iarray -> bool

(** Physical membership test ([==]).
    @param x Needle value.
    @param ia Haystack immutable array.
    @return [true] if physically found. *)
val memq : 'a -> 'a iarray -> bool

(** Returns the first element satisfying [p], or [None].
    @param p Predicate.
    @param ia Source immutable array.
    @return Matching element option. *)
val find_opt : ('a -> bool) -> 'a iarray -> 'a option

(** Returns the first index [i] where [p (get ia i)] holds, or [None].
    @param p Predicate.
    @param ia Source immutable array.
    @return Matching index option. *)
val find_index : ('a -> bool) -> 'a iarray -> int option

(** Returns the first [Some y] produced by [f], or [None].
    @param f Partial mapper.
    @param ia Source immutable array.
    @return First [Some] result or [None]. *)
val find_map : ('a -> 'b option) -> 'a iarray -> 'b option

(** Returns the first [Some y] produced by [f i (get ia i)], or [None].
    @param f Indexed partial mapper.
    @param ia Source immutable array.
    @return First [Some] result or [None]. *)
val find_mapi : (int -> 'a -> 'b option) -> 'a iarray -> 'b option

(** Splits an immutable array of pairs into a pair of immutable arrays.
    @param ia Immutable array of pairs.
    @return Pair of projected immutable arrays. *)
val split : ('a * 'b) iarray -> 'a iarray * 'b iarray

(** Zips two equal-length immutable arrays into an immutable array of pairs.
    @param a First immutable array.
    @param b Second immutable array.
    @return Immutable array of pairs.
    @raise Invalid_argument if [length a <> length b]. *)
val combine : 'a iarray -> 'b iarray -> ('a * 'b) iarray

(** Returns a fresh immutable array containing the elements of [ia] sorted in
    increasing order according to [cmp].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Sorted immutable array. *)
val sort : ('a -> 'a -> int) -> 'a iarray -> 'a iarray

(** Returns a fresh stably sorted immutable array according to [cmp].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Stably sorted immutable array. *)
val stable_sort : ('a -> 'a -> int) -> 'a iarray -> 'a iarray

(** Returns a fresh fast-sorted immutable array according to [cmp].
    @param cmp Comparator.
    @param ia Source immutable array.
    @return Sorted immutable array. *)
val fast_sort : ('a -> 'a -> int) -> 'a iarray -> 'a iarray

(** Lexicographic equality predicate over two immutable arrays.
    @param eq Element equality predicate.
    @param a First immutable array.
    @param b Second immutable array.
    @return [true] iff [length a = length b] and [eq] holds pointwise. *)
val equal : ('a -> 'b -> bool) -> 'a iarray -> 'b iarray -> bool

(** Lexicographic total-order comparison over two immutable arrays.
    @param cmp Element comparator.
    @param a First immutable array.
    @param b Second immutable array.
    @return Negative, zero, or positive ordering result. *)
val compare : ('a -> 'b -> int) -> 'a iarray -> 'b iarray -> int

(** Returns a lazy sequence over [ia].
    @param ia Source immutable array.
    @return Lazy sequence. *)
val to_seq : 'a iarray -> unit -> unit -> 'a option

(** Returns an indexed lazy sequence over [ia].
    @param ia Source immutable array.
    @return Indexed lazy sequence. *)
val to_seqi : 'a iarray -> unit -> unit -> (int * 'a) option

(** Materializes lazy sequence [s] into a fresh immutable array.
    @param s Source sequence.
    @return Fresh immutable array. *)
val of_seq : (unit -> unit -> 'a option) -> 'a iarray

(** Unchecked element read at [i]; dispatches on [Double_array_tag = 254].
    @param ia Source immutable array.
    @param i In-bounds index.
    @return Element at [i]. *)
val unsafe_get : 'a iarray -> int -> 'a
