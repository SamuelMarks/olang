(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [List] — stack-safe tail-recursive singly
    linked list operations, [fold_left_map], [concat_map], [filter_map], and stable merge [sort]. *)

(** Covariant immutable singly linked list type alias. *)
type +'a t = 'a list

(** [length xs] returns the number of elements in [xs] in `O(n)` time and `O(1)` stack space. *)
val length : 'a list -> int

(** [compare_lengths l1 l2] compares `length l1` with `length l2` without traversing past the shorter list. *)
val compare_lengths : 'a list -> 'b list -> int

(** [compare_length_with xs n] compares `length xs` with [n] in `O(min (length xs) n)` time. *)
val compare_length_with : 'a list -> int -> int

(** [is_empty xs] returns [true] iff `xs = []`. *)
val is_empty : 'a list -> bool

(** [cons x xs] prepends [x] to [xs] (`x :: xs`). *)
val cons : 'a -> 'a list -> 'a list

(** [hd xs] returns the first element of [xs], raising [Failure "hd"] on `[]`. *)
val hd : 'a list -> 'a

(** [tl xs] returns the tail of [xs], raising [Failure "tl"] on `[]`. *)
val tl : 'a list -> 'a list

(** [nth xs n] returns the [n]-th element (`0`-indexed), raising [Failure "nth"] if too short or [Invalid_argument "List.nth"] if `n < 0`. *)
val nth : 'a list -> int -> 'a

(** [nth_opt xs n] returns `Some x` for the [n]-th element or `None` if too short, raising [Invalid_argument "List.nth"] if `n < 0`. *)
val nth_opt : 'a list -> int -> 'a option

(** [rev xs] reverses [xs] tail-recursively. *)
val rev : 'a list -> 'a list

(** [init len f] builds `[f 0; f 1; ...; f (len - 1)]` left-to-right tail-recursively, raising [Invalid_argument] if `len < 0`. *)
val init : int -> (int -> 'a) -> 'a list

(** [append xs ys] concatenates [xs] and [ys] tail-recursively. *)
val append : 'a list -> 'a list -> 'a list

(** [rev_append xs ys] computes `append (rev xs) ys` in `O(length xs)` time and `O(1)` stack space. *)
val rev_append : 'a list -> 'a list -> 'a list

(** [concat xss] flattens a list of lists tail-recursively. *)
val concat : 'a list list -> 'a list

(** Synonym for {!concat}. *)
val flatten : 'a list list -> 'a list

(** [equal eq l1 l2] returns [true] iff [l1] and [l2] have equal lengths and pairwise satisfy [eq]. *)
val equal : ('a -> 'a -> bool) -> 'a list -> 'a list -> bool

(** [compare cmp l1 l2] compares [l1] and [l2] lexicographically under [cmp]. *)
val compare : ('a -> 'a -> int) -> 'a list -> 'a list -> int

(** [iter f xs] applies [f] left-to-right to each element of [xs]. *)
val iter : ('a -> unit) -> 'a list -> unit

(** [iteri f xs] applies `f i x` left-to-right to each indexed element of [xs]. *)
val iteri : (int -> 'a -> unit) -> 'a list -> unit

(** [map f xs] maps [f] left-to-right across [xs] tail-recursively. *)
val map : ('a -> 'b) -> 'a list -> 'b list

(** [mapi f xs] maps `f i x` left-to-right across [xs] tail-recursively. *)
val mapi : (int -> 'a -> 'b) -> 'a list -> 'b list

(** [rev_map f xs] computes `rev (map f xs)` left-to-right in a single pass. *)
val rev_map : ('a -> 'b) -> 'a list -> 'b list

(** [fold_left f init xs] folds [f] left-to-right tail-recursively. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a list -> 'acc

(** [fold_right f xs init] folds [f] right-to-left in stack-safe space even on arbitrarily long lists. *)
val fold_right : ('a -> 'acc -> 'acc) -> 'a list -> 'acc -> 'acc

(** [fold_left_map f init xs] threads accumulator [init] left-to-right while mapping elements tail-recursively. *)
val fold_left_map : ('acc -> 'a -> 'acc * 'b) -> 'acc -> 'a list -> 'acc * 'b list

(** [iter2 f l1 l2] applies `f x y` pairwise, raising [Invalid_argument "List.iter2"] on unequal lengths. *)
val iter2 : ('a -> 'b -> unit) -> 'a list -> 'b list -> unit

(** [map2 f l1 l2] maps `f x y` pairwise tail-recursively, raising [Invalid_argument "List.map2"] on unequal lengths. *)
val map2 : ('a -> 'b -> 'c) -> 'a list -> 'b list -> 'c list

(** [rev_map2 f l1 l2] computes `rev (map2 f l1 l2)` in a single pass. *)
val rev_map2 : ('a -> 'b -> 'c) -> 'a list -> 'b list -> 'c list

(** [fold_left2 f init l1 l2] folds pairwise left-to-right, raising [Invalid_argument] on unequal lengths. *)
val fold_left2 : ('acc -> 'a -> 'b -> 'acc) -> 'acc -> 'a list -> 'b list -> 'acc

(** [fold_right2 f l1 l2 init] folds pairwise right-to-left stack-safely, raising [Invalid_argument] on unequal lengths. *)
val fold_right2 : ('a -> 'b -> 'acc -> 'acc) -> 'a list -> 'b list -> 'acc -> 'acc

(** [for_all p xs] returns [true] iff [p] holds for every element of [xs]. *)
val for_all : ('a -> bool) -> 'a list -> bool

(** [exists p xs] returns [true] iff [p] holds for at least one element of [xs]. *)
val exists : ('a -> bool) -> 'a list -> bool

(** [for_all2 p l1 l2] tests [p] pairwise, raising [Invalid_argument] on unequal lengths. *)
val for_all2 : ('a -> 'b -> bool) -> 'a list -> 'b list -> bool

(** [exists2 p l1 l2] tests [p] pairwise, raising [Invalid_argument] on unequal lengths. *)
val exists2 : ('a -> 'b -> bool) -> 'a list -> 'b list -> bool

(** [mem x xs] tests structural membership (`=`). *)
val mem : 'a -> 'a list -> bool

(** [memq x xs] tests physical membership (`==`). *)
val memq : 'a -> 'a list -> bool

(** [find p xs] returns the first element satisfying [p], raising [Not_found] if none exists. *)
val find : ('a -> bool) -> 'a list -> 'a

(** [find_opt p xs] returns `Some x` for the first element satisfying [p], or `None`. *)
val find_opt : ('a -> bool) -> 'a list -> 'a option

(** [find_index p xs] returns `Some i` for the index of the first element satisfying [p], or `None`. *)
val find_index : ('a -> bool) -> 'a list -> int option

(** [find_map f xs] returns the first `Some y` yielded by `f x`, or `None`. *)
val find_map : ('a -> 'b option) -> 'a list -> 'b option

(** [find_mapi f xs] returns the first `Some y` yielded by `f i x`, or `None`. *)
val find_mapi : (int -> 'a -> 'b option) -> 'a list -> 'b option

(** [filter p xs] retains elements satisfying [p] in order tail-recursively. *)
val filter : ('a -> bool) -> 'a list -> 'a list

(** Synonym for {!filter}. *)
val find_all : ('a -> bool) -> 'a list -> 'a list

(** [filteri p xs] retains elements satisfying `p i x` tail-recursively. *)
val filteri : (int -> 'a -> bool) -> 'a list -> 'a list

(** [filter_map f xs] retains unwrapped `Some y` results of `f x` tail-recursively. *)
val filter_map : ('a -> 'b option) -> 'a list -> 'b list

(** [concat_map f xs] maps [f] left-to-right and concatenates all resulting sublists tail-recursively. *)
val concat_map : ('a -> 'b list) -> 'a list -> 'b list

(** [partition p xs] splits [xs] into `(satisfying, non_satisfying)` preserving order tail-recursively. *)
val partition : ('a -> bool) -> 'a list -> 'a list * 'a list

(** [partition_map f xs] splits [xs] according to `` `Left l `` vs `` `Right r `` results of [f]. *)
val partition_map :
  ('a -> [ `Left of 'b | `Right of 'c ]) -> 'a list -> 'b list * 'c list

(** Structural association-list lookup; raises [Not_found] if absent. *)
val assoc : 'a -> ('a * 'b) list -> 'b

(** Structural association-list lookup returning an option. *)
val assoc_opt : 'a -> ('a * 'b) list -> 'b option

(** Physical association-list lookup; raises [Not_found] if absent. *)
val assq : 'a -> ('a * 'b) list -> 'b

(** Physical association-list lookup returning an option. *)
val assq_opt : 'a -> ('a * 'b) list -> 'b option

(** Structural key membership in an association list. *)
val mem_assoc : 'a -> ('a * 'b) list -> bool

(** Physical key membership in an association list. *)
val mem_assq : 'a -> ('a * 'b) list -> bool

(** Removes the first structural match of key [k] from an association list tail-recursively. *)
val remove_assoc : 'a -> ('a * 'b) list -> ('a * 'b) list

(** Removes the first physical match of key [k] from an association list tail-recursively. *)
val remove_assq : 'a -> ('a * 'b) list -> ('a * 'b) list

(** Unzips a list of pairs into a pair of lists tail-recursively. *)
val split : ('a * 'b) list -> 'a list * 'b list

(** Zips two equal-length lists into a list of pairs tail-recursively, raising [Invalid_argument] on length mismatch. *)
val combine : 'a list -> 'b list -> ('a * 'b) list

(** [take n xs] returns at most the first `max 0 n` elements of [xs] (OCaml 5.3+). *)
val take : int -> 'a list -> 'a list

(** [drop n xs] drops up to `max 0 n` leading elements from [xs] (OCaml 5.3+). *)
val drop : int -> 'a list -> 'a list

(** [take_while p xs] returns the longest prefix of [xs] satisfying [p] (OCaml 5.3+). *)
val take_while : ('a -> bool) -> 'a list -> 'a list

(** [drop_while p xs] drops the longest prefix of [xs] satisfying [p] (OCaml 5.3+). *)
val drop_while : ('a -> bool) -> 'a list -> 'a list

(** [merge cmp l1 l2] merges two sorted lists stably in `O(|l1| + |l2|)` time and `O(1)` stack space. *)
val merge : ('a -> 'a -> int) -> 'a list -> 'a list -> 'a list

(** [sort cmp xs] stably sorts [xs] in `O(n log n)` time and `O(log n)` stack space via balanced merge sort. *)
val sort : ('a -> 'a -> int) -> 'a list -> 'a list

(** [stable_sort cmp xs] stably sorts [xs] in `O(n log n)` time. *)
val stable_sort : ('a -> 'a -> int) -> 'a list -> 'a list

(** [fast_sort cmp xs] stably sorts [xs] in `O(n log n)` time. *)
val fast_sort : ('a -> 'a -> int) -> 'a list -> 'a list

(** [sort_uniq cmp xs] sorts [xs] and eliminates duplicate elements (`cmp x y = 0`). *)
val sort_uniq : ('a -> 'a -> int) -> 'a list -> 'a list

(** [to_seq xs] lazily traverses [xs] from head to tail. *)
val to_seq : 'a list -> 'a Stdlib.Seq_base.t

(** [of_seq seq] eagerly evaluates [seq] into a list preserving order tail-recursively. *)
val of_seq : 'a Stdlib.Seq_base.t -> 'a list
