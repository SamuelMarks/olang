(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Seq] — persistent and ephemeral delayed
    sequences (`unit -> 'a node`), memoization, single-shot [once] with [Forced_twice],
    transposition, Cartesian products, and zip/unzip combinators. *)

(** Evaluated one-step sequence view (`Nil` or `Cons (head, tail)`). *)
type +'a node = 'a Stdlib.Seq_base.node =
  | Nil
  | Cons of 'a * (unit -> 'a node)

(** Covariant delayed sequence represented as a thunk returning a {!node}. *)
type +'a t = unit -> 'a node

(** Raised when an ephemeral {!once} sequence is forced more than once at any position. *)
exception Forced_twice

(** Empty sequence yielding zero elements. *)
val empty : 'a t

(** [return x] builds a singleton sequence yielding [x]. *)
val return : 'a -> 'a t

(** [singleton x] builds a singleton sequence yielding [x] (synonym for {!return}). *)
val singleton : 'a -> 'a t

(** [cons x xs] prepends element [x] lazily in front of [xs]. *)
val cons : 'a -> 'a t -> 'a t

(** [delay f] suspends construction of sequence `f ()` until the returned sequence is forced. *)
val delay : (unit -> 'a t) -> 'a t

(** [init n f] lazily yields `f 0`, `f 1`, ..., `f (n - 1)`, raising [Invalid_argument] if `n < 0`. *)
val init : int -> (int -> 'a) -> 'a t

(** [unfold step seed] lazily unfolds state [seed] until `step state` returns `None`. *)
val unfold : ('s -> ('a * 's) option) -> 's -> 'a t

(** [repeat x] yields [x] infinitely many times. *)
val repeat : 'a -> 'a t

(** [forever f] calls `f ()` lazily on each step to produce an infinite sequence. *)
val forever : (unit -> 'a) -> 'a t

(** [cycle xs] repeats non-empty sequence [xs] endlessly (yielding {!empty} if [xs] is empty). *)
val cycle : 'a t -> 'a t

(** [iterate f x] yields `x`, `f x`, `f (f x)`, ... infinitely. *)
val iterate : ('a -> 'a) -> 'a -> 'a t

(** [is_empty xs] forces the first step of [xs] and returns [true] iff it is [Nil]. *)
val is_empty : 'a t -> bool

(** [uncons xs] forces the first step of [xs], returning `Some (hd, tl)` or `None`. *)
val uncons : 'a t -> ('a * 'a t) option

(** [length xs] forces all elements of finite sequence [xs] and returns the element count. *)
val length : 'a t -> int

(** [iter f xs] applies [f] sequentially to every element of [xs]. *)
val iter : ('a -> unit) -> 'a t -> unit

(** [fold_left f init xs] folds [f] eagerly left-to-right across [xs]. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc

(** [iteri f xs] applies `f i x` sequentially to each indexed element of [xs]. *)
val iteri : (int -> 'a -> unit) -> 'a t -> unit

(** [fold_lefti f init xs] folds `f acc i x` left-to-right across [xs]. *)
val fold_lefti : ('acc -> int -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc

(** [for_all p xs] forces elements until [p] returns [false] or [xs] ends. *)
val for_all : ('a -> bool) -> 'a t -> bool

(** [exists p xs] forces elements until [p] returns [true] or [xs] ends. *)
val exists : ('a -> bool) -> 'a t -> bool

(** [find p xs] returns `Some x` for the first element satisfying [p], or `None`. *)
val find : ('a -> bool) -> 'a t -> 'a option

(** [find_index p xs] returns `Some i` for the index of the first element satisfying [p], or `None`. *)
val find_index : ('a -> bool) -> 'a t -> int option

(** [find_map f xs] returns the first `Some y` produced by `f x`, or `None`. *)
val find_map : ('a -> 'b option) -> 'a t -> 'b option

(** [find_mapi f xs] returns the first `Some y` produced by `f i x`, or `None`. *)
val find_mapi : (int -> 'a -> 'b option) -> 'a t -> 'b option

(** [iter2 f s1 s2] applies `f x y` pairwise until either sequence ends. *)
val iter2 : ('a -> 'b -> unit) -> 'a t -> 'b t -> unit

(** [fold_left2 f init s1 s2] folds `f acc x y` pairwise until either sequence ends. *)
val fold_left2 : ('acc -> 'a -> 'b -> 'acc) -> 'acc -> 'a t -> 'b t -> 'acc

(** [for_all2 p s1 s2] tests `p x y` pairwise until `false` or either sequence ends. *)
val for_all2 : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** [exists2 p s1 s2] tests `p x y` pairwise until `true` or either sequence ends. *)
val exists2 : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** [equal eq s1 s2] compares finite sequences element-by-element under [eq]. *)
val equal : ('a -> 'b -> bool) -> 'a t -> 'b t -> bool

(** [compare cmp s1 s2] compares sequences lexicographically under [cmp]. *)
val compare : ('a -> 'b -> int) -> 'a t -> 'b t -> int

(** [map f xs] lazily transforms each element of [xs] with [f]. *)
val map : ('a -> 'b) -> 'a t -> 'b t

(** [mapi f xs] lazily transforms each indexed element of [xs] with `f i x`. *)
val mapi : (int -> 'a -> 'b) -> 'a t -> 'b t

(** [filter p xs] lazily retains elements satisfying [p]. *)
val filter : ('a -> bool) -> 'a t -> 'a t

(** [filteri p xs] lazily retains indexed elements satisfying `p i x`. *)
val filteri : (int -> 'a -> bool) -> 'a t -> 'a t

(** [filter_map f xs] lazily maps [f] and retains `Some y` results. *)
val filter_map : ('a -> 'b option) -> 'a t -> 'b t

(** [scan f init xs] lazily yields running accumulator states starting with [init]. *)
val scan : ('acc -> 'a -> 'acc) -> 'acc -> 'a t -> 'acc t

(** [take n xs] lazily yields at most [n] elements from [xs], raising [Invalid_argument] if `n < 0`. *)
val take : int -> 'a t -> 'a t

(** [drop n xs] lazily skips [n] leading elements from [xs], raising [Invalid_argument] if `n < 0`. *)
val drop : int -> 'a t -> 'a t

(** [take_while p xs] lazily yields the longest prefix of [xs] satisfying [p]. *)
val take_while : ('a -> bool) -> 'a t -> 'a t

(** [drop_while p xs] lazily skips the longest prefix of [xs] satisfying [p]. *)
val drop_while : ('a -> bool) -> 'a t -> 'a t

(** [group eq xs] lazily groups consecutive elements of [xs] satisfying `eq first elem`. *)
val group : ('a -> 'a -> bool) -> 'a t -> 'a t t

(** [memoize xs] returns a persistent sequence that evaluates each node of [xs] at most once,
    caching yielded nodes (or re-raising any cached exception) across repeated traversals. *)
val memoize : 'a t -> 'a t

(** [once xs] wraps [xs] in an ephemeral guard that raises {!Forced_twice} if any node is forced twice. *)
val once : 'a t -> 'a t

(** [transpose xss] lazily transposes a 2D sequence of rows into a sequence of columns. *)
val transpose : 'a t t -> 'a t t

(** [append s1 s2] lazily yields all elements of [s1] followed by all elements of [s2]. *)
val append : 'a t -> 'a t -> 'a t

(** [concat xss] lazily flattens a sequence of sequences. *)
val concat : 'a t t -> 'a t

(** [flat_map f xs] maps [f] lazily and concatenates each resulting inner sequence. *)
val flat_map : ('a -> 'b t) -> 'a t -> 'b t

(** Synonym for {!flat_map}. *)
val concat_map : ('a -> 'b t) -> 'a t -> 'b t

(** [zip s1 s2] lazily pairs elements of [s1] and [s2], stopping as soon as either ends. *)
val zip : 'a t -> 'b t -> ('a * 'b) t

(** [map2 f s1 s2] lazily applies `f x y` pairwise until either sequence ends. *)
val map2 : ('a -> 'b -> 'c) -> 'a t -> 'b t -> 'c t

(** [interleave s1 s2] lazily alternates elements from [s1] and [s2], continuing with the remaining
    stream once the shorter stream finishes. *)
val interleave : 'a t -> 'a t -> 'a t

(** [sorted_merge cmp s1 s2] lazily merges two sorted sequences under [cmp]. *)
val sorted_merge : ('a -> 'a -> int) -> 'a t -> 'a t -> 'a t

(** [product s1 s2] lazily yields the Cartesian product `(x, y)` of [s1] and memoized [s2]. *)
val product : 'a t -> 'b t -> ('a * 'b) t

(** [map_product f s1 s2] lazily maps `f x y` over the Cartesian product of [s1] and memoized [s2]. *)
val map_product : ('a -> 'b -> 'c) -> 'a t -> 'b t -> 'c t

(** [unzip xs] lazily splits a sequence of pairs into two memoized component sequences. *)
val unzip : ('a * 'b) t -> 'a t * 'b t

(** [split xs] synonym for {!unzip}. *)
val split : ('a * 'b) t -> 'a t * 'b t

(** [partition_map f xs] splits [xs] into left and right sequences according to [Either.t] tags. *)
val partition_map : ('a -> ('b, 'c) Either.t) -> 'a t -> 'b t * 'c t

(** [partition p xs] splits [xs] into elements satisfying [p] and elements not satisfying [p]. *)
val partition : ('a -> bool) -> 'a t -> 'a t * 'a t

(** [of_dispenser disp] wraps stateful pull function [disp] into an ephemeral sequence. *)
val of_dispenser : (unit -> 'a option) -> 'a t

(** [to_dispenser xs] wraps [xs] into a stateful pull cursor `unit -> 'a option`. *)
val to_dispenser : 'a t -> unit -> 'a option

(** [ints n] lazily yields the infinite arithmetic sequence `n, n + 1, n + 2, ...`. *)
val ints : int -> int t
