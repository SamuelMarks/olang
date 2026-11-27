(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Seq] — persistent and ephemeral delayed
    sequences, [memoize], single-shot [once] with [Forced_twice], [zip], and [interleave]. *)

(** Covariant delayed sequence represented as a replayable pull-cursor factory (`unit -> unit -> 'a option`). *)
type +'a t = unit -> unit -> 'a option

(** Evaluated one-step sequence view (`Nil` or `Cons (head, persistent_tail)`). *)
type +'a node = [ `Nil | `Cons of 'a * (unit -> unit -> 'a option) ]

(** Raised when an ephemeral {!once} sequence is traversed more than once. *)
exception Forced_twice

(** Empty sequence yielding zero elements. *)
val empty : unit -> unit -> 'a option

(** [return x] builds a singleton sequence yielding [x]. *)
val return : 'a -> unit -> unit -> 'a option

(** [cons x xs] prepends element [x] lazily in front of [xs]. *)
val cons : 'a -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [init n f] lazily yields `f 0`, `f 1`, ..., `f (n - 1)`, raising [Invalid_argument] if `n < 0`. *)
val init : int -> (int -> 'a) -> unit -> unit -> 'a option

(** [unfold step seed] lazily unfolds state [seed] until `step state` returns `None`. *)
val unfold : ('s -> ('a * 's) option) -> 's -> unit -> unit -> 'a option

(** [repeat x] yields [x] infinitely many times. *)
val repeat : 'a -> unit -> unit -> 'a option

(** [forever f] calls `f ()` lazily to produce an infinite sequence. *)
val forever : (unit -> 'a) -> unit -> unit -> 'a option

(** [cycle xs] repeats non-empty sequence [xs] endlessly (yielding {!empty} if [xs] is empty). *)
val cycle : (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [iterate f x] yields `x`, `f x`, `f (f x)`, ... infinitely. *)
val iterate : ('a -> 'a) -> 'a -> unit -> unit -> 'a option

(** [is_empty xs] forces at most the first element of [xs] and returns [true] iff none exists. *)
val is_empty : (unit -> unit -> 'a option) -> bool

(** [uncons xs] forces the first step of [xs], returning `Some (hd, tl)` or `None`. *)
val uncons : (unit -> unit -> 'a option) -> ('a * (unit -> unit -> 'a option)) option

(** [length xs] forces all elements of finite sequence [xs] and returns the element count. *)
val length : (unit -> unit -> 'a option) -> int

(** [iter f xs] applies [f] sequentially to every element of [xs]. *)
val iter : ('a -> unit) -> (unit -> unit -> 'a option) -> unit

(** [fold_left f init xs] folds [f] eagerly left-to-right across [xs]. *)
val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> (unit -> unit -> 'a option) -> 'acc

(** [iteri f xs] applies `f i x` sequentially to each indexed element of [xs]. *)
val iteri : (int -> 'a -> unit) -> (unit -> unit -> 'a option) -> unit

(** [fold_lefti f init xs] folds `f acc i x` left-to-right across [xs]. *)
val fold_lefti : ('acc -> int -> 'a -> 'acc) -> 'acc -> (unit -> unit -> 'a option) -> 'acc

(** [for_all p xs] forces elements until [p] returns [false] or [xs] ends. *)
val for_all : ('a -> bool) -> (unit -> unit -> 'a option) -> bool

(** [exists p xs] forces elements until [p] returns [true] or [xs] ends. *)
val exists : ('a -> bool) -> (unit -> unit -> 'a option) -> bool

(** [find p xs] returns `Some x` for the first element satisfying [p], or `None`. *)
val find : ('a -> bool) -> (unit -> unit -> 'a option) -> 'a option

(** [find_index p xs] returns `Some i` for the index of the first element satisfying [p], or `None`. *)
val find_index : ('a -> bool) -> (unit -> unit -> 'a option) -> int option

(** [find_map f xs] returns the first `Some y` produced by `f x`, or `None`. *)
val find_map : ('a -> 'b option) -> (unit -> unit -> 'a option) -> 'b option

(** [equal eq s1 s2] compares finite sequences element-by-element under [eq]. *)
val equal :
  ('a -> 'b -> bool) -> (unit -> unit -> 'a option) -> (unit -> unit -> 'b option) -> bool

(** [compare cmp s1 s2] compares sequences lexicographically under [cmp]. *)
val compare :
  ('a -> 'b -> int) -> (unit -> unit -> 'a option) -> (unit -> unit -> 'b option) -> int

(** [map f xs] lazily transforms each element of [xs] with [f]. *)
val map : ('a -> 'b) -> (unit -> unit -> 'a option) -> unit -> unit -> 'b option

(** [mapi f xs] lazily transforms each indexed element of [xs] with `f i x`. *)
val mapi : (int -> 'a -> 'b) -> (unit -> unit -> 'a option) -> unit -> unit -> 'b option

(** [filter p xs] lazily retains elements satisfying [p]. *)
val filter : ('a -> bool) -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [filter_map f xs] lazily maps [f] and retains `Some y` results. *)
val filter_map : ('a -> 'b option) -> (unit -> unit -> 'a option) -> unit -> unit -> 'b option

(** [scan f init xs] lazily yields running accumulator states starting with [init]. *)
val scan :
  ('acc -> 'a -> 'acc) -> 'acc -> (unit -> unit -> 'a option) -> unit -> unit -> 'acc option

(** [take n xs] lazily yields at most `max 0 n` elements from [xs], raising [Invalid_argument] if `n < 0`. *)
val take : int -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [drop n xs] lazily skips `n` leading elements from [xs], raising [Invalid_argument] if `n < 0`. *)
val drop : int -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [take_while p xs] lazily yields the longest prefix of [xs] satisfying [p]. *)
val take_while : ('a -> bool) -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [drop_while p xs] lazily skips the longest prefix of [xs] satisfying [p]. *)
val drop_while : ('a -> bool) -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [memoize xs] returns a persistent sequence that evaluates each step of [xs] at most once,
    caching yielded values (or re-raising any cached exception) across repeated traversals. *)
val memoize : (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [once xs] wraps [xs] in an ephemeral guard that raises {!Forced_twice} if traversed more than once. *)
val once : (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [append s1 s2] lazily yields all elements of [s1] followed by all elements of [s2]. *)
val append :
  (unit -> unit -> 'a option) -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [concat xss] lazily flattens a sequence of sequences. *)
val concat : (unit -> unit -> (unit -> unit -> 'a option) option) -> unit -> unit -> 'a option

(** [flat_map f xs] maps [f] lazily and concatenates each resulting inner sequence. *)
val flat_map :
  ('a -> unit -> unit -> 'b option) -> (unit -> unit -> 'a option) -> unit -> unit -> 'b option

(** Synonym for {!flat_map}. *)
val concat_map :
  ('a -> unit -> unit -> 'b option) -> (unit -> unit -> 'a option) -> unit -> unit -> 'b option

(** [zip s1 s2] lazily pairs elements of [s1] and [s2], stopping as soon as either ends. *)
val zip :
  (unit -> unit -> 'a option) -> (unit -> unit -> 'b option) -> unit -> unit -> ('a * 'b) option

(** [map2 f s1 s2] lazily applies `f x y` pairwise until either sequence ends. *)
val map2 :
  ('a -> 'b -> 'c) ->
  (unit -> unit -> 'a option) ->
  (unit -> unit -> 'b option) ->
  unit ->
  unit ->
  'c option

(** [interleave s1 s2] lazily alternates elements from [s1] and [s2], continuing with the remaining
    stream once the shorter stream finishes. *)
val interleave :
  (unit -> unit -> 'a option) -> (unit -> unit -> 'a option) -> unit -> unit -> 'a option

(** [sorted_merge cmp s1 s2] lazily merges two sorted sequences under [cmp]. *)
val sorted_merge :
  ('a -> 'a -> int) ->
  (unit -> unit -> 'a option) ->
  (unit -> unit -> 'a option) ->
  unit ->
  unit ->
  'a option

(** [ints n] lazily yields the infinite arithmetic sequence `n, n + 1, n + 2, ...`. *)
val ints : int -> unit -> unit -> int option

(** [of_dispenser disp] wraps stateful pull function [disp] into a single-shot ephemeral sequence. *)
val of_dispenser : (unit -> 'a option) -> unit -> unit -> 'a option

(** [to_dispenser xs] starts a fresh stateful pull cursor `unit -> 'a option` from [xs]. *)
val to_dispenser : (unit -> unit -> 'a option) -> unit -> 'a option
