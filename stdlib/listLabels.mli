(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [ListLabels] — labeled-argument interface
    to {!List}. *)

(** Covariant immutable singly linked list type alias. *)
type +'a t = 'a list

(** Returns the number of elements in [xs]. *)
val length : 'a list -> int

(** Compares the lengths of two lists without traversing past the shorter list. *)
val compare_lengths : 'a list -> 'b list -> int

(** Compares `length xs` with [len]. *)
val compare_length_with : 'a list -> len:int -> int

(** Returns [true] iff `xs = []`. *)
val is_empty : 'a list -> bool

(** Prepends [x] to [xs]. *)
val cons : 'a -> 'a list -> 'a list

(** Head of [xs], raising [Failure "hd"] on `[]`. *)
val hd : 'a list -> 'a

(** Tail of [xs], raising [Failure "tl"] on `[]`. *)
val tl : 'a list -> 'a list

(** Indexed lookup (`0`-based), raising [Failure "nth"] if too short. *)
val nth : 'a list -> int -> 'a

(** Safe indexed lookup (`0`-based). *)
val nth_opt : 'a list -> int -> 'a option

(** Reverses [xs] tail-recursively. *)
val rev : 'a list -> 'a list

(** Builds `[f 0; ...; f (len - 1)]` left-to-right tail-recursively. *)
val init : len:int -> f:(int -> 'a) -> 'a list

(** Concatenates two lists tail-recursively. *)
val append : 'a list -> 'a list -> 'a list

(** Computes `append (rev xs) ys` tail-recursively. *)
val rev_append : 'a list -> 'a list -> 'a list

(** Flattens a list of lists tail-recursively. *)
val concat : 'a list list -> 'a list

(** Synonym for {!concat}. *)
val flatten : 'a list list -> 'a list

(** Pairwise equality under [~eq]. *)
val equal : eq:('a -> 'a -> bool) -> 'a list -> 'a list -> bool

(** Lexicographical comparison under [~cmp]. *)
val compare : cmp:('a -> 'a -> int) -> 'a list -> 'a list -> int

(** Sequential iteration. *)
val iter : f:('a -> unit) -> 'a list -> unit

(** Indexed sequential iteration. *)
val iteri : f:(int -> 'a -> unit) -> 'a list -> unit

(** Tail-recursive map. *)
val map : f:('a -> 'b) -> 'a list -> 'b list

(** Tail-recursive indexed map. *)
val mapi : f:(int -> 'a -> 'b) -> 'a list -> 'b list

(** Single-pass reversed map. *)
val rev_map : f:('a -> 'b) -> 'a list -> 'b list

(** Tail-recursive left fold. *)
val fold_left : f:('acc -> 'a -> 'acc) -> init:'acc -> 'a list -> 'acc

(** Stack-safe right fold. *)
val fold_right : f:('a -> 'acc -> 'acc) -> 'a list -> init:'acc -> 'acc

(** Tail-recursive state-threading map. *)
val fold_left_map : f:('acc -> 'a -> 'acc * 'b) -> init:'acc -> 'a list -> 'acc * 'b list

(** Pairwise iteration. *)
val iter2 : f:('a -> 'b -> unit) -> 'a list -> 'b list -> unit

(** Tail-recursive pairwise map. *)
val map2 : f:('a -> 'b -> 'c) -> 'a list -> 'b list -> 'c list

(** Tail-recursive pairwise left fold. *)
val fold_left2 : f:('acc -> 'a -> 'b -> 'acc) -> init:'acc -> 'a list -> 'b list -> 'acc

(** Universal quantifier. *)
val for_all : f:('a -> bool) -> 'a list -> bool

(** Existential quantifier. *)
val exists : f:('a -> bool) -> 'a list -> bool

(** First element matching [~f], raising [Not_found] if absent. *)
val find : f:('a -> bool) -> 'a list -> 'a

(** First element matching [~f] as option. *)
val find_opt : f:('a -> bool) -> 'a list -> 'a option

(** First `Some y` returned by [~f]. *)
val find_map : f:('a -> 'b option) -> 'a list -> 'b option

(** Tail-recursive filter. *)
val filter : f:('a -> bool) -> 'a list -> 'a list

(** Tail-recursive option-filtering map. *)
val filter_map : f:('a -> 'b option) -> 'a list -> 'b list

(** Tail-recursive flat-map. *)
val concat_map : f:('a -> 'b list) -> 'a list -> 'b list

(** Tail-recursive boolean partition. *)
val partition : f:('a -> bool) -> 'a list -> 'a list * 'a list

(** Stable merge of two sorted lists. *)
val merge : cmp:('a -> 'a -> int) -> 'a list -> 'a list -> 'a list

(** Stable `O(n log n)` merge sort. *)
val sort : cmp:('a -> 'a -> int) -> 'a list -> 'a list

(** Stable `O(n log n)` merge sort. *)
val stable_sort : cmp:('a -> 'a -> int) -> 'a list -> 'a list

(** Fast `O(n log n)` merge sort. *)
val fast_sort : cmp:('a -> 'a -> int) -> 'a list -> 'a list

(** Sorts and removes duplicates (`cmp x y = 0`). *)
val sort_uniq : cmp:('a -> 'a -> int) -> 'a list -> 'a list

(** Converts [xs] to a lazy sequence. *)
val to_seq : 'a list -> 'a Stdlib.Seq_base.t

(** Materializes [seq] into a list. *)
val of_seq : 'a Stdlib.Seq_base.t -> 'a list
