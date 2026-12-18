(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [ListLabels] — labeled forwarding wrappers
    around {!List}. *)

(** Covariant immutable singly linked list type alias. *)
type +'a t = 'a list

(** Returns the number of elements in [xs]. *)
let length (xs : 'a list) : int = List.length xs

(** Compares the lengths of two lists. *)
let compare_lengths (l1 : 'a list) (l2 : 'b list) : int = List.compare_lengths l1 l2

(** Compares `length xs` with [len]. *)
let compare_length_with (xs : 'a list) ~(len : int) : int = List.compare_length_with xs len

(** Returns [true] iff `xs = []`. *)
let is_empty (xs : 'a list) : bool = List.is_empty xs

(** Prepends [x] to [xs]. *)
let cons (x : 'a) (xs : 'a list) : 'a list = List.cons x xs

(** Head of [xs]. *)
let hd (xs : 'a list) : 'a = List.hd xs

(** Tail of [xs]. *)
let tl (xs : 'a list) : 'a list = List.tl xs

(** Indexed lookup (`0`-based). *)
let nth (xs : 'a list) (n : int) : 'a = List.nth xs n

(** Safe indexed lookup (`0`-based). *)
let nth_opt (xs : 'a list) (n : int) : 'a option = List.nth_opt xs n

(** Reverses [xs]. *)
let rev (xs : 'a list) : 'a list = List.rev xs

(** Builds `[f 0; ...; f (len - 1)]`. *)
let init ~(len : int) ~(f : int -> 'a) : 'a list = List.init len f

(** Concatenates two lists. *)
let append (xs : 'a list) (ys : 'a list) : 'a list = List.append xs ys

(** Computes `append (rev xs) ys`. *)
let rev_append (xs : 'a list) (ys : 'a list) : 'a list = List.rev_append xs ys

(** Flattens a list of lists. *)
let concat (xss : 'a list list) : 'a list = List.concat xss

(** Synonym for {!concat}. *)
let flatten (xss : 'a list list) : 'a list = List.flatten xss

(** Pairwise equality under [~eq]. *)
let equal ~(eq : 'a -> 'a -> bool) (l1 : 'a list) (l2 : 'a list) : bool = List.equal eq l1 l2

(** Lexicographical comparison under [~cmp]. *)
let compare ~(cmp : 'a -> 'a -> int) (l1 : 'a list) (l2 : 'a list) : int =
  List.compare cmp l1 l2

(** Sequential iteration. *)
let iter ~(f : 'a -> unit) (xs : 'a list) : unit = List.iter f xs

(** Indexed sequential iteration. *)
let iteri ~(f : int -> 'a -> unit) (xs : 'a list) : unit = List.iteri f xs

(** Tail-recursive map. *)
let map ~(f : 'a -> 'b) (xs : 'a list) : 'b list = List.map f xs

(** Tail-recursive indexed map. *)
let mapi ~(f : int -> 'a -> 'b) (xs : 'a list) : 'b list = List.mapi f xs

(** Single-pass reversed map. *)
let rev_map ~(f : 'a -> 'b) (xs : 'a list) : 'b list = List.rev_map f xs

(** Tail-recursive left fold. *)
let fold_left ~(f : 'acc -> 'a -> 'acc) ~(init : 'acc) (xs : 'a list) : 'acc =
  List.fold_left f init xs

(** Stack-safe right fold. *)
let fold_right ~(f : 'a -> 'acc -> 'acc) (xs : 'a list) ~(init : 'acc) : 'acc =
  List.fold_right f xs init

(** Tail-recursive state-threading map. *)
let fold_left_map ~(f : 'acc -> 'a -> 'acc * 'b) ~(init : 'acc) (xs : 'a list) :
    'acc * 'b list =
  List.fold_left_map f init xs

(** Pairwise iteration. *)
let iter2 ~(f : 'a -> 'b -> unit) (l1 : 'a list) (l2 : 'b list) : unit = List.iter2 f l1 l2

(** Tail-recursive pairwise map. *)
let map2 ~(f : 'a -> 'b -> 'c) (l1 : 'a list) (l2 : 'b list) : 'c list = List.map2 f l1 l2

(** Tail-recursive pairwise left fold. *)
let fold_left2 ~(f : 'acc -> 'a -> 'b -> 'acc) ~(init : 'acc) (l1 : 'a list) (l2 : 'b list) :
    'acc =
  List.fold_left2 f init l1 l2

(** Universal quantifier. *)
let for_all ~(f : 'a -> bool) (xs : 'a list) : bool = List.for_all f xs

(** Existential quantifier. *)
let exists ~(f : 'a -> bool) (xs : 'a list) : bool = List.exists f xs

(** First element matching [~f]. *)
let find ~(f : 'a -> bool) (xs : 'a list) : 'a = List.find f xs

(** First element matching [~f] as option. *)
let find_opt ~(f : 'a -> bool) (xs : 'a list) : 'a option = List.find_opt f xs

(** First `Some y` returned by [~f]. *)
let find_map ~(f : 'a -> 'b option) (xs : 'a list) : 'b option = List.find_map f xs

(** Tail-recursive filter. *)
let filter ~(f : 'a -> bool) (xs : 'a list) : 'a list = List.filter f xs

(** Tail-recursive option-filtering map. *)
let filter_map ~(f : 'a -> 'b option) (xs : 'a list) : 'b list = List.filter_map f xs

(** Tail-recursive flat-map. *)
let concat_map ~(f : 'a -> 'b list) (xs : 'a list) : 'b list = List.concat_map f xs

(** Tail-recursive boolean partition. *)
let partition ~(f : 'a -> bool) (xs : 'a list) : 'a list * 'a list = List.partition f xs

(** Tail-recursive Either-tagged partition under [~f].
    @param f Element classifier returning [Either.Left b] or [Either.Right c].
    @param xs Input list to partition.
    @return Pair [(lefts, rights)] preserving relative element order. *)
let partition_map ~(f : 'a -> ('b, 'c) Either.t) (xs : 'a list) : 'b list * 'c list =
  List.partition_map f xs

(** Stable merge of two sorted lists. *)
let merge ~(cmp : 'a -> 'a -> int) (l1 : 'a list) (l2 : 'a list) : 'a list =
  List.merge cmp l1 l2

(** Stable merge sort. *)
let sort ~(cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = List.sort cmp xs

(** Stable merge sort. *)
let stable_sort ~(cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = List.stable_sort cmp xs

(** Fast merge sort. *)
let fast_sort ~(cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = List.fast_sort cmp xs

(** Sort and deduplicate. *)
let sort_uniq ~(cmp : 'a -> 'a -> int) (xs : 'a list) : 'a list = List.sort_uniq cmp xs

(** Converts [xs] to a lazy sequence. *)
let to_seq (xs : 'a list) : 'a Stdlib.Seq_base.t = List.to_seq xs

(** Materializes [seq] into a list. *)
let of_seq (seq : 'a Stdlib.Seq_base.t) : 'a list = List.of_seq seq
