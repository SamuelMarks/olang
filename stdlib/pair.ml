(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Pair] — OCaml 5.4 two-element tuple
    combinators, maps, folds, quantifiers, equality, and lexicographical ordering. *)

(** Covariant two-element tuple type alias (`'a * 'b`). *)
type (+'a, +'b) t = 'a * 'b

(** Constructs `(x, y)`. *)
let make (x : 'a) (y : 'b) : 'a * 'b = (x, y)

(** Projects the first component of a pair. *)
let fst ((x, _) : 'a * 'b) : 'a = x

(** Projects the second component of a pair. *)
let snd ((_, y) : 'a * 'b) : 'b = y

(** Swaps `(x, y)` into `(y, x)`. *)
let swap ((x, y) : 'a * 'b) : 'b * 'a = (y, x)

(** Maps [f] over the first component and [g] over the second component left-to-right. *)
let map (f : 'a -> 'c) (g : 'b -> 'd) ((x, y) : 'a * 'b) : 'c * 'd =
  let x' = f x in
  let y' = g y in
  (x', y')

(** Maps [f] over the first component. *)
let map_fst (f : 'a -> 'c) ((x, y) : 'a * 'b) : 'c * 'b = (f x, y)

(** Maps [g] over the second component. *)
let map_snd (g : 'b -> 'd) ((x, y) : 'a * 'b) : 'a * 'd = (x, g y)

(** Applies [f] to `x` then [g] to `y`. *)
let iter (f : 'a -> unit) (g : 'b -> unit) ((x, y) : 'a * 'b) : unit =
  f x;
  g y

(** Applies [f] to `x`. *)
let iter_fst (f : 'a -> unit) ((x, _) : 'a * 'b) : unit = f x

(** Applies [g] to `y`. *)
let iter_snd (g : 'b -> unit) ((_, y) : 'a * 'b) : unit = g y

(** Uncurries [f] across `(x, y)`. *)
let fold (f : 'a -> 'b -> 'c) ((x, y) : 'a * 'b) : 'c = f x y

(** Short-circuiting conjunction `p x && q y`. *)
let for_all (p : 'a -> bool) (q : 'b -> bool) ((x, y) : 'a * 'b) : bool = p x && q y

(** Short-circuiting disjunction `p x || q y`. *)
let exists (p : 'a -> bool) (q : 'b -> bool) ((x, y) : 'a * 'b) : bool = p x || q y

(** Component-wise equality test. *)
let equal
    (eq_a : 'a -> 'a -> bool)
    (eq_b : 'b -> 'b -> bool)
    ((x1, y1) : 'a * 'b)
    ((x2, y2) : 'a * 'b) : bool =
  eq_a x1 x2 && eq_b y1 y2

(** Lexicographical comparison. *)
let compare
    (cmp_a : 'a -> 'a -> int)
    (cmp_b : 'b -> 'b -> int)
    ((x1, y1) : 'a * 'b)
    ((x2, y2) : 'a * 'b) : int =
  let c = cmp_a x1 x2 in
  if c <> 0 then c else cmp_b y1 y2
