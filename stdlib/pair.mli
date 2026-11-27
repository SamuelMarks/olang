(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Pair] — OCaml 5.4 two-element tuple
    constructors, projections, maps, folds, quantifiers, equality, and lexicographical ordering. *)

(** Covariant two-element tuple type alias (`'a * 'b`). *)
type (+'a, +'b) t = 'a * 'b

(** [make x y] constructs pair `(x, y)`.
    @param x first component.
    @param y second component.
    @return `(x, y)`. *)
val make : 'a -> 'b -> 'a * 'b

(** [fst (x, _)] projects the first component [x]. *)
val fst : 'a * 'b -> 'a

(** [snd (_, y)] projects the second component [y]. *)
val snd : 'a * 'b -> 'b

(** [swap (x, y)] returns `(y, x)`. *)
val swap : 'a * 'b -> 'b * 'a

(** [map f g (x, y)] evaluates `f x` then `g y` and returns `(f x, g y)`. *)
val map : ('a -> 'c) -> ('b -> 'd) -> 'a * 'b -> 'c * 'd

(** [map_fst f (x, y)] returns `(f x, y)`. *)
val map_fst : ('a -> 'c) -> 'a * 'b -> 'c * 'b

(** [map_snd g (x, y)] returns `(x, g y)`. *)
val map_snd : ('b -> 'd) -> 'a * 'b -> 'a * 'd

(** [iter f g (x, y)] evaluates `f x` followed by `g y`. *)
val iter : ('a -> unit) -> ('b -> unit) -> 'a * 'b -> unit

(** [iter_fst f (x, _)] evaluates `f x`. *)
val iter_fst : ('a -> unit) -> 'a * 'b -> unit

(** [iter_snd g (_, y)] evaluates `g y`. *)
val iter_snd : ('b -> unit) -> 'a * 'b -> unit

(** [fold f (x, y)] uncurries [f] across `(x, y)` (`f x y`). *)
val fold : ('a -> 'b -> 'c) -> 'a * 'b -> 'c

(** [for_all p q (x, y)] returns `p x && q y`. *)
val for_all : ('a -> bool) -> ('b -> bool) -> 'a * 'b -> bool

(** [exists p q (x, y)] returns `p x || q y`. *)
val exists : ('a -> bool) -> ('b -> bool) -> 'a * 'b -> bool

(** [equal eq_a eq_b (x1, y1) (x2, y2)] tests component-wise equality `eq_a x1 x2 && eq_b y1 y2`. *)
val equal : ('a -> 'a -> bool) -> ('b -> 'b -> bool) -> 'a * 'b -> 'a * 'b -> bool

(** [compare cmp_a cmp_b (x1, y1) (x2, y2)] compares first components with [cmp_a], breaking ties with [cmp_b]. *)
val compare : ('a -> 'a -> int) -> ('b -> 'b -> int) -> 'a * 'b -> 'a * 'b -> int
