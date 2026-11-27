(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Either] — symmetric two-branch sum type
    and bifunctorial combinators. *)

(** Symmetric covariant disjoint union of ['a] and ['b]. *)
type (+'a, +'b) t = [ `Left of 'a | `Right of 'b ]

(** Constructs a left injection. *)
let left (v : 'a) : [ `Left of 'a | `Right of 'b ] = `Left v

(** Constructs a right injection. *)
let right (v : 'b) : [ `Left of 'a | `Right of 'b ] = `Right v

(** Tests whether [e] is `` `Left _ ``. *)
let is_left (e : [ `Left of 'a | `Right of 'b ]) : bool =
  match e with `Left _ -> true | `Right _ -> false

(** Tests whether [e] is `` `Right _ ``. *)
let is_right (e : [ `Left of 'a | `Right of 'b ]) : bool =
  match e with `Right _ -> true | `Left _ -> false

(** Extracts `Some v` from `` `Left v `` or `None`. *)
let find_left (e : [ `Left of 'a | `Right of 'b ]) : 'a option =
  match e with `Left v -> Some v | `Right _ -> None

(** Extracts `Some v` from `` `Right v `` or `None`. *)
let find_right (e : [ `Left of 'a | `Right of 'b ]) : 'b option =
  match e with `Right v -> Some v | `Left _ -> None

(** Maps [f] over the left branch. *)
let map_left (f : 'a -> 'c) (e : [ `Left of 'a | `Right of 'b ]) :
    [ `Left of 'c | `Right of 'b ] =
  match e with `Left v -> `Left (f v) | `Right r -> `Right r

(** Maps [f] over the right branch. *)
let map_right (f : 'b -> 'c) (e : [ `Left of 'a | `Right of 'b ]) :
    [ `Left of 'a | `Right of 'c ] =
  match e with `Left l -> `Left l | `Right v -> `Right (f v)

(** Bifunctorial map across both branches. *)
let map
    ~(left : 'a -> 'c)
    ~(right : 'b -> 'd)
    (e : [ `Left of 'a | `Right of 'b ]) : [ `Left of 'c | `Right of 'd ] =
  match e with `Left l -> `Left (left l) | `Right r -> `Right (right r)

(** Catamorphism over both branches. *)
let fold ~(left : 'a -> 'c) ~(right : 'b -> 'c) (e : [ `Left of 'a | `Right of 'b ]) : 'c =
  match e with `Left l -> left l | `Right r -> right r

(** Side-effecting dispatch over both branches. *)
let iter ~(left : 'a -> unit) ~(right : 'b -> unit) (e : [ `Left of 'a | `Right of 'b ]) : unit =
  match e with `Left l -> left l | `Right r -> right r

(** Universal quantifier over the active branch. *)
let for_all ~(left : 'a -> bool) ~(right : 'b -> bool) (e : [ `Left of 'a | `Right of 'b ]) : bool =
  match e with `Left l -> left l | `Right r -> right r

(** Lifts branch equality predicates. *)
let equal
    ~(left : 'a -> 'a -> bool)
    ~(right : 'b -> 'b -> bool)
    (e1 : [ `Left of 'a | `Right of 'b ])
    (e2 : [ `Left of 'a | `Right of 'b ]) : bool =
  match e1 with
  | `Left l1 -> ( match e2 with `Left l2 -> left l1 l2 | `Right _ -> false)
  | `Right r1 -> ( match e2 with `Right r2 -> right r1 r2 | `Left _ -> false)

(** Lifts branch comparators with `` `Left _ < `Right _ ``. *)
let compare
    ~(left : 'a -> 'a -> int)
    ~(right : 'b -> 'b -> int)
    (e1 : [ `Left of 'a | `Right of 'b ])
    (e2 : [ `Left of 'a | `Right of 'b ]) : int =
  match e1 with
  | `Left l1 -> ( match e2 with `Left l2 -> left l1 l2 | `Right _ -> -1)
  | `Right r1 -> ( match e2 with `Right r2 -> right r1 r2 | `Left _ -> 1)
