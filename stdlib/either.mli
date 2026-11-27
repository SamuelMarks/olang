(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Either] — symmetric two-branch sum type
    and bifunctorial combinators. *)

(** Symmetric covariant disjoint union of ['a] and ['b]. *)
type (+'a, +'b) t = [ `Left of 'a | `Right of 'b ]

(** Constructs a left injection. *)
val left : 'a -> [ `Left of 'a | `Right of 'b ]

(** Constructs a right injection. *)
val right : 'b -> [ `Left of 'a | `Right of 'b ]

(** Returns [true] on `` `Left _ `` and [false] on `` `Right _ ``. *)
val is_left : [ `Left of 'a | `Right of 'b ] -> bool

(** Returns [true] on `` `Right _ `` and [false] on `` `Left _ ``. *)
val is_right : [ `Left of 'a | `Right of 'b ] -> bool

(** Projects `` `Left v `` to `Some v` and `` `Right _ `` to `None`. *)
val find_left : [ `Left of 'a | `Right of 'b ] -> 'a option

(** Projects `` `Right v `` to `Some v` and `` `Left _ `` to `None`. *)
val find_right : [ `Left of 'a | `Right of 'b ] -> 'b option

(** Maps [f] over the left branch. *)
val map_left : ('a -> 'c) -> [ `Left of 'a | `Right of 'b ] -> [ `Left of 'c | `Right of 'b ]

(** Maps [f] over the right branch. *)
val map_right : ('b -> 'c) -> [ `Left of 'a | `Right of 'b ] -> [ `Left of 'a | `Right of 'c ]

(** Maps [~left] and [~right] simultaneously across both branches. *)
val map :
  left:('a -> 'c) ->
  right:('b -> 'd) ->
  [ `Left of 'a | `Right of 'b ] ->
  [ `Left of 'c | `Right of 'd ]

(** Eliminates either branch into ['c]. *)
val fold : left:('a -> 'c) -> right:('b -> 'c) -> [ `Left of 'a | `Right of 'b ] -> 'c

(** Side-effecting elimination over both branches. *)
val iter : left:('a -> unit) -> right:('b -> unit) -> [ `Left of 'a | `Right of 'b ] -> unit

(** Tests predicates [~left] or [~right] on the active branch. *)
val for_all : left:('a -> bool) -> right:('b -> bool) -> [ `Left of 'a | `Right of 'b ] -> bool

(** Lifts branch equality predicates to {!t}. *)
val equal :
  left:('a -> 'a -> bool) ->
  right:('b -> 'b -> bool) ->
  [ `Left of 'a | `Right of 'b ] ->
  [ `Left of 'a | `Right of 'b ] ->
  bool

(** Lifts branch comparators to {!t} with `` `Left _ < `Right _ ``. *)
val compare :
  left:('a -> 'a -> int) ->
  right:('b -> 'b -> int) ->
  [ `Left of 'a | `Right of 'b ] ->
  [ `Left of 'a | `Right of 'b ] ->
  int
