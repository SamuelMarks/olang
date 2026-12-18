(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Either] — symmetric two-branch sum type
    and bifunctorial combinators. *)

(** Symmetric covariant disjoint union of ['a] and ['b]. *)
type ('a, 'b) t =
  | Left of 'a (** Left injection carrying a value of type ['a]. *)
  | Right of 'b (** Right injection carrying a value of type ['b]. *)

(** Constructs a [Left] injection. *)
val left : 'a -> ('a, 'b) t

(** Constructs a [Right] injection. *)
val right : 'b -> ('a, 'b) t

(** Returns [true] on [Left _] and [false] on [Right _]. *)
val is_left : ('a, 'b) t -> bool

(** Returns [true] on [Right _] and [false] on [Left _]. *)
val is_right : ('a, 'b) t -> bool

(** Projects [Left v] to [Some v] and [Right _] to [None]. *)
val find_left : ('a, 'b) t -> 'a option

(** Projects [Right v] to [Some v] and [Left _] to [None]. *)
val find_right : ('a, 'b) t -> 'b option

(** Maps [f] over the [Left] branch. *)
val map_left : ('a -> 'c) -> ('a, 'b) t -> ('c, 'b) t

(** Maps [f] over the [Right] branch. *)
val map_right : ('b -> 'c) -> ('a, 'b) t -> ('a, 'c) t

(** Maps [~left] and [~right] simultaneously across both branches. *)
val map :
  left:('a -> 'c) ->
  right:('b -> 'd) ->
  ('a, 'b) t ->
  ('c, 'd) t

(** Eliminates either branch via [left] or [right] into ['c]. *)
val fold : left:('a -> 'c) -> right:('b -> 'c) -> ('a, 'b) t -> 'c

(** Side-effecting elimination via [left] or [right] over both branches. *)
val iter : left:('a -> unit) -> right:('b -> unit) -> ('a, 'b) t -> unit

(** Tests predicates [~left] or [~right] on the active branch. *)
val for_all : left:('a -> bool) -> right:('b -> bool) -> ('a, 'b) t -> bool

(** Lifts branch equality predicates [left] and [right] to {!t}. *)
val equal :
  left:('a -> 'a -> bool) ->
  right:('b -> 'b -> bool) ->
  ('a, 'b) t ->
  ('a, 'b) t ->
  bool

(** Lifts branch comparators [left] and [right] to {!t} with [Left _ < Right _]. *)
val compare :
  left:('a -> 'a -> int) ->
  right:('b -> 'b -> int) ->
  ('a, 'b) t ->
  ('a, 'b) t ->
  int
