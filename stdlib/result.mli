(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Result] — monadic, bifunctorial, and
    comparison combinators over [('a, 'e) result]. *)

(** Covariant success/error sum type alias (`Ok of 'a | Error of 'e`). *)
type (+'a, +'e) t = ('a, 'e) result

(** Wraps [v] in `Ok v`. *)
val ok : 'a -> ('a, 'e) result

(** Wraps [e] in `Error e`. *)
val error : 'e -> ('a, 'e) result

(** Returns `v` on `Ok v` or [default] on `Error _`. *)
val value : ('a, 'e) result -> default:'a -> 'a

(** Extracts `v` from `Ok v`, raising [Invalid_argument "result is Error _"] on `Error _`. *)
val get_ok : ('a, 'e) result -> 'a

(** Extracts `e` from `Error e`, raising [Invalid_argument "result is Ok _"] on `Ok _`. *)
val get_error : ('a, 'e) result -> 'e

(** Monadic bind over the `Ok` branch. *)
val bind : ('a, 'e) result -> ('a -> ('b, 'e) result) -> ('b, 'e) result

(** Flattens `(('a, 'e) result, 'e) result`. *)
val join : (('a, 'e) result, 'e) result -> ('a, 'e) result

(** Maps [f] over `Ok v`, preserving `Error e`. *)
val map : ('a -> 'b) -> ('a, 'e) result -> ('b, 'e) result

(** Maps [f] over `Error e`, preserving `Ok v`. *)
val map_error : ('e -> 'f) -> ('a, 'e) result -> ('a, 'f) result

(** Eliminates `('a, 'e) result` via [~ok] and [~error] branches. *)
val fold : ok:('a -> 'c) -> error:('e -> 'c) -> ('a, 'e) result -> 'c

(** Applies [f] to `v` on `Ok v`. *)
val iter : ('a -> unit) -> ('a, 'e) result -> unit

(** Applies [f] to `e` on `Error e`. *)
val iter_error : ('e -> unit) -> ('a, 'e) result -> unit

(** Returns [true] iff `r = Ok _`. *)
val is_ok : ('a, 'e) result -> bool

(** Returns [true] iff `r = Error _`. *)
val is_error : ('a, 'e) result -> bool

(** Lifts [ok] and [error] equality predicates to `('a, 'e) result`. *)
val equal :
  ok:('a -> 'a -> bool) -> error:('e -> 'e -> bool) -> ('a, 'e) result -> ('a, 'e) result -> bool

(** Lifts [ok] and [error] comparators to `('a, 'e) result` with `Ok _ < Error _`. *)
val compare :
  ok:('a -> 'a -> int) -> error:('e -> 'e -> int) -> ('a, 'e) result -> ('a, 'e) result -> int

(** Converts `Ok v` to `Some v` and `Error _` to `None`. *)
val to_option : ('a, 'e) result -> 'a option

(** Converts `Ok v` to `[v]` and `Error _` to `[]`. *)
val to_list : ('a, 'e) result -> 'a list

(** Converts `Ok v` to a singleton sequence and `Error _` to an empty sequence. *)
val to_seq : ('a, 'e) result -> 'a Stdlib.Seq_base.t

(** Monadic and applicative binding operators for [('a, 'e) result] (OCaml 5.5). *)
module Syntax : sig
  (** Functorial map binding (`let+ x = r in ...`). *)
  val ( let+ ) : ('a, 'e) result -> ('a -> 'b) -> ('b, 'e) result

  (** Applicative product (`and+ y = r2`). *)
  val ( and+ ) : ('a, 'e) result -> ('b, 'e) result -> ('a * 'b, 'e) result

  (** Monadic bind (`let* x = r in ...`). *)
  val ( let* ) : ('a, 'e) result -> ('a -> ('b, 'e) result) -> ('b, 'e) result

  (** Monadic product (`and* y = r2`). *)
  val ( and* ) : ('a, 'e) result -> ('b, 'e) result -> ('a * 'b, 'e) result
end
