(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Option] — monadic, functorial, and
    comparison combinators over ['a option]. *)

(** Covariant optional value type alias (`None | Some of 'a`). *)
type +'a t = 'a option

(** Empty option constant (`None`). *)
val none : 'a option

(** [some v] wraps [v] in `Some v`. *)
val some : 'a -> 'a option

(** [value o ~default] returns `v` when `o = Some v`, or [default] when `o = None`. *)
val value : 'a option -> default:'a -> 'a

(** [get o] extracts `v` from `Some v`, raising [Invalid_argument "option is None"] on `None`. *)
val get : 'a option -> 'a

(** [bind o f] applies [f] to `v` when `o = Some v`, or returns `None`. *)
val bind : 'a option -> ('a -> 'b option) -> 'b option

(** [join oo] flattens nested `Some o` to `o` and `None` to `None`. *)
val join : 'a option option -> 'a option

(** [map f o] transforms `Some v` into `Some (f v)` and preserves `None`. *)
val map : ('a -> 'b) -> 'a option -> 'b option

(** [fold ~none ~some o] returns [none] on `None` and `some v` on `Some v`. *)
val fold : none:'acc -> some:('a -> 'acc) -> 'a option -> 'acc

(** [iter f o] calls `f v` when `o = Some v` and does nothing on `None`. *)
val iter : ('a -> unit) -> 'a option -> unit

(** Returns [true] iff `o = None`. *)
val is_none : 'a option -> bool

(** Returns [true] iff `o = Some _`. *)
val is_some : 'a option -> bool

(** Lifts element equality [eq] to ['a option]. *)
val equal : ('a -> 'a -> bool) -> 'a option -> 'a option -> bool

(** Lifts element comparison [cmp] to ['a option] with `None < Some _`. *)
val compare : ('a -> 'a -> int) -> 'a option -> 'a option -> int

(** Converts `Some v` to `Ok v` and `None` to `Error none`. *)
val to_result : none:'e -> 'a option -> ('a, 'e) result

(** Converts `None` to `[]` and `Some v` to `[v]`. *)
val to_list : 'a option -> 'a list

(** Converts `None` to {!Seq.empty} and `Some v` to `Seq.return v`. *)
val to_seq : 'a option -> 'a Stdlib.Seq_base.t

(** Returns `Some v` for the head element of sequence [s], or `None` if [s] is empty. *)
val of_seq : 'a Stdlib.Seq_base.t -> 'a option

(** Monadic and applicative binding operators for ['a option] (OCaml 5.5). *)
module Syntax : sig
  (** Functorial map binding (`let+ x = o in ...`). *)
  val ( let+ ) : 'a option -> ('a -> 'b) -> 'b option

  (** Applicative product (`and+ y = o2`). *)
  val ( and+ ) : 'a option -> 'b option -> ('a * 'b) option

  (** Monadic bind (`let* x = o in ...`). *)
  val ( let* ) : 'a option -> ('a -> 'b option) -> 'b option

  (** Monadic product (`and* y = o2`). *)
  val ( and* ) : 'a option -> 'b option -> ('a * 'b) option
end
