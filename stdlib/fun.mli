(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Fun] — higher-order function combinators
    and exception-safe [protect ~finally] resource cleanup. *)

(** [id x] returns [x] unchanged.
    @param x input value.
    @return [x]. *)
val id : 'a -> 'a

(** [const c _] ignores its second argument and always returns [c].
    @param c constant result value.
    @return constant function returning [c]. *)
val const : 'a -> 'b -> 'a

(** [compose f g x] applies [g] to [x] and passes the result to [f] (`f (g x)`).
    @param f outer function.
    @param g inner function.
    @param x input argument.
    @return `f (g x)`. *)
val compose : ('b -> 'c) -> ('a -> 'b) -> 'a -> 'c

(** [flip f x y] invokes `f y x` with its first two arguments swapped.
    @param f binary function.
    @param x second argument to [f].
    @param y first argument to [f].
    @return `f y x`. *)
val flip : ('a -> 'b -> 'c) -> 'b -> 'a -> 'c

(** [negate p x] returns `not (p x)`.
    @param p predicate function.
    @param x input value.
    @return negated boolean result. *)
val negate : ('a -> bool) -> 'a -> bool

(** Raised by {!protect} when the [~finally] cleanup thunk itself raises an exception [exn]. *)
exception Finally_raised of exn

(** [protect ~finally work] evaluates `work ()` and guarantees that `finally ()` runs afterward
    whether `work ()` returns normally or raises an exception. If `finally ()` raises `exn`,
    {!Finally_raised} `exn` is raised instead.
    @param finally cleanup thunk always executed once after [work].
    @param work main computation thunk.
    @return result of `work ()` if neither thunk raises. *)
val protect : finally:(unit -> unit) -> (unit -> 'a) -> 'a
