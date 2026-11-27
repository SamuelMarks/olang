(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Lazy] — deferred thunk evaluation,
    [Forward_tag] memoization, cyclic/racy forcing traps, and OCaml 5.5 [Lazy.Mutexed]. *)

(** Deferred computation handle synonymous with the built-in ['a lazy_t] type. *)
type +'a t = 'a lazy_t

(** Raised when a lazy suspension forces itself re-entrantly or races unsynchronized across domains. *)
exception Undefined

(** [force x] evaluates suspension [x] if not yet forced, caches its result (or re-raises its
    cached exception on subsequent forces), and returns the resulting value.
    @param x Lazy suspension to evaluate.
    @return Memoized value of type ['a].
    @raise Undefined if [x] is currently being forced. *)
val force : 'a t -> 'a

(** [force_val x] evaluates suspension [x] without caching uncaught exceptions (leaving [x] in
    an [Undefined] state if evaluation raises).
    @param x Lazy suspension to evaluate.
    @return Memoized value of type ['a].
    @raise Undefined if [x] is currently being forced or previously failed inside [force_val]. *)
val force_val : 'a t -> 'a

(** [from_fun f] constructs an unevaluated lazy suspension that will invoke [f ()] when forced.
    @param f Thunk producing the deferred value.
    @return Unevaluated ['a t] suspension. *)
val from_fun : (unit -> 'a) -> 'a t

(** [from_val v] constructs an already-evaluated lazy value returning [v] without thunk allocation.
    @param v Pre-computed value to wrap.
    @return Already-forced ['a t] value. *)
val from_val : 'a -> 'a t

(** [is_val x] tests whether [x] has already been forced to a value without triggering evaluation.
    @param x Lazy suspension to inspect.
    @return [true] if [x] is already evaluated, [false] if still deferred. *)
val is_val : 'a t -> bool

(** [map f x] returns a lazy suspension applying [f] when [x] is forced (evaluating eagerly if
    [x] is already a value only via [map_val]).
    @param f Mapping function applied to the forced value of [x].
    @param x Input lazy suspension.
    @return Deferred ['b t] suspension. *)
val map : ('a -> 'b) -> 'a t -> 'b t

(** [map_val f x] applies [f] immediately if [is_val x] holds, or defers [f (force x)] otherwise.
    @param f Mapping function applied to [x]'s value.
    @param x Input lazy suspension.
    @return Mapped ['b t] value or suspension. *)
val map_val : ('a -> 'b) -> 'a t -> 'b t

(** OCaml 5.5+ domain-safe mutex-synchronized lazy values safe for concurrent [force] calls. *)
module rec Mutexed : sig
  (** Concurrently forceable lazy cell synchronized by an internal mutex. *)
  type !'a t = [ `Lazy_mutexed_t of 'a option ]

  (** Raised when the domain currently forcing a [Mutexed.t] attempts to force it re-entrantly. *)
  exception Undefined

  (** [from_fun f] creates an unevaluated domain-safe lazy cell backed by thunk [f].
      @param f Thunk evaluated at most once under mutual exclusion.
      @return Unevaluated synchronized ['a t] cell. *)
  val from_fun : (unit -> 'a) -> 'a t

  (** [from_val v] creates an already-evaluated domain-safe lazy cell holding [v].
      @param v Pre-computed value.
      @return Evaluated synchronized ['a t] cell. *)
  val from_val : 'a -> 'a t

  (** [is_val x] reports whether [x] has already completed evaluation without blocking.
      @param x Synchronized lazy cell to inspect.
      @return [true] if [x] holds a computed value, [false] otherwise. *)
  val is_val : 'a t -> bool

  (** [force x] evaluates [x] at most once across domains, blocking concurrent callers until
      the forcing domain finishes and replaying the memoized value or exception.
      @param x Synchronized lazy cell to force.
      @return Memoized value of type ['a].
      @raise Undefined if forced re-entrantly by the same mutex owner. *)
  val force : 'a t -> 'a
end
