(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalLazy] — compiler-internal
    runtime primitives for lazy thunk blocks, single-domain re-entrancy detection, and
    multicore concurrent forcing protection. *)

(** Type of deferred computations sharing the built-in covariant ['a lazy_t] representation. *)
type +'a t = 'a lazy_t

(** Raised when a lazy thunk recursively forces itself on the same domain before completion. *)
exception Undefined

(** Raised when two domains concurrently race to force the same unsynchronized lazy thunk. *)
exception RacyLazy

(** [is_val l] returns [true] if [l] has already been evaluated to a value or short-circuited
    forward block without forcing evaluation.
    @param l deferred value block to inspect.
    @return [true] iff [l] is already evaluated. *)
val is_val : 'a t -> bool

(** [force_lazy_block l] evaluates the thunk stored in [l] (assuming [l] has not yet been
    short-circuited), memoizes its result, or re-raises any captured exception on subsequent
    forces. Raises {!Undefined} on single-domain re-entry and {!RacyLazy} on concurrent domain
    races.
    @param l unforced lazy block.
    @return forced value of type ['a]. *)
val force_lazy_block : 'a t -> 'a

(** [force_val_lazy_block l] evaluates the thunk stored in [l] without memoizing exceptions: if
    the thunk raises an exception, the block transitions to the {!Undefined} state instead of
    retaining the exception closure.
    @param l unforced lazy block.
    @return forced value of type ['a]. *)
val force_val_lazy_block : 'a t -> 'a

(** [force l] returns the memoized value of [l], evaluating the underlying thunk on first access
    and caching either the resulting value or any raised exception.
    @param l deferred computation to force.
    @return evaluated result of [l]. *)
val force : 'a t -> 'a

(** [force_val l] returns the memoized value of [l], evaluating the underlying thunk on first
    access without caching raised exceptions.
    @param l deferred computation to force.
    @return evaluated result of [l]. *)
val force_val : 'a t -> 'a
