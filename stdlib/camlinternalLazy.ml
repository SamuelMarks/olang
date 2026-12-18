(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalLazy] — compiler-internal
    runtime implementation for [Lazy_tag] / [Forward_tag] state transitions and multicore claim
    protocol. *)

(** Type of deferred computations sharing the built-in covariant ['a lazy_t] representation. *)
type +'a t = 'a lazy_t

(** Raised when a lazy thunk recursively forces itself on the same domain before completion. *)
exception Undefined

(** Raised when two domains concurrently race to force the same unsynchronized lazy thunk. *)
exception RacyLazy = Undefined

(** Runtime C primitive inspecting whether a lazy value is already evaluated. *)
external caml_lazy_is_val : 'a t -> bool = "caml_lazy_is_val"

(** Runtime C primitive claiming, evaluating, and forwarding a lazy block with exception caching. *)
external caml_lazy_force_block : exn -> exn -> 'a t -> 'a = "caml_lazy_force_block"

(** Runtime C primitive claiming, evaluating, and forwarding a lazy block without exception caching. *)
external caml_lazy_force_val_block : exn -> exn -> 'a t -> 'a = "caml_lazy_force_val_block"

(** [is_val l] returns [true] if [l] has already been evaluated without forcing it.
    @param l deferred value block to inspect.
    @return [true] iff [l] is already evaluated. *)
let is_val (l : 'a t) : bool = caml_lazy_is_val l

(** [force_lazy_block l] claims and evaluates [l], raising {!Undefined} on same-domain cycles
    and {!RacyLazy} on unsynchronized cross-domain contention.
    @param l unforced lazy block.
    @return forced value of type ['a]. *)
let force_lazy_block (l : 'a t) : 'a = caml_lazy_force_block Undefined RacyLazy l

(** [force_val_lazy_block l] claims and evaluates [l] without caching raised exceptions, leaving
    the block in the {!Undefined} state if evaluation raises.
    @param l unforced lazy block.
    @return forced value of type ['a]. *)
let force_val_lazy_block (l : 'a t) : 'a = caml_lazy_force_val_block Undefined RacyLazy l

(** Reinterprets an already-evaluated ['a t] runtime word directly as ['a]. *)
external caml_lazy_val_identity : 'a t -> 'a = "%identity"

(** [force l] forces [l] if needed, re-raising any cached or newly raised exception.
    @param l deferred computation to force.
    @return evaluated result of [l]. *)
let force (l : 'a t) : 'a =
  if caml_lazy_is_val l then caml_lazy_val_identity l else force_lazy_block l

(** [force_val l] forces [l] if needed without exception memoization.
    @param l deferred computation to force.
    @return evaluated result of [l]. *)
let force_val (l : 'a t) : 'a =
  if caml_lazy_is_val l then caml_lazy_val_identity l else force_val_lazy_block l
