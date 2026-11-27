(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Mutex] — non-recursive error-checking
    mutual-exclusion locks safe across multicore domains and fibers. *)

(** Abstract handle to an OS-backed error-checking mutual-exclusion lock. *)
type t = [ `Mutex_handle of nativeint ]

(** [create ()] allocates a new unlocked mutex.
    @return Freshly initialized unlocked [Mutex.t]. *)
val create : unit -> t

(** [lock m] acquires mutex [m], suspending the calling domain cleanly across STW GC barriers
    if [m] is currently held by another execution context.
    @param m Mutex to lock.
    @raise Sys_error if [m] is already locked by the calling context. *)
val lock : t -> unit

(** [try_lock m] attempts to acquire [m] without blocking.
    @param m Mutex to probe.
    @return [true] if [m] was unlocked and is now acquired, or [false] if already held. *)
val try_lock : t -> bool

(** [unlock m] releases ownership of mutex [m].
    @param m Held mutex to release.
    @raise Sys_error if [m] is not currently locked by the caller. *)
val unlock : t -> unit

(** [protect m f] locks [m], evaluates [f ()], and guarantees [unlock m] on normal return or
    uncaught exception.
    @param m Mutex guarding the critical section.
    @param f Critical-section thunk executed while [m] is held.
    @return Result of [f ()]. *)
val protect : t -> (unit -> 'a) -> 'a
