(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Condition] — inter-domain condition
    variables paired with [Mutex.t] for blocking wait/notify coordination. *)

(** Abstract handle to an OS condition variable. *)
type t

(** [create ()] allocates a fresh condition variable with an empty wait queue.
    @return Newly initialized [Condition.t]. *)
val create : unit -> t

(** [wait c m] atomically unlocks held mutex [m], suspends the caller on condition [c] while
    participating in STW GC barriers, and re-locks [m] before returning.
    @param c Condition variable to wait upon.
    @param m Held mutex associated with the predicate guarded by [c]. *)
val wait : t -> Mutex.t -> unit

(** [signal c] wakes at least one waiter blocked on condition variable [c], if any exists.
    @param c Condition variable to signal. *)
val signal : t -> unit

(** [broadcast c] wakes all waiters currently blocked on condition variable [c].
    @param c Condition variable to broadcast. *)
val broadcast : t -> unit
