(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Condition] — [olang-rt] OS condition-variable
    bindings releasing domain locks cleanly around blocking waits. *)

(** Abstract handle to an [olang-rt] custom-block condition variable. *)
type t

(** Allocates an initialized OS condition variable in [olang-rt].
    @param () Unit argument.
    @return Allocated [Condition.t]. *)
external create : unit -> t = "caml_ml_condition_new"

(** Atomically unlocks [m], waits on [c] outside the runtime lock, and re-acquires [m].
    @param c Condition variable.
    @param m Held [Mutex.t]. *)
external wait : t -> Mutex.t -> unit = "caml_ml_condition_wait"

(** Wakes one waiting execution context on [c], if any.
    @param c Condition variable. *)
external signal : t -> unit = "caml_ml_condition_signal"

(** Wakes all waiting execution contexts on [c].
    @param c Condition variable. *)
external broadcast : t -> unit = "caml_ml_condition_broadcast"
