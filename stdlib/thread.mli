(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Thread] — system threads,
    timed descriptor readiness waits, signal masks, and uncaught exception handlers. *)

(** Handle representing a lightweight system thread of execution. *)
type t

(** [create fn arg] spawns a new concurrent thread executing [fn arg] and returns its handle.
    Uncaught exceptions (other than {!Stdlib.Exit} / {!exit}) are forwarded to the active
    uncaught exception handler.
    @param fn Thread entry function.
    @param arg Argument passed to [fn].
    @return Newly created thread handle. *)
val create : ('a -> 'b) -> 'a -> t

(** [self ()] returns the handle of the currently executing thread. *)
val self : unit -> t

(** [id th] returns a unique non-negative integer identifier for thread [th]. *)
val id : t -> int

(** [exit ()] terminates the calling thread prematurely by raising {!Stdlib.Exit}. *)
val exit : unit -> unit

(** [delay secs] suspends the calling thread for [secs] fractional seconds. *)
val delay : float -> unit

(** [join th] blocks the calling thread until [th] has terminated. *)
val join : t -> unit

(** [yield ()] hints to the scheduler/CPU to reschedule other runnable threads. *)
val yield : unit -> unit

(** [wait_timed_read fd timeout] blocks up to [timeout] seconds (`< 0.0` for unbounded)
    until [fd] becomes ready for reading.
    @return [true] if [fd] is ready, [false] if [timeout] expired. *)
val wait_timed_read : Unix.file_descr -> float -> bool

(** [wait_timed_write fd timeout] blocks up to [timeout] seconds (`< 0.0` for unbounded)
    until [fd] becomes ready for writing.
    @return [true] if [fd] is ready, [false] if [timeout] expired. *)
val wait_timed_write : Unix.file_descr -> float -> bool

(** [select rds wrs exs timeout] multiplexes descriptor readiness via {!Unix.select}. *)
val select :
  Unix.file_descr list ->
  Unix.file_descr list ->
  Unix.file_descr list ->
  float ->
  Unix.file_descr list * Unix.file_descr list * Unix.file_descr list

(** [wait_pid pid] awaits termination of child process [pid] via {!Unix.waitpid}. *)
val wait_pid : int -> int * Unix.process_status

(** [sigmask cmd sigs] updates the calling thread's blocked signal mask via {!Unix.sigprocmask}. *)
val sigmask : Unix.sigprocmask_command -> int list -> int list

(** [wait_signal sigs] blocks until one of the signals in [sigs] becomes pending and returns its number. *)
val wait_signal : int list -> int

(** Default uncaught exception handler printing Thread ID, exception, and backtrace to [stderr]. *)
val default_uncaught_exception_handler : exn -> unit

(** [set_uncaught_exception_handler fn] installs [fn] as the global handler invoked when a
    spawned thread terminates with an uncaught exception. *)
val set_uncaught_exception_handler : (exn -> unit) -> unit
