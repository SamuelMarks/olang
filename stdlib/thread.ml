(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Thread] — domain-multiplexed system
    threads sharing the calling domain's runtime lock, `2 MiB` minor nursery, and {!Domain.DLS}
    state (`0` extra minor arenas), FIFO lock-handoff {!yield}, and blocking {!wait_signal}. *)

(** Opaque handle representing a domain-multiplexed system thread (`[Val_int(tid)]` runtime block). *)
type t

(** Internal exception raised by {!exit} to unwind a child systhread cleanly. *)
exception Thread_exit

(** Initializes the calling domain's systhread coordinator in [olang-rt]. *)
external raw_thread_initialize : unit -> unit = "caml_thread_initialize"

(** Spawns a new OS systhread multiplexed onto the calling domain's runtime lock and [Domain.DLS]. *)
external raw_thread_new : (unit -> unit) -> t = "caml_thread_new"

(** Returns the calling systhread's rooted {!t} descriptor from OS TLS. *)
external raw_thread_self : unit -> t = "caml_thread_self"

(** Extracts the unique integer thread ID from [th]. *)
external raw_thread_id : t -> int = "caml_thread_id"

(** Blocks until systhread [th] terminates, releasing the calling domain's runtime lock while waiting. *)
external raw_thread_join : t -> unit = "caml_thread_join"

(** Hands off the calling domain's runtime lock to any waiting runnable sibling systhread. *)
external raw_thread_yield : unit -> unit = "caml_thread_yield"

(** Ensures the main domain's systhread coordinator is initialized when [Thread] is linked. *)
let () = raw_thread_initialize ()

(** Returns the calling systhread's {!t} descriptor. *)
let self () : t = raw_thread_self ()

(** Returns the unique non-negative integer identifier of [th]. *)
let id (th : t) : int = raw_thread_id th

(** Default uncaught exception handler reporting thread ID and exception message to [stderr]. *)
let default_uncaught_exception_handler (exn_val : exn) : unit =
  let tid = id (self ()) in
  let msg = Printexc.to_string exn_val in
  Printf.eprintf "Thread %d killed on uncaught exception %s\n%!" tid msg

(** Atomic cell holding the active global uncaught exception handler. *)
let uncaught_exception_handler : (exn -> unit) Atomic.t =
  Atomic.make default_uncaught_exception_handler

(** Installs [fn] as the global uncaught exception handler for spawned threads. *)
let set_uncaught_exception_handler (fn : exn -> unit) : unit =
  Atomic.set uncaught_exception_handler fn

(** Spawns a new concurrent systhread multiplexed onto the calling domain executing [fn arg]. *)
let create (fn : 'a -> 'b) (arg : 'a) : t =
  raw_thread_new (fun () ->
      try ignore (fn arg) with
      | Thread_exit | Stdlib.Exit -> ()
      | exn_val ->
          let handler = Atomic.get uncaught_exception_handler in
          (try handler exn_val with _ -> ()))

(** Terminates the calling systhread cleanly. *)
let exit () : unit = raise Thread_exit

(** Suspends the calling systhread for [secs] fractional seconds (releasing the domain lock). *)
let delay (secs : float) : unit =
  if secs > 0.0 then Unix.sleepf secs

(** Blocks until systhread [th] finishes executing. *)
let join (th : t) : unit = raw_thread_join th

(** Hands off the domain runtime lock to other runnable systhreads on the current domain. *)
let yield () : unit = raw_thread_yield ()

(** Waits up to [timeout] seconds for [fd] to become readable. *)
let wait_timed_read (fd : Unix.file_descr) (timeout : float) : bool =
  let r, _, _ = Unix.select [ fd ] [] [] timeout in
  match r with [] -> false | _ :: _ -> true

(** Waits up to [timeout] seconds for [fd] to become writable. *)
let wait_timed_write (fd : Unix.file_descr) (timeout : float) : bool =
  let _, w, _ = Unix.select [] [ fd ] [] timeout in
  match w with [] -> false | _ :: _ -> true

(** Multiplexes descriptor readiness via {!Unix.select}. *)
let select = Unix.select

(** Awaits child process [pid] via {!Unix.waitpid}. *)
let wait_pid (pid : int) : int * Unix.process_status = Unix.waitpid [] pid

(** Updates the calling thread's signal mask via {!Unix.sigprocmask}. *)
let sigmask = Unix.sigprocmask

(** Blocks on `caml_unix_sigwait` (releasing the domain lock with zero polling) until one of [sigs] arrives. *)
let wait_signal (sigs : int list) : int = Unix.sigwait sigs
