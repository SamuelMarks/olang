(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 bundled companion library: [Thread] — concurrent execution
    threads backed by {!Domain} and {!Unix}. *)

(** Internal thread descriptor pairing a unique monotonic integer ID with an optional joinable domain. *)
type t = {
  tid : int;
  mutable dom : unit Domain.t option;
  join_mtx : Mutex.t;
}

(** Internal exception raised by {!exit} to unwind a child thread cleanly. *)
exception Thread_exit

(** Atomic monotonic thread identifier counter (`0` is reserved for the initial main thread). *)
let next_tid : int Atomic.t = Atomic.make 1

(** Per-domain/thread DLS key storing the active {!t} handle. *)
let current_thread_key : t Domain.DLS.key =
  Domain.DLS.new_key (fun () ->
      let id_num = if Domain.is_main_domain () then 0 else Atomic.fetch_and_add next_tid 1 in
      { tid = id_num; dom = None; join_mtx = Mutex.create () })

(** Default uncaught exception handler reporting thread ID and exception message to [stderr]. *)
let default_uncaught_exception_handler (exn_val : exn) : unit =
  let cur = Domain.DLS.get current_thread_key in
  let msg = Printexc.to_string exn_val in
  Printf.eprintf "Thread %d killed on uncaught exception %s\n%!" cur.tid msg

(** Atomic cell holding the active global uncaught exception handler. *)
let uncaught_exception_handler : (exn -> unit) Atomic.t =
  Atomic.make default_uncaught_exception_handler

(** Installs [fn] as the global uncaught exception handler for spawned threads. *)
let set_uncaught_exception_handler (fn : exn -> unit) : unit =
  Atomic.set uncaught_exception_handler fn

(** Spawns a new concurrent thread executing [fn arg]. *)
let create (fn : 'a -> 'b) (arg : 'a) : t =
  let tid = Atomic.fetch_and_add next_tid 1 in
  let th = { tid; dom = None; join_mtx = Mutex.create () } in
  let d =
    Domain.spawn (fun () ->
        Domain.DLS.set current_thread_key th;
        try ignore (fn arg) with
        | Thread_exit | Stdlib.Exit -> ()
        | exn_val ->
            let handler = Atomic.get uncaught_exception_handler in
            (try handler exn_val with _ -> ()))
  in
  Mutex.protect th.join_mtx (fun () -> th.dom <- Some d);
  th

(** Returns the calling thread's {!t} descriptor. *)
let self () : t = Domain.DLS.get current_thread_key

(** Returns the unique integer identifier of [th]. *)
let id (th : t) : int = th.tid

(** Terminates the calling thread cleanly. *)
let exit () : unit = raise Thread_exit

(** Suspends the calling thread for [secs] fractional seconds. *)
let delay (secs : float) : unit =
  if secs > 0.0 then Unix.sleepf secs

(** Blocks until thread [th] finishes executing. *)
let join (th : t) : unit =
  let dom_opt = Mutex.protect th.join_mtx (fun () -> th.dom) in
  match dom_opt with
  | Some d -> Domain.join d
  | None -> ()

(** Emits a scheduler/CPU yield hint. *)
let yield () : unit = Domain.cpu_relax ()

(** Waits up to [timeout] seconds for [fd] to become readable. *)
let wait_timed_read (fd : Unix.file_descr) (timeout : float) : bool =
  let r, _, _ = Unix.select [ fd ] [] [] timeout in
  match r with
  | [] -> false
  | _ :: _ -> true

(** Waits up to [timeout] seconds for [fd] to become writable. *)
let wait_timed_write (fd : Unix.file_descr) (timeout : float) : bool =
  let _, w, _ = Unix.select [] [ fd ] [] timeout in
  match w with
  | [] -> false
  | _ :: _ -> true

(** Multiplexes descriptor readiness via {!Unix.select}. *)
let select = Unix.select

(** Awaits child process [pid] via {!Unix.waitpid}. *)
let wait_pid (pid : int) : int * Unix.process_status = Unix.waitpid [] pid

(** Updates the calling thread's signal mask via {!Unix.sigprocmask}. *)
let sigmask = Unix.sigprocmask

(** Polls/waits until one of [sigs] is pending and returns its signal number. *)
let rec wait_signal (sigs : int list) : int =
  let pending = Unix.sigpending () in
  let rec find_match = function
    | [] -> None
    | s :: rest -> if List.mem s pending then Some s else find_match rest
  in
  match find_match sigs with
  | Some s -> s
  | None ->
      Unix.sleepf 0.001;
      wait_signal sigs
