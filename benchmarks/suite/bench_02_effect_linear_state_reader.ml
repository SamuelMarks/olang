(** Clean-room benchmark 02: OCaml 5.3 deep effect state/reader handlers and non-tail-resumptive cooperative fiber switches. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

type _ Effect.t += Ask_bias : int Effect.t
type _ Effect.t += Add_state : int -> int Effect.t
type _ Effect.t += Scale_non_tail : int -> int Effect.t
type _ Effect.t += Yield_fiber : unit Effect.t
type _ Effect.t += Fork_fiber : (unit -> unit) -> unit Effect.t

(** Executes genuine reader (`Ask_bias`), state (`Add_state`), and non-tail-resumptive (`Scale_non_tail`) effects.
    @param x current 1-based iteration input.
    @param state_cell mutable state cell read and updated by handler arms.
    @return updated masked accumulator value after resuming all three performed effects. *)
let guarded_step (x : int) (state_cell : int ref) : int =
  match
    let bias = Effect.perform Ask_bias in
    let st = Effect.perform (Add_state ((x land 31) + 1)) in
    let scaled =
      if (x land 3) = 0 then Effect.perform (Scale_non_tail ((st + bias) land 0xffff))
      else st + bias
    in
    ((x * 1103515245) + 12345 + scaled) land 0x3fffffff
  with
  | v -> v lxor (x lsr 3)
  | effect Ask_bias, k ->
    Effect.Deep.continue k ((!state_cell land 0xff) + 42)
  | effect (Add_state delta), k ->
    state_cell := (!state_cell + delta) land 0x3fffffff;
    Effect.Deep.continue k !state_cell
  | effect (Scale_non_tail seed), k ->
    let resumed = Effect.Deep.continue k ((seed * 3) + 7) in
    (resumed + (seed land 0x7ff)) land 0x3fffffff

(** Runs a round-robin cooperative fiber scheduler over `Yield_fiber` and `Fork_fiber` continuations.
    @param main_task root cooperative workload spawning worker fibers.
    @return unit once the ready queue drains completely. *)
let run_cooperative_scheduler (main_task : unit -> unit) : unit =
  let ready : (unit -> unit) Queue.t = Queue.create () in
  let rec drain_next () : unit =
    if not (Queue.is_empty ready) then
      let next_thunk = Queue.take ready in
      next_thunk ()
  and spawn_fiber (task : unit -> unit) : unit =
    match task () with
    | () -> drain_next ()
    | effect Yield_fiber, k ->
      Queue.add (fun () -> Effect.Deep.continue k ()) ready;
      drain_next ()
    | effect (Fork_fiber child), k ->
      Queue.add (fun () -> Effect.Deep.continue k ()) ready;
      spawn_fiber child
  in
  spawn_fiber main_task

(** Runs [rounds] cooperative fiber yields across 4 interleaved worker fibers updating [shared_acc].
    @param rounds number of yield steps per worker fiber.
    @param shared_acc accumulator mutated across context switches.
    @return final accumulated checksum after all fibers complete. *)
let run_fiber_yield_workload (rounds : int) (shared_acc : int ref) : int =
  let worker (worker_id : int) () : unit =
    for step = 1 to rounds do
      shared_acc := ((!shared_acc * 33) + (worker_id * 97) + step) land 0x3fffffff;
      Effect.perform Yield_fiber;
      shared_acc := (!shared_acc lxor ((step * 17) + worker_id)) land 0x3fffffff
    done
  in
  run_cooperative_scheduler (fun () ->
    for wid = 1 to 4 do
      Effect.perform (Fork_fiber (worker wid))
    done;
    worker 0 ());
  !shared_acc

let () =
  let state_cell = ref 7 in
  let acc = ref 19 in
  for i = 1 to 25_000 do
    acc := (guarded_step i state_cell lxor !acc) land 0x3fffffff
  done;
  let fiber_sum = run_fiber_yield_workload 1_500 acc in
  print_int ((fiber_sum lxor !state_cell) land 0x3fffffff);
  print_newline ()
