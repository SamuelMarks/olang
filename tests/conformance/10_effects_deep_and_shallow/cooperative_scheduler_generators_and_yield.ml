(** Clean-room conformance suite: cooperative round-robin scheduler with `Fork` and `Yield` effects. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | Yield : unit Effect.t
  | Fork : (unit -> unit) -> unit Effect.t

let run_scheduler (main_task : unit -> unit) : unit =
  let ready : (unit -> unit) Queue.t = Queue.create () in
  let enqueue k = Queue.add (fun () -> Effect.Deep.continue k ()) ready in
  let rec spawn (task : unit -> unit) : unit =
    Effect.Deep.match_with
      task
      ()
      {
        retc =
          (fun () ->
            match Queue.take_opt ready with
            | None -> ()
            | Some next -> next ());
        exnc = raise;
        effc =
          (fun (type a) (eff : a Effect.t) ->
            match eff with
            | Yield ->
                Some
                  (fun (k : (a, unit) Effect.Deep.continuation) ->
                    enqueue k;
                    match Queue.take_opt ready with
                    | None -> ()
                    | Some next -> next ())
            | Fork child ->
                Some
                  (fun (k : (a, unit) Effect.Deep.continuation) ->
                    enqueue k;
                    spawn child)
            | _ -> None);
      }
  in
  spawn main_task

let () =
  let events : string list ref = ref [] in
  let emit s = events := s :: !events in
  run_scheduler (fun () ->
      emit "A1";
      Effect.perform
        (Fork
           (fun () ->
             emit "B1";
             Effect.perform Yield;
             emit "B2"));
      emit "A2";
      Effect.perform Yield;
      emit "A3");
  print_endline (String.concat "," (List.rev !events))
