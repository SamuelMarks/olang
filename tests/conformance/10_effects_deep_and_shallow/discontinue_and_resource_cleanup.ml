(** Clean-room conformance suite: `Effect.Deep.discontinue` unwinding `Fun.protect` on fiber stacks. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#one-shot-linearity-and-discontinue
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += Suspend : unit Effect.t
exception AbortFiber of string

let () =
  let log = Buffer.create 32 in
  let outcome =
    Effect.Deep.try_with
      (fun () ->
        Fun.protect
          ~finally:(fun () -> Buffer.add_string log "outer_finally;")
          (fun () ->
            try
              Fun.protect
                ~finally:(fun () -> Buffer.add_string log "inner_finally;")
                (fun () ->
                  Buffer.add_string log "before_suspend;";
                  Effect.perform Suspend;
                  Buffer.add_string log "unreachable;";
                  "normal")
            with AbortFiber msg ->
              Buffer.add_string log ("caught:" ^ msg ^ ";");
              "recovered"))
      ()
      {
        effc =
          (fun (type a) (eff : a Effect.t) ->
            match eff with
            | Suspend ->
                Some
                  (fun (k : (a, string) Effect.Deep.continuation) ->
                    Effect.Deep.discontinue k (AbortFiber "stop"))
            | _ -> None);
      }
  in
  print_endline (Printf.sprintf "outcome=%s log=%s" outcome (Buffer.contents log))
