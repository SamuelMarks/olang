(** Clean-room conformance suite: one-shot continuation linearity (`Continuation_already_resumed`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#one-shot-linearity-and-discontinue
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += Capture : int Effect.t

let test_double_continue () : int * bool =
  let saved : (int, int) Effect.Deep.continuation option ref = ref None in
  let first =
    Effect.Deep.try_with
      (fun () -> Effect.perform Capture + 10)
      ()
      {
        effc =
          (fun (type a) (eff : a Effect.t) ->
            match eff with
            | Capture ->
                Some
                  (fun (k : (a, int) Effect.Deep.continuation) ->
                    saved := Some k;
                    Effect.Deep.continue k 32)
            | _ -> None);
      }
  in
  let trapped =
    match !saved with
    | None -> false
    | Some k -> (
        try
          ignore (Effect.Deep.continue k 99);
          false
        with Effect.Continuation_already_resumed -> true)
  in
  (first, trapped)

let test_double_discontinue () : bool =
  let saved : (int, int) Effect.Deep.continuation option ref = ref None in
  let _ =
    try
      Effect.Deep.try_with
        (fun () -> Effect.perform Capture)
        ()
        {
          effc =
            (fun (type a) (eff : a Effect.t) ->
              match eff with
              | Capture ->
                  Some
                    (fun (k : (a, int) Effect.Deep.continuation) ->
                      saved := Some k;
                      Effect.Deep.discontinue k Exit)
              | _ -> None);
        }
    with Exit -> -1
  in
  match !saved with
  | None -> false
  | Some k -> (
      try
        ignore (Effect.Deep.discontinue k Exit);
        false
      with Effect.Continuation_already_resumed -> true)

let () =
  let v, c_trap = test_double_continue () in
  let d_trap = test_double_discontinue () in
  print_endline (Printf.sprintf "first=%d cont_trap=%b disc_trap=%b" v c_trap d_trap)
