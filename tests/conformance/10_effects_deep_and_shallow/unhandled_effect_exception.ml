(** Clean-room conformance suite: catching `Effect.Unhandled` when no enclosing handler matches. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#effect-declarations-and-performing-effects
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | HandledPing : int Effect.t
  | OrphanEffect : string -> int Effect.t

let () =
  let caught_top =
    try
      ignore (Effect.perform (OrphanEffect "top"));
      false
    with Effect.Unhandled (OrphanEffect s) -> s = "top"
  in
  let caught_through_unrelated_handler =
    try
      Effect.Deep.try_with
        (fun () ->
          let p = Effect.perform HandledPing in
          p + Effect.perform (OrphanEffect "nested"))
        ()
        {
          effc =
            (fun (type a) (eff : a Effect.t) ->
              match eff with
              | HandledPing ->
                  Some (fun (k : (a, int) Effect.Deep.continuation) -> Effect.Deep.continue k 10)
              | _ -> None);
        }
      |> ignore;
      false
    with Effect.Unhandled (OrphanEffect s) -> s = "nested"
  in
  print_endline (Printf.sprintf "top=%b nested=%b" caught_top caught_through_unrelated_handler)
