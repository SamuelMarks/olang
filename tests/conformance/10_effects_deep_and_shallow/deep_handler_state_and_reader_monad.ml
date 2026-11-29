(** Clean-room conformance suite: `Effect.Deep.match_with` combined state and reader monads. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | Ask : int Effect.t
  | Get : int Effect.t
  | Put : int -> unit Effect.t

let run_state_reader (type ans) ~(env : int) ~(init : int) (comp : unit -> ans) : ans * int =
  let step_fn : int -> ans * int =
    Effect.Deep.match_with
      comp
      ()
      {
        retc = (fun res st -> (res, st));
        exnc = raise;
        effc =
          (fun (type b) (eff : b Effect.t) ->
            match eff with
            | Ask ->
                Some
                  (fun (k : (b, int -> ans * int) Effect.Deep.continuation) st ->
                    Effect.Deep.continue k env st)
            | Get ->
                Some
                  (fun (k : (b, int -> ans * int) Effect.Deep.continuation) st ->
                    Effect.Deep.continue k st st)
            | Put next_st ->
                Some
                  (fun (k : (b, int -> ans * int) Effect.Deep.continuation) _ ->
                    Effect.Deep.continue k () next_st)
            | _ -> None);
      }
  in
  step_fn init

let () =
  let result, final_state =
    run_state_reader ~env:10 ~init:5 (fun () ->
        let s0 = Effect.perform Get in
        let factor = Effect.perform Ask in
        Effect.perform (Put ((s0 * factor) + 3));
        let s1 = Effect.perform Get in
        Effect.perform (Put (s1 + factor));
        s1)
  in
  print_endline (Printf.sprintf "res=%d final=%d" result final_state)
