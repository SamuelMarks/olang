(** Clean-room conformance suite: `Effect.Shallow.fiber` stepwise handler replacement. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += Step : int -> int Effect.t

let rec drive : type a. int -> (a, int) Effect.Shallow.continuation -> a -> int =
 fun multiplier k input ->
  Effect.Shallow.continue_with
    k
    input
    {
      retc = (fun final_v -> final_v + multiplier);
      exnc = raise;
      effc =
        (fun (type b) (eff : b Effect.t) ->
          match eff with
          | Step x ->
              Some
                (fun (k_next : (b, _) Effect.Shallow.continuation) ->
                  (* Every step installs a brand-new handler with an incremented multiplier! *)
                  drive (multiplier + 1) k_next (x * multiplier))
          | _ -> None);
    }

let () =
  let fib =
    Effect.Shallow.fiber (fun () ->
        let r1 = Effect.perform (Step 3) in
        let r2 = Effect.perform (Step 4) in
        let r3 = Effect.perform (Step 5) in
        r1 + r2 + r3)
  in
  let outcome = drive 2 fib () in
  print_endline (Printf.sprintf "%d" outcome)
