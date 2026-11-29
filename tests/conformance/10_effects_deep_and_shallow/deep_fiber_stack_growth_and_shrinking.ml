(** Clean-room conformance suite: 100,000-frame deep recursion inside an effect fiber stack. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#fiber-stack-growth-and-gc-scanning
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += AtBottom : int -> int Effect.t

let rec descend (n : int) : int =
  if n = 0 then
    Effect.perform (AtBottom 42)
  else
    (* Non-tail addition forces 100,000 live activation frames on the dynamically grown fiber stack! *)
    1 + descend (n - 1)

let () =
  let total =
    Effect.Deep.try_with
      (fun () -> descend 100_000)
      ()
      {
        effc =
          (fun (type a) (eff : a Effect.t) ->
            match eff with
            | AtBottom base ->
                Some
                  (fun (k : (a, int) Effect.Deep.continuation) ->
                    Gc.minor ();
                    Effect.Deep.continue k (base * 2))
            | _ -> None);
      }
  in
  print_endline (Printf.sprintf "%d" total)
