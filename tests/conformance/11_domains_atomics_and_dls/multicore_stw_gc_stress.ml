(** Clean-room conformance suite: 4-domain STW minor/major GC stress with write barriers and fibers. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#synchronization-and-stop-the-world-gc
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += Hop : int -> int Effect.t

let worker_loop (seed : int) : int =
  let history : int list array = Array.make 16 [] in
  Gc.minor ();
  for step = 1 to 120 do
    let hopped =
      Effect.Deep.try_with
        (fun () -> Effect.perform (Hop step) + seed)
        ()
        {
          effc =
            (fun (type a) (eff : a Effect.t) ->
              match eff with
              | Hop n ->
                  Some
                    (fun (k : (a, int) Effect.Deep.continuation) ->
                      Effect.Deep.continue k (n * 2))
              | _ -> None);
        }
    in
    let slot = step land 15 in
    history.(slot) <- hopped :: history.(slot);
    if step = 60 then Gc.full_major ()
  done;
  Array.fold_left (fun acc lst -> List.fold_left ( + ) acc lst) 0 history

let () =
  let domains = Array.init 4 (fun idx -> Domain.spawn (fun () -> worker_loop (idx + 1))) in
  let total = Array.fold_left (fun acc d -> acc + Domain.join d) 0 domains in
  print_endline (Printf.sprintf "%d" total)
