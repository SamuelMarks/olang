(** Clean-room conformance suite: GC root scanning of suspended fibers and finalization of dropped fibers. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#fiber-stack-growth-and-gc-scanning
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type box = { mutable payload : string }
type _ Effect.t += Pause : int Effect.t

let spawn_paused (finalised_count : int ref) (tag : string) : (int, string) Effect.Deep.continuation option =
  let slot : (int, string) Effect.Deep.continuation option ref = ref None in
  let _ =
    Effect.Deep.try_with
      (fun () ->
        let live_on_fiber = { payload = "fiber_" ^ tag } in
        Gc.finalise (fun _ -> incr finalised_count) live_on_fiber;
        let delta = Effect.perform Pause in
        Printf.sprintf "%s:%d" live_on_fiber.payload delta)
      ()
      {
        effc =
          (fun (type a) (eff : a Effect.t) ->
            match eff with
            | Pause ->
                Some
                  (fun (k : (a, string) Effect.Deep.continuation) ->
                    slot := Some k;
                    "suspended")
            | _ -> None);
      }
  in
  !slot

let () =
  let finalised = ref 0 in
  let kept_k = spawn_paused finalised "kept" in
  let dropped_ref = ref (spawn_paused finalised "dropped") in
  (* Drop the second continuation completely so its suspended stack frame becomes unreachable. *)
  dropped_ref := None;
  Gc.full_major ();
  Gc.full_major ();
  let dropped_collected = !finalised >= 1 in
  let resumed_msg =
    match kept_k with
    | None -> "missing"
    | Some k -> Effect.Deep.continue k 99
  in
  print_endline (Printf.sprintf "dropped_collected=%b resumed=%s" dropped_collected resumed_msg)
