(** Clean-room conformance suite: `Gc.finalise` resurrection safety and `Gc.finalise_last`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#lazy-weak-ephemerons-and-finalisers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type tracked = { mutable id : int }

let make_tracked
    (events : string list ref)
    (graveyard : tracked option ref) : unit =
  let obj1 = { id = 101 } in
  let obj2 = { id = 202 } in
  Gc.finalise
    (fun v ->
      events := Printf.sprintf "resurrect:%d" v.id :: !events;
      (* Resurrect `obj1` into global `graveyard` during finalisation! *)
      graveyard := Some v)
    obj1;
  Gc.finalise_last
    (fun () -> events := "finalise_last:202" :: !events)
    obj2

let () =
  let events : string list ref = ref [] in
  let graveyard : tracked option ref = ref None in
  (Sys.opaque_identity make_tracked) events graveyard;
  Gc.full_major ();
  Gc.full_major ();
  let resurrected_id =
    match !graveyard with
    | None -> -1
    | Some v -> v.id
  in
  let has_res = List.mem "resurrect:101" !events in
  let has_last = List.mem "finalise_last:202" !events in
  print_endline (Printf.sprintf "res_id=%d has_res=%b has_last=%b" resurrected_id has_res has_last)
