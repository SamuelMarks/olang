(** Clean-room conformance suite: `Domain.spawn`/`join` return values and uncaught exception propagation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#domains-and-lifecycle
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception ChildBoom of int

let () =
  let d_ok1 = Domain.spawn (fun () -> List.fold_left ( + ) 0 [ 10; 20; 30; 40 ]) in
  let d_ok2 = Domain.spawn (fun () -> String.uppercase_ascii "multicore") in
  let d_err = Domain.spawn (fun () -> raise (ChildBoom 73)) in

  let v1 = Domain.join d_ok1 in
  let v2 = Domain.join d_ok2 in
  let caught =
    try
      Domain.join d_err;
      -1
    with ChildBoom code -> code
  in
  print_endline (Printf.sprintf "%d %s %d" v1 v2 caught)
