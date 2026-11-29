(** Clean-room conformance suite: immutable record functional update (`with`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type point3 = { x : int; y : int; z : int }
type solo = { only : int }

let () =
  let p0 = { x = 1; y = 2; z = 3 } in
  let p1 = { p0 with y = 20; z = 30 } in
  let s0 = { only = 7 } in
  let s1 = { only = s0.only + 1 } in
  assert (p0.y = 2 && p1.x = 1 && p1.y = 20 && p1.z = 30);
  assert (s1.only = 8);
  print_endline (Printf.sprintf "%d,%d,%d,%d" p1.x p1.y p1.z s1.only)
