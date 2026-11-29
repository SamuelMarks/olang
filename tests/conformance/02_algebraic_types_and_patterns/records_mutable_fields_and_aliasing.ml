(** Clean-room conformance suite: mutable record fields and shared alias visibility. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type cell_pair = { mutable left : int; right : int }

let () =
  let orig = { left = 10; right = 5 } in
  let alias = orig in
  let copy = { orig with right = 6 } in
  alias.left <- 99;
  assert (orig.left = 99 && copy.left = 10 && copy.right = 6);
  print_endline (Printf.sprintf "%d %d %d" orig.left copy.left copy.right)
