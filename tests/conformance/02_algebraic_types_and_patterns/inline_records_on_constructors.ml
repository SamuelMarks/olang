(** Clean-room conformance suite: inline records with mutable fields on ADT constructors. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type node =
  | Leaf
  | Counter of { mutable count : int; label : string }

let bump = function
  | Leaf -> 0
  | Counter r ->
      r.count <- r.count + 5;
      r.count

let () =
  let c = Counter { count = 3; label = "hits" } in
  let v1 = bump c in
  let v2 = bump c in
  assert (bump Leaf = 0 && v1 = 8 && v2 = 13);
  print_endline (Printf.sprintf "%d %d" v1 v2)
