(** Clean-room pattern compilation test: non-exhaustive match warning under -w +A. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

type color = Red | Green | Blue

let all_colors = [Red; Green; Blue]

(* WARNING@+1: not exhaustive *)
let partial_code = function
  | Red -> 1
  | Green -> 2
