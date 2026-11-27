(** Clean-room pattern compilation test: redundant pattern arm warning under -w +A. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

let classify_pair (p : bool * bool) =
  match p with
  | true, _ -> 1
  | false, _ -> 2
  (* WARNING@+1: unused *)
  | true, true -> 3
