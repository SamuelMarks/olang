(** Clean-room olang-fc1 negative diagnostic check (XFAIL until typechecker lands). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test check-errors --mode fc1 %s
   XFAIL: *
*)

let shared_slot = ref None

let () =
  shared_slot := Some 1;
  (* ERROR@+1: type int *)
  shared_slot := Some "mismatch"
