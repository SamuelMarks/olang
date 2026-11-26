(** Clean-room negative semantic test: value restriction on mutable references. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test check-errors --mode oracle %s
*)

let shared_slot = ref None

let () =
  shared_slot := Some 42;
  (* ERROR@+1: type int *)
  shared_slot := Some "ill-typed-polymorphic-ref"
