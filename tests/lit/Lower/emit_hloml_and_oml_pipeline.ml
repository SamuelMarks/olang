(** Clean-room lowering pipeline skeleton test (XFAIL until -emit-hloml/-emit-oml land). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_fc1 -emit-hloml %s
   RUN: %olang_fc1 -emit-oml %s
   XFAIL: *
*)

let square n = n * n
