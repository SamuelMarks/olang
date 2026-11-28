(** Clean-room multi-level lowering pipeline test (-emit-hloml, -emit-oml, -emit-llvm-dialect). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_fc1 -emit-hloml %s | %FileCheck %s --check-prefix=HLOML
   RUN: %olang_fc1 -emit-oml %s | %FileCheck %s --check-prefix=OML
   RUN: %olang_fc1 -emit-llvm-dialect %s | %FileCheck %s --check-prefix=LLVM
*)

(* HLOML: func.func private @Emit_hloml_and_oml_pipeline__let_fn_0
   HLOML: hloml.int_mul
   OML: !oml.domain_state
   OML: oml.untag_int
   LLVM: llvm.mlir.global external constant @olang_frametable_
   LLVM: llvm.func
   LLVM: llvm.mul
*)
let square n = n * n
