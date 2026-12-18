// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- tail_return_sinking_and_immediates.mlir - OML tail & imm -----===//
// SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
// RUN: %olang_opt --oml-opt %s | %FileCheck %s --check-prefix=OML
// RUN: %olang_opt --oml-opt %s | %olang_opt --convert-oml-to-llvm - | %FileCheck %s --check-prefix=LLVM

module {
  // OML-LABEL: func.func @branching_tail_and_loop_imm(
  // OML: "oml.caml_modify"
  // LLVM-LABEL: llvm.func @branching_tail_and_loop_imm(
  // LLVM-NOT: @olang_rt_remember_field
  // LLVM: llvm.call @olang_rt_shade_old_if_marking
  // LLVM: llvm.call musttail @branching_tail_and_loop_imm(
  // LLVM: llvm.call musttail @branching_tail_and_loop_imm(
  func.func @branching_tail_and_loop_imm(
      %ds: !oml.domain_state,
      %cond1: i1,
      %cond2: i1,
      %cell: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %imm_init = "oml.tag_int"(%c1) : (i64) -> !oml.value
    cf.br ^bb1(%imm_init : !oml.value)

  ^bb1(%acc: !oml.value):
    "oml.caml_modify"(%ds, %cell, %c0, %acc) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    cf.cond_br %cond1, ^bb2, ^bb3

  ^bb2:
    %r1 = call @branching_tail_and_loop_imm(%ds, %cond1, %cond2, %cell)
      : (!oml.domain_state, i1, i1, !oml.value) -> !oml.value
    %u1 = "oml.untag_int"(%r1) : (!oml.value) -> i64
    %t1 = "oml.tag_int"(%u1) : (i64) -> !oml.value
    cf.br ^bb6(%t1 : !oml.value)

  ^bb3:
    cf.cond_br %cond2, ^bb4, ^bb5

  ^bb4:
    %r2 = call @branching_tail_and_loop_imm(%ds, %cond2, %cond1, %cell)
      : (!oml.domain_state, i1, i1, !oml.value) -> !oml.value
    cf.br ^bb5_join(%r2 : !oml.value)

  ^bb5:
    cf.br ^bb5_join(%acc : !oml.value)

  ^bb5_join(%inner: !oml.value):
    cf.br ^bb6(%inner : !oml.value)

  ^bb6(%merged: !oml.value):
    return %merged : !oml.value
  }
}
