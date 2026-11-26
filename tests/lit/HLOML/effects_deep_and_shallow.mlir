// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- effects_deep_and_shallow.mlir - HLOML OCaml 5 effects IR -----===//
// SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @algebraic_effect_ops
  func.func @algebraic_effect_ops(
      %body: !hloml.closure,
      %retc: !hloml.closure,
      %exnc: !hloml.closure,
      %effc: !hloml.closure,
      %kd: !hloml.cont_deep,
      %arg: !hloml.int) -> !hloml.int {
    // CHECK: hloml.effect_new
    %eff = "hloml.effect_new"(%arg) : (!hloml.int) -> !hloml.effect
    // CHECK: hloml.perform
    %p = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    // CHECK: hloml.match_with_deep
    %deep = "hloml.match_with_deep"(%body, %p, %retc, %exnc, %effc)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    // CHECK: hloml.continue_deep
    %res1 = "hloml.continue_deep"(%kd, %deep) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    // CHECK: hloml.make_exn
    %exn = "hloml.make_exn"(%res1) : (!hloml.int) -> !hloml.adt
    // CHECK: hloml.discontinue_deep
    %res2 = "hloml.discontinue_deep"(%kd, %exn) : (!hloml.cont_deep, !hloml.adt) -> !hloml.int
    // CHECK: hloml.fiber_shallow
    %ks = "hloml.fiber_shallow"(%body) : (!hloml.closure) -> !hloml.cont_shallow
    // CHECK: hloml.continue_with_shallow
    %res3 = "hloml.continue_with_shallow"(%ks, %res2, %retc, %exnc, %effc)
      : (!hloml.cont_shallow, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %res3 : !hloml.int
  }
}
