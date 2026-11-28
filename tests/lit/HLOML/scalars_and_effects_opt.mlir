// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- scalars_and_effects_opt.mlir - HLOML fold, unbox & effects --===//
// SPEC: specs/06-effects-and-fibers.md#deep-and-shallow-handlers
// RUN: %olang_opt --hloml-opt %s | %FileCheck %s --check-prefix=OPT
// RUN: %olang_opt --convert-hloml-to-oml %s | %FileCheck %s --check-prefix=OML
// RUN: %olang_opt --O2 %s | %FileCheck %s --check-prefix=O2

module {
  func.func private @reader_body(%u: !hloml.int) -> !hloml.int {
    %eff = "hloml.effect_new"(%u) : (!hloml.int) -> !hloml.effect
    %got = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %sum = "hloml.int_add"(%got, %u) : (!hloml.int, !hloml.int) -> !hloml.int
    return %sum : !hloml.int
  }

  func.func private @reader_retc(%v: !hloml.int) -> !hloml.int {
    return %v : !hloml.int
  }

  func.func private @reader_exnc(%e: !hloml.val) -> !hloml.int {
    %z = arith.constant 0 : i64
    %zi = "hloml.const_int"(%z) : (i64) -> !hloml.int
    return %zi : !hloml.int
  }

  func.func private @reader_effc(%state: !hloml.int, %eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %res = "hloml.continue_deep"(%k, %state) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %res : !hloml.int
  }

  // OPT-LABEL: func.func @unbox_floats(
  func.func @unbox_floats(%fx: f64, %fy: f64) -> !hloml.float {
    %bfx = "hloml.const_float"(%fx) : (f64) -> !hloml.float
    %bfy = "hloml.const_float"(%fy) : (f64) -> !hloml.float
    // OPT: llvm.fadd
    %bfsum = "hloml.float_add"(%bfx, %bfy) : (!hloml.float, !hloml.float) -> !hloml.float
    %keep_f = "hloml.box_val"(%bfsum) : (!hloml.float) -> !hloml.val
    %unb = "hloml.unbox_val"(%keep_f) : (!hloml.val) -> !hloml.float
    return %unb : !hloml.float
  }

  // OPT-LABEL: func.func @compute(
  // OML-LABEL: func.func @compute(%arg0: !oml.domain_state
  // O2-LABEL: llvm.func @compute(%arg0: !llvm.ptr
  func.func @compute(%x: !hloml.int) -> !hloml.int {
    %c40_raw = arith.constant 40 : i64
    %c2_raw = arith.constant 2 : i64
    %c40 = "hloml.const_int"(%c40_raw) : (i64) -> !hloml.int
    %c2 = "hloml.const_int"(%c2_raw) : (i64) -> !hloml.int
    // OPT: arith.constant 42 : i64
    %c42 = "hloml.int_add"(%c40, %c2) : (!hloml.int, !hloml.int) -> !hloml.int

    %b_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @reader_body} : () -> !hloml.closure
    %r_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @reader_retc} : () -> !hloml.closure
    %x_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @reader_exnc} : () -> !hloml.closure
    %e_cl = "hloml.make_closure"(%c42) {arity = 2 : i64, callee = @reader_effc} : (!hloml.int) -> !hloml.closure
    // OPT-NOT: hloml.match_with_deep
    // OPT-NOT: hloml.perform
    // OML: oml.alloc_fiber
    // OML: oml.runstack
    %handled = "hloml.match_with_deep"(%b_cl, %x, %r_cl, %x_cl, %e_cl)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %handled : !hloml.int
  }
}
