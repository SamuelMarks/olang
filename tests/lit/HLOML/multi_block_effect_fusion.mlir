// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- multi_block_effect_fusion.mlir - Multi-arm effect fusion ------===//
// SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
// RUN: %olang_opt --hloml-opt %s | %FileCheck %s

module {
  func.func private @pure_mix(%x: !hloml.int, %acc: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%x, %acc) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @efree_body(%acc: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %v = call @pure_mix(%x, %acc) : (!hloml.int, !hloml.int) -> !hloml.int
    return %v : !hloml.int
  }

  func.func private @id_retc(%v: !hloml.int) -> !hloml.int {
    return %v : !hloml.int
  }

  func.func private @zero_exnc(%e: !hloml.val) -> !hloml.int {
    %z_r = arith.constant 0 : i64
    %z = "hloml.const_int"(%z_r) : (i64) -> !hloml.int
    return %z : !hloml.int
  }

  func.func private @multi_arm_effc(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.adt {
    %b = "hloml.box_val"(%eff) : (!hloml.effect) -> !hloml.val
    %a = "hloml.unbox_val"(%b) : (!hloml.val) -> !hloml.adt
    %tag = "hloml.read_tag"(%a) : (!hloml.adt) -> !hloml.int
    %t10_r = arith.constant 10 : i64
    %t10 = "hloml.const_int"(%t10_r) : (i64) -> !hloml.int
    %eq10 = "hloml.cmp"(%tag, %t10) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %c10 = "hloml.switch_int"(%eq10) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %c10, ^bb1, ^bb2

  ^bb1:
    %v1_r = arith.constant 10 : i64
    %v1 = "hloml.const_int"(%v1_r) : (i64) -> !hloml.int
    %r1 = "hloml.continue_deep"(%k, %v1) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %s1_r = arith.constant 1 : i64
    %s1_t = "hloml.const_int"(%s1_r) : (i64) -> !hloml.int
    %some1 = "hloml.construct_adt"(%s1_t, %r1) : (!hloml.int, !hloml.int) -> !hloml.adt
    return %some1 : !hloml.adt

  ^bb2:
    %t20_r = arith.constant 20 : i64
    %t20 = "hloml.const_int"(%t20_r) : (i64) -> !hloml.int
    %eq20 = "hloml.cmp"(%tag, %t20) {predicate = "eq"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %c20 = "hloml.switch_int"(%eq20) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %c20, ^bb3, ^bb4

  ^bb3:
    %v2_r = arith.constant 32 : i64
    %v2 = "hloml.const_int"(%v2_r) : (i64) -> !hloml.int
    %r2 = "hloml.continue_deep"(%k, %v2) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %s2_r = arith.constant 1 : i64
    %s2_t = "hloml.const_int"(%s2_r) : (i64) -> !hloml.int
    %some2 = "hloml.construct_adt"(%s2_t, %r2) : (!hloml.int, !hloml.int) -> !hloml.adt
    return %some2 : !hloml.adt

  ^bb4:
    %n_r = arith.constant 0 : i64
    %n_t = "hloml.const_int"(%n_r) : (i64) -> !hloml.int
    %none = "hloml.construct_adt"(%n_t) : (!hloml.int) -> !hloml.adt
    return %none : !hloml.adt
  }

  func.func private @emit_perform_helper(%eff: !hloml.effect) -> !hloml.int {
    %got = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    return %got : !hloml.int
  }

  func.func private @two_performs_body(%e1: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %a = call @emit_perform_helper(%e1) : (!hloml.effect) -> !hloml.int
    %s = "hloml.int_add"(%a, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s : !hloml.int
  }

  func.func private @stash_closure(!hloml.closure) -> !hloml.int

  func.func private @use_saved_k(%saved: !hloml.cont_deep, %v: !hloml.int) -> !hloml.int {
    %r = "hloml.continue_deep"(%saved, %v) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    return %r : !hloml.int
  }

  func.func private @escaping_k_effc(%eff: !hloml.effect, %k: !hloml.cont_deep) -> !hloml.int {
    %esc = "hloml.make_closure"(%k) {arity = 1 : i64, callee = @use_saved_k} : (!hloml.cont_deep) -> !hloml.closure
    %out = call @stash_closure(%esc) : (!hloml.closure) -> !hloml.int
    return %out : !hloml.int
  }

  // CHECK-LABEL: func.func @guarded_step_effect_free(
  // CHECK-NOT: hloml.match_with_deep
  // CHECK-NOT: hloml.make_closure
  func.func @guarded_step_effect_free(%x: !hloml.int, %acc: !hloml.int) -> !hloml.int {
    %b_cl = "hloml.make_closure"(%acc) {arity = 1 : i64, callee = @efree_body} : (!hloml.int) -> !hloml.closure
    %r_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @id_retc} : () -> !hloml.closure
    %x_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @zero_exnc} : () -> !hloml.closure
    %e_cl = "hloml.make_closure"() {arity = 2 : i64, callee = @escaping_k_effc} : () -> !hloml.closure
    %res = "hloml.match_with_deep"(%b_cl, %x, %r_cl, %x_cl, %e_cl)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %res : !hloml.int
  }

  // CHECK-LABEL: func.func @multi_arm_tail_resumptive(
  // CHECK-NOT: hloml.match_with_deep
  // CHECK-NOT: hloml.continue_deep
  // CHECK: cf.cond_br
  func.func @multi_arm_tail_resumptive(%eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %b_cl = "hloml.make_closure"(%eff) {arity = 1 : i64, callee = @two_performs_body} : (!hloml.effect) -> !hloml.closure
    %r_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @id_retc} : () -> !hloml.closure
    %x_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @zero_exnc} : () -> !hloml.closure
    %e_cl = "hloml.make_closure"() {arity = 2 : i64, callee = @multi_arm_effc} : () -> !hloml.closure
    %res = "hloml.match_with_deep"(%b_cl, %x, %r_cl, %x_cl, %e_cl)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %res : !hloml.int
  }

  // CHECK-LABEL: func.func @escaping_k_bailout(
  // CHECK: hloml.match_with_deep
  func.func @escaping_k_bailout(%eff: !hloml.effect, %x: !hloml.int) -> !hloml.int {
    %b_cl = "hloml.make_closure"(%eff) {arity = 1 : i64, callee = @two_performs_body} : (!hloml.effect) -> !hloml.closure
    %r_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @id_retc} : () -> !hloml.closure
    %x_cl = "hloml.make_closure"() {arity = 1 : i64, callee = @zero_exnc} : () -> !hloml.closure
    %e_cl = "hloml.make_closure"() {arity = 2 : i64, callee = @escaping_k_effc} : () -> !hloml.closure
    %res = "hloml.match_with_deep"(%b_cl, %x, %r_cl, %x_cl, %e_cl)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %res : !hloml.int
  }
}
