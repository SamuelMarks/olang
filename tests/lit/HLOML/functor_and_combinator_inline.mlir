// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- functor_and_combinator_inline.mlir - Module & combinator opt --===//
// SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
// RUN: %olang_opt --hloml-opt %s | %FileCheck %s

module {
  func.func private @ring_combine(%x: !hloml.int, %y: !hloml.int) -> !hloml.int {
    %s = "hloml.int_add"(%x, %y) : (!hloml.int, !hloml.int) -> !hloml.int
    %m_r = arith.constant 1073741823 : i64
    %m = "hloml.const_int"(%m_r) : (i64) -> !hloml.int
    %out = "hloml.int_and"(%s, %m) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  func.func private @ring_scale(%x: !hloml.int, %y: !hloml.int) -> !hloml.int {
    %p = "hloml.int_mul"(%x, %y) : (!hloml.int, !hloml.int) -> !hloml.int
    %m_r = arith.constant 1073741823 : i64
    %m = "hloml.const_int"(%m_r) : (i64) -> !hloml.int
    %out = "hloml.int_and"(%p, %m) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  func.func private @apply_first_class(%m: !hloml.module, %x: !hloml.int, %y: !hloml.int) -> !hloml.int {
    %i1_r = arith.constant 1 : i64
    %i1 = "hloml.const_int"(%i1_r) : (i64) -> !hloml.int
    %i2_r = arith.constant 2 : i64
    %i2 = "hloml.const_int"(%i2_r) : (i64) -> !hloml.int
    %i3_r = arith.constant 3 : i64
    %i3 = "hloml.const_int"(%i3_r) : (i64) -> !hloml.int
    %one = "hloml.unpack_module"(%m, %i1) : (!hloml.module, !hloml.int) -> !hloml.int
    %comb = "hloml.unpack_module"(%m, %i2) : (!hloml.module, !hloml.int) -> !hloml.closure
    %scl = "hloml.unpack_module"(%m, %i3) : (!hloml.module, !hloml.int) -> !hloml.closure
    %scaled = "hloml.apply"(%scl, %x, %y) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int
    %res = "hloml.apply"(%comb, %scaled, %one) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.int
    return %res : !hloml.int
  }

  func.func private @compose(%f: !hloml.closure, %g: !hloml.closure, %x: !hloml.int) -> !hloml.int {
    %gx = "hloml.apply"(%g, %x) : (!hloml.closure, !hloml.int) -> !hloml.int
    %fgx = "hloml.apply"(%f, %gx) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %fgx : !hloml.int
  }

  func.func private @affine(%mul: !hloml.int, %bias: !hloml.int, %x: !hloml.int) -> !hloml.int {
    %p = "hloml.int_mul"(%x, %mul) : (!hloml.int, !hloml.int) -> !hloml.int
    %s = "hloml.int_add"(%p, %bias) : (!hloml.int, !hloml.int) -> !hloml.int
    %m_r = arith.constant 1073741823 : i64
    %m = "hloml.const_int"(%m_r) : (i64) -> !hloml.int
    %out = "hloml.int_and"(%s, %m) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  // CHECK-LABEL: func.func private @compose__partial_
  // CHECK-NOT: hloml.apply
  // CHECK-NOT: hloml.make_closure
  // CHECK-NOT: call @
  // CHECK: hloml.int_mul
  // CHECK: hloml.int_add

  // CHECK-LABEL: func.func @specialize_apply_first_class(
  // CHECK-NOT: hloml.pack_module
  // CHECK-NOT: hloml.unpack_module
  // CHECK-NOT: hloml.apply
  // CHECK: hloml.int_mul
  // CHECK: hloml.int_add
  func.func @specialize_apply_first_class(%n1: !hloml.int, %i: !hloml.int) -> !hloml.int {
    %z_r = arith.constant 0 : i64
    %zero = "hloml.const_int"(%z_r) : (i64) -> !hloml.int
    %o_r = arith.constant 1 : i64
    %one = "hloml.const_int"(%o_r) : (i64) -> !hloml.int
    %comb_cl = "hloml.make_closure"() {arity = 2 : i64, callee = @ring_combine} : () -> !hloml.closure
    %scl_cl = "hloml.make_closure"() {arity = 2 : i64, callee = @ring_scale} : () -> !hloml.closure
    %b0 = "hloml.box_val"(%zero) : (!hloml.int) -> !hloml.val
    %b1 = "hloml.box_val"(%one) : (!hloml.int) -> !hloml.val
    %b2 = "hloml.box_val"(%comb_cl) : (!hloml.closure) -> !hloml.val
    %b3 = "hloml.box_val"(%scl_cl) : (!hloml.closure) -> !hloml.val
    %packed_mod = "hloml.pack_module"(%b0, %b1, %b2, %b3)
      : (!hloml.val, !hloml.val, !hloml.val, !hloml.val) -> !hloml.module
    %fc = call @apply_first_class(%packed_mod, %n1, %i)
      : (!hloml.module, !hloml.int, !hloml.int) -> !hloml.int
    return %fc : !hloml.int
  }

  // CHECK-LABEL: func.func @build_composed_stage(
  // CHECK-NOT: hloml.apply
  // CHECK: "hloml.make_closure"(%arg0, %arg1, %arg2, %arg3) {arity = 1 : i64, callee = @compose__partial_
  // CHECK-NOT: hloml.make_closure
  func.func @build_composed_stage(
      %a: !hloml.int,
      %b: !hloml.int,
      %c: !hloml.int,
      %d: !hloml.int) -> !hloml.closure {
    %aff_cl = "hloml.make_closure"() {arity = 3 : i64, callee = @affine} : () -> !hloml.closure
    %comp_cl = "hloml.make_closure"() {arity = 3 : i64, callee = @compose} : () -> !hloml.closure
    %f1_p = "hloml.apply"(%aff_cl, %a) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %f1 = "hloml.apply"(%f1_p, %b) : (!hloml.closure, !hloml.int) -> !hloml.closure
    %f2 = "hloml.apply"(%aff_cl, %c, %d) : (!hloml.closure, !hloml.int, !hloml.int) -> !hloml.closure
    %stage = "hloml.apply"(%comp_cl, %f1, %f2)
      : (!hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.closure
    return %stage : !hloml.closure
  }
}
