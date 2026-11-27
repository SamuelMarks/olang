// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- modules_and_closures_opt.mlir - HLOML module & closure opt --===//
// SPEC: specs/04-modules-and-functors.md#module-dependent-functions-modular-explicits
// RUN: %olang_opt --hloml-opt %s | %FileCheck %s

module {
  func.func private @add_captured(%env: !hloml.int, %x: !hloml.int, %y: !hloml.int) -> !hloml.int {
    %s1 = "hloml.int_add"(%env, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    %s2 = "hloml.int_add"(%s1, %y) : (!hloml.int, !hloml.int) -> !hloml.int
    return %s2 : !hloml.int
  }

  func.func private @use_mod(%m: !hloml.module, %x: !hloml.int) -> !hloml.int {
    %z_raw = arith.constant 0 : i64
    %z = "hloml.const_int"(%z_raw) : (i64) -> !hloml.int
    %base = "hloml.unpack_module"(%m, %z) : (!hloml.module, !hloml.int) -> !hloml.int
    %out = "hloml.int_add"(%base, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  // CHECK-LABEL: func.func private @use_mod__modspec_0(
  // CHECK-NOT: hloml.unpack_module

  // CHECK-LABEL: func.func @entry(
  func.func @entry(%k: !hloml.int, %a: !hloml.int, %b: !hloml.int) -> !hloml.int {
    %boxed_k = "hloml.box_val"(%k) : (!hloml.int) -> !hloml.val
    %m = "hloml.pack_module"(%boxed_k) : (!hloml.val) -> !hloml.module
    // CHECK-NOT: hloml.pack_module
    // CHECK: call @use_mod__modspec_0
    %m_res = call @use_mod(%m, %a) : (!hloml.module, !hloml.int) -> !hloml.int

    %cl = "hloml.make_closure"(%m_res) {arity = 2 : i64, callee = @add_captured} : (!hloml.int) -> !hloml.closure
    %part = "hloml.apply"(%cl, %a) : (!hloml.closure, !hloml.int) -> !hloml.closure
    // CHECK-NOT: hloml.make_closure
    // CHECK-NOT: hloml.apply
    // CHECK: call @add_captured
    %tot = "hloml.apply"(%part, %b) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %tot : !hloml.int
  }
}
