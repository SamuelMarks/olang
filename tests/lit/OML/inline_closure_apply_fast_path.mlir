// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- inline_closure_apply_fast_path.mlir - OML inline closure fast path ===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt --convert-oml-to-llvm %s | %FileCheck %s

module {
  // CHECK-LABEL: llvm.func @apply1_and_apply2_inline(
  func.func @apply1_and_apply2_inline(
      %ds: !oml.domain_state,
      %f1: !oml.value,
      %f2: !oml.value,
      %x: !oml.value) -> !oml.value {
    // 1-arg non-tail call emits inline Closure_tag/Infix_tag (247/-3) + uniform closinfo (4611686018427387907) fast path:
    // CHECK: llvm.mlir.constant(247 : i64)
    // CHECK: llvm.mlir.constant(-3 : i64)
    // CHECK: llvm.mlir.constant(4611686018427387907 : i64)
    // CHECK: llvm.call %{{.*}}(%arg0, %arg1, %arg3) : !llvm.ptr, (!llvm.ptr, i64, i64) -> i64
    // CHECK: llvm.call @olang_rt_apply1(
    %y = "oml.apply_closure"(%ds, %f1, %x) : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value

    // 2-arg non-tail call emits inline uniform closinfo (4611686018427387909) fast path + @olang_rt_apply2 fallback:
    // CHECK: llvm.mlir.constant(4611686018427387909 : i64)
    // CHECK: llvm.call @olang_rt_apply2(
    %z = "oml.apply_closure"(%ds, %f2, %x, %y)
      : (!oml.domain_state, !oml.value, !oml.value, !oml.value) -> !oml.value
    %one = arith.constant 1 : i64
    %t = "oml.tag_int"(%one) : (i64) -> !oml.value
    // Keep %z live after a subsequent op so neither apply1 nor apply2 is in tail position:
    %r = "oml.apply_closure"(%ds, %f1, %z) : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    return %r : !oml.value
  }
}
