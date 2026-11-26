// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- fiber_stack_switching.mlir - OML OCaml 5 fiber runtime IR ----===//
// SPEC: specs/06-effects-and-fibers.md#fiber-stack-growth-and-gc-scanning
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @fiber_stack_ops
  func.func @fiber_stack_ops(
      %ds: !oml.domain_state,
      %retc: !oml.value,
      %exnc: !oml.value,
      %effc: !oml.value,
      %body: !oml.value,
      %arg: !oml.value) -> !oml.value {
    // CHECK: oml.alloc_fiber
    %fib = "oml.alloc_fiber"(%retc, %exnc, %effc) : (!oml.value, !oml.value, !oml.value) -> !oml.fiber
    // CHECK: oml.runstack
    %r0 = "oml.runstack"(%fib, %body, %arg) : (!oml.fiber, !oml.value, !oml.value) -> !oml.value
    // CHECK: oml.perform_switch
    %r1 = "oml.perform_switch"(%ds, %r0) : (!oml.domain_state, !oml.value) -> !oml.value
    // CHECK: oml.resume_fiber
    %r2 = "oml.resume_fiber"(%fib, %body, %r1) : (!oml.fiber, !oml.value, !oml.value) -> !oml.value
    // CHECK: oml.discontinue_fiber
    %r3 = "oml.discontinue_fiber"(%fib, %r2) : (!oml.fiber, !oml.value) -> !oml.value
    // CHECK: oml.reperform_unhandled
    %r4 = "oml.reperform_unhandled"(%fib, %r3) : (!oml.fiber, !oml.value) -> !oml.value
    return %r4 : !oml.value
  }
}
