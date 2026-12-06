// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- dialect_float_array_and_stack_alloc.mlir - OML Wave 00A ops ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @oml_float_array_and_stack_ops
  func.func @oml_float_array_and_stack_ops(%ds: !oml.domain_state, %idx: i64, %val: f64) -> f64 {
    %c4 = arith.constant 4 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %arr = "oml.alloc_double_array"(%ds, %c4) : (!oml.domain_state, i64) -> !oml.value
    // CHECK: oml.float_array_set
    "oml.float_array_set"(%arr, %idx, %val) {bounds_mode = "checked"} : (!oml.value, i64, f64) -> ()
    // CHECK: oml.float_array_get
    %loaded = "oml.float_array_get"(%arr, %idx) {bounds_mode = "provably_in_bounds"} : (!oml.value, i64) -> f64
    %hdr = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    // CHECK: oml.alloc_stack_block
    %stk = "oml.alloc_stack_block"(%hdr) : (!oml.header) -> !oml.value
    return %val : f64
  }
}
