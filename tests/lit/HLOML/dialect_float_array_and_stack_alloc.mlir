// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- dialect_float_array_and_stack_alloc.mlir - HLOML Wave 00A ops -===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @hloml_float_array_and_stack_ops
  func.func @hloml_float_array_and_stack_ops(%n: !hloml.int, %idx: !hloml.int, %init: !hloml.float, %next: !hloml.float) -> !hloml.float {
    // CHECK: hloml.float_array_alloc
    %arr = "hloml.float_array_alloc"(%n, %init) : (!hloml.int, !hloml.float) -> !hloml.float_array
    // CHECK: hloml.float_array_len
    %len = "hloml.float_array_len"(%arr) : (!hloml.float_array) -> !hloml.int
    // CHECK: hloml.float_array_set
    %u = "hloml.float_array_set"(%arr, %idx, %next) {bounds_mode = "checked"} : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    // CHECK: hloml.float_array_get
    %got = "hloml.float_array_get"(%arr, %idx) {bounds_mode = "provably_in_bounds"} : (!hloml.float_array, !hloml.int) -> !hloml.float
    // CHECK: hloml.stack_construct_tuple
    %tup = "hloml.stack_construct_tuple"(%len, %idx) : (!hloml.int, !hloml.int) -> !hloml.tuple
    // CHECK: hloml.stack_construct_adt
    %adt = "hloml.stack_construct_adt"(%idx, %tup) : (!hloml.int, !hloml.tuple) -> !hloml.adt
    return %init : !hloml.float
  }
}
