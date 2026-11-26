// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- unboxed_float_arrays.mlir - OML Double_tag & float array IR --===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @float_boxing_and_flat_arrays
  func.func @float_boxing_and_flat_arrays(%ds: !oml.domain_state, %n: i64, %x: f64) -> f64 {
    // CHECK: oml.alloc_double_array
    %arr = "oml.alloc_double_array"(%ds, %n) : (!oml.domain_state, i64) -> !oml.value
    // CHECK: oml.box_float
    %boxed = "oml.box_float"(%ds, %x) : (!oml.domain_state, f64) -> !oml.value
    // CHECK: oml.unbox_float
    %unboxed = "oml.unbox_float"(%boxed) : (!oml.value) -> f64
    return %unboxed : f64
  }
}
