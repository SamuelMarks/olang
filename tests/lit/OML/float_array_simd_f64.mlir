// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- float_array_simd_f64.mlir - Unboxed f64 SIMD & bounds elision ===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt --oml-opt %s | %FileCheck %s --check-prefix=OML
// RUN: %olang_opt --oml-opt %s | %olang_opt --convert-oml-to-llvm-statepoints - | %FileCheck %s --check-prefix=LLVM

module {
  // OML-LABEL: func.func @axpy_provable_loop(
  // OML-NOT: oml.box_float
  // OML-NOT: oml.caml_modify
  // OML-NOT: 254
  // OML: "oml.float_array_get"{{.*}}bounds_mode = "provably_in_bounds"
  // OML: "oml.float_array_set"{{.*}}bounds_mode = "provably_in_bounds"
  // LLVM-LABEL: llvm.func @axpy_provable_loop(
  // LLVM-NOT: @caml_array_bound_error
  // LLVM-NOT: @caml_modify
  // LLVM-NOT: 254 : i64
  // LLVM: alias_scopes
  // LLVM: noalias_scopes
  // LLVM: llvm.fmul{{.*}}fastmathFlags = #llvm.fastmath<contract>
  // LLVM: llvm.fadd{{.*}}fastmathFlags = #llvm.fastmath<contract>
  func.func @axpy_provable_loop(%ds: !oml.domain_state, %alpha: f64) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %x = "oml.alloc_double_array"(%ds, %c4) : (!oml.domain_state, i64) -> !oml.value
    %y = "oml.alloc_double_array"(%ds, %c4) : (!oml.domain_state, i64) -> !oml.value
    cf.br ^hdr(%c0 : i64)

  ^hdr(%i: i64):
    %in_b = llvm.icmp "slt" %i, %c4 : i64
    cf.cond_br %in_b, ^body, ^exit

  ^body:
    %xi = "oml.float_array_get"(%x, %i) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %yi = "oml.float_array_get"(%y, %i) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %prod = llvm.fmul %alpha, %xi : f64
    %sum = llvm.fadd %prod, %yi : f64
    "oml.float_array_set"(%y, %i, %sum) {bounds_mode = "checked"} : (!oml.value, i64, f64) -> ()
    %next = llvm.add %i, %c1 : i64
    cf.br ^hdr(%next : i64)

  ^exit:
    %wo = "oml.header_wosize"(%y) : (!oml.value) -> i64
    %len = "oml.tag_int"(%wo) : (i64) -> !oml.value
    return %len : !oml.value
  }

  // OML-LABEL: func.func @checked_dynamic_update(
  // OML: "oml.float_array_get"{{.*}}bounds_mode = "checked"
  // OML: "oml.float_array_set"{{.*}}bounds_mode = "checked"
  // LLVM-LABEL: llvm.func @checked_dynamic_update(
  // LLVM: llvm.icmp "ult"
  // LLVM: llvm.cond_br {{.*}} weights([2000, 1])
  // LLVM: llvm.call @caml_array_bound_error()
  // LLVM-NOT: @caml_modify
  func.func @checked_dynamic_update(%arr: !oml.value, %idx: i64, %delta: f64) -> f64 {
    %cur = "oml.float_array_get"(%arr, %idx) {bounds_mode = "checked"} : (!oml.value, i64) -> f64
    %upd = llvm.fsub %cur, %delta : f64
    "oml.float_array_set"(%arr, %idx, %upd) {bounds_mode = "checked"} : (!oml.value, i64, f64) -> ()
    return %upd : f64
  }
}
