// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- llvm_frametable_and_tailcall_opt.mlir - OML -> LLVM IR ------===//
// SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
// RUN: %olang_opt --convert-oml-to-llvm %s | %FileCheck %s

// CHECK: llvm.mlir.global external constant @olang_frametable_{{.*}}
// CHECK: llvm.func @olang_rt_call_gc(!llvm.ptr, i64)

module {
  // CHECK-LABEL: llvm.func @alloc_and_atomic(%arg0: !llvm.ptr, %arg1: i64) -> i64
  func.func @alloc_and_atomic(%ds: !oml.domain_state, %root: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    // CHECK: llvm.icmp "uge"
    // CHECK: llvm.call @olang_rt_call_gc
    %blk = "oml.alloc_small"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    "oml.store_init"(%blk, %c0, %root) : (!oml.value, i64, !oml.value) -> ()
    // OCaml 5.5.2 Bugfix #1: acquire atomic field load:
    // CHECK: llvm.load {{.*}} atomic acquire
    %acq = "oml.atomic_field_load_acq"(%blk, %c0) : (!oml.value, i64) -> !oml.value
    return %acq : !oml.value
  }

  // CHECK-LABEL: llvm.func @even_tail(%arg0: !llvm.ptr, %arg1: i64) -> i64
  func.func @even_tail(%ds: !oml.domain_state, %n: !oml.value) -> !oml.value {
    // CHECK: llvm.call @odd_tail(%arg0, %arg1) {tail_kind = #llvm.tail_kind<musttail>} : (!llvm.ptr, i64) -> i64
    %r = call @odd_tail(%ds, %n) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  // CHECK-LABEL: llvm.func @odd_tail(%arg0: !llvm.ptr, %arg1: i64) -> i64
  func.func @odd_tail(%ds: !oml.domain_state, %n: !oml.value) -> !oml.value {
    // CHECK: llvm.call @even_tail(%arg0, %arg1) {tail_kind = #llvm.tail_kind<musttail>} : (!llvm.ptr, i64) -> i64
    %r = call @even_tail(%ds, %n) : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }
}
