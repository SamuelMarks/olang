// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- minor_heap_and_write_barrier.mlir - OML GC & barrier IR ------===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @minor_alloc_and_caml_modify
  func.func @minor_alloc_and_caml_modify(
      %ds: !oml.domain_state,
      %hdr: !oml.header,
      %idx: i64,
      %v0: !oml.value,
      %v1: !oml.value) -> !oml.value {
    // CHECK: oml.poll_safepoint
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    // CHECK: oml.alloc_small
    %blk = "oml.alloc_small"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    // CHECK: oml.store_init
    "oml.store_init"(%blk, %idx, %v0) : (!oml.value, i64, !oml.value) -> ()
    // CHECK: oml.caml_modify
    "oml.caml_modify"(%ds, %blk, %idx, %v1) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    // CHECK: oml.load_field
    %loaded = "oml.load_field"(%blk, %idx) : (!oml.value, i64) -> !oml.value
    return %loaded : !oml.value
  }
}
