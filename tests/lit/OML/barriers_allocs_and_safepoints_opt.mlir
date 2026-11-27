// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- barriers_allocs_and_safepoints_opt.mlir - OML passes IR -----===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt --oml-opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @coalesce_and_elim_barriers(
  func.func @coalesce_and_elim_barriers(%ds: !oml.domain_state, %ptr_val: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %imm = "oml.tag_int"(%c2) : (i64) -> !oml.value

    %h1 = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    // CHECK: oml.alloc_small
    %b1 = "oml.alloc_small"(%ds, %h1) : (!oml.domain_state, !oml.header) -> !oml.value
    // Fresh young block mutation before any safepoint -> barrier eliminated:
    "oml.caml_modify"(%ds, %b1, %c0, %ptr_val) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()

    %h2 = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    // Coalesced into first alloc_small via oml.infix_offset:
    // CHECK-NOT: oml.alloc_small
    // CHECK: oml.infix_offset
    %b2 = "oml.alloc_small"(%ds, %h2) : (!oml.domain_state, !oml.header) -> !oml.value
    // Provable LSB=1 immediate store -> barrier eliminated:
    // CHECK-NOT: oml.caml_modify
    "oml.caml_modify"(%ds, %b2, %c0, %imm) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    return %b2 : !oml.value
  }

  // CHECK-LABEL: func.func @bounded_leaf(
  func.func @bounded_leaf(%ds: !oml.domain_state, %x: i64) -> !oml.value {
    // CHECK-NOT: oml.poll_safepoint
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %t = "oml.tag_int"(%x) : (i64) -> !oml.value
    return %t : !oml.value
  }
}
