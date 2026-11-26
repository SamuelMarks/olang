// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- tagged_immediates_and_headers.mlir - OML tags and headers IR -===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @tagged_words_and_headers
  func.func @tagged_words_and_headers(%raw: i64, %wo: i64, %tag: i8, %ds: !oml.domain_state) -> i64 {
    // CHECK: oml.tag_int
    %imm = "oml.tag_int"(%raw) : (i64) -> !oml.value
    // CHECK: oml.is_immediate
    %f_imm = "oml.is_immediate"(%imm) : (!oml.value) -> i1
    // CHECK: oml.is_block
    %f_blk = "oml.is_block"(%imm) : (!oml.value) -> i1
    // CHECK: oml.make_header
    %hdr = "oml.make_header"(%wo, %tag) : (i64, i8) -> !oml.header
    // CHECK: oml.alloc_shr
    %blk = "oml.alloc_shr"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    // CHECK: oml.header_tag
    %rt_tag = "oml.header_tag"(%blk) : (!oml.value) -> i8
    // CHECK: oml.header_wosize
    %rt_wo = "oml.header_wosize"(%blk) : (!oml.value) -> i64
    // CHECK: oml.untag_int
    %back = "oml.untag_int"(%imm) : (!oml.value) -> i64
    return %back : i64
  }
}
