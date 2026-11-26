// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- atomics_and_c_ffi.mlir - OML atomics and C FFI IR ------------===//
// SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @low_level_atomics_and_ffi
  func.func @low_level_atomics_and_ffi(
      %ds: !oml.domain_state,
      %cell: !oml.value,
      %delta: !oml.value,
      %c_fn: !oml.c_ptr) -> !oml.value {
    // CHECK: oml.atomic_load_acq
    %cur = "oml.atomic_load_acq"(%cell) : (!oml.value) -> !oml.value
    // CHECK: oml.atomic_store_rel
    "oml.atomic_store_rel"(%ds, %cell, %cur) : (!oml.domain_state, !oml.value, !oml.value) -> ()
    // CHECK: oml.atomic_cas_seqcst
    %ok = "oml.atomic_cas_seqcst"(%ds, %cell, %cur, %delta)
      : (!oml.domain_state, !oml.value, !oml.value, !oml.value) -> i1
    // CHECK: oml.atomic_faa_seqcst
    %prev = "oml.atomic_faa_seqcst"(%cell, %delta) : (!oml.value, !oml.value) -> !oml.value
    // CHECK: oml.c_call_noalloc
    %raw = "oml.c_call_noalloc"(%c_fn, %prev, %cur) : (!oml.c_ptr, !oml.value, !oml.value) -> i64
    %tagged = "oml.tag_int"(%raw) : (i64) -> !oml.value
    // CHECK: oml.c_call_gc
    %res = "oml.c_call_gc"(%ds, %c_fn, %tagged) : (!oml.domain_state, !oml.c_ptr, !oml.value) -> !oml.value
    return %res : !oml.value
  }
}
