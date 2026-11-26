// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- invalid_oml_diagnostics.mlir - Negative OML verifier IR ------===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt --verify-diagnostics %s | %FileCheck %s
// CHECK: verified 3 diagnostic chunk(s)

module {
  func.func @bad_alloc_small_arity(%ds: !oml.domain_state) -> !oml.value {
    // expected-error: alloc_small requires domain_state and header
    %blk = "oml.alloc_small"(%ds) : (!oml.domain_state) -> !oml.value
    return %blk : !oml.value
  }
}

// -----

module {
  func.func @bad_caml_modify_types(%v: !oml.value, %idx: i64) {
    // expected-error: caml_modify first operand must be !oml.domain_state
    "oml.caml_modify"(%v, %v, %idx, %v) : (!oml.value, !oml.value, i64, !oml.value) -> ()
    return
  }
}

// -----

module {
  func.func @unknown_oml_op(%v: !oml.value) -> !oml.value {
    // expected-error: unregistered operation in oml dialect
    %r = "oml.nonexistent_barrier"(%v) : (!oml.value) -> !oml.value
    return %r : !oml.value
  }
}
