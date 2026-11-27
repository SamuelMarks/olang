// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- invalid_closures_and_traps_diagnostics.mlir - Negative OML IR -===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt --verify-diagnostics %s | %FileCheck %s
// CHECK: verified 3 diagnostic chunk(s)

module {
  func.func @bad_alloc_closure_types(%ds: !oml.domain_state, %v: !oml.value, %i: i64) -> !oml.value {
    // expected-error: alloc_closure second operand must be !oml.header
    %cl = "oml.alloc_closure"(%ds, %v, %v, %i) : (!oml.domain_state, !oml.value, !oml.value, i64) -> !oml.value
    return %cl : !oml.value
  }
}

// -----

module {
  func.func @bad_push_trap_operand(%v: !oml.value) -> i64 {
    // expected-error: push_exn_trap requires !oml.domain_state
    %tok = "oml.push_exn_trap"(%v) : (!oml.value) -> i64
    return %tok : i64
  }
}

// -----

module {
  func.func @bad_frametable_root_type(%raw: i64) {
    // expected-error: frametable_anchor only accepts !oml.value roots
    "oml.frametable_anchor"(%raw) : (i64) -> ()
    return
  }
}
