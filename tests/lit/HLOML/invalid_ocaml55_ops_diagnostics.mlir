// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- invalid_ocaml55_ops_diagnostics.mlir - Negative HLOML 5.5 IR --===//
// SPEC: specs/07-domains-atomics-and-memory-model.md#atomic-record-fields
// RUN: %olang_opt --verify-diagnostics %s | %FileCheck %s
// CHECK: verified 4 diagnostic chunk(s)

module {
  func.func @bad_float_array_elem(%x: !hloml.int) -> !hloml.float_array {
    // expected-error: construct_float_array expects !hloml.float elements
    %r = "hloml.construct_float_array"(%x) : (!hloml.int) -> !hloml.float_array
    return %r : !hloml.float_array
  }
}

// -----

module {
  func.func @bad_iarray_mutation(%ia: !hloml.iarray, %idx: !hloml.int) -> !hloml.unit {
    // expected-error: array_set forbids immutable !hloml.iarray container
    %u = "hloml.array_set"(%ia, %idx, %idx) : (!hloml.iarray, !hloml.int, !hloml.int) -> !hloml.unit
    return %u : !hloml.unit
  }
}

// -----

module {
  func.func @bad_atomic_loc_operand(%cell: !hloml.atomic) -> !hloml.int {
    // expected-error: atomic_loc_get expects !hloml.atomic_loc
    %v = "hloml.atomic_loc_get"(%cell) : (!hloml.atomic) -> !hloml.int
    return %v : !hloml.int
  }
}

// -----

module {
  func.func @bad_switch_int_scrutinee(%s: !hloml.string) -> i64 {
    // expected-error: switch_int rejects non-immediate !hloml.string
    %idx = "hloml.switch_int"(%s) : (!hloml.string) -> i64
    return %idx : i64
  }
}
