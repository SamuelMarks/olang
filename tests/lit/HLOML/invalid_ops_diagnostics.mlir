// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- invalid_ops_diagnostics.mlir - Negative HLOML verifier IR ----===//
// SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
// RUN: %olang_opt --verify-diagnostics %s | %FileCheck %s
// CHECK: verified 3 diagnostic chunk(s)

module {
  func.func @bad_arity(%x: !hloml.int) -> !hloml.int {
    // expected-error: int_add requires two operands
    %r = "hloml.int_add"(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }
}

// -----

module {
  func.func @bad_operand_type(%f: !hloml.float) -> !hloml.int {
    // expected-error: int_add expects !hloml.int operands
    %r = "hloml.int_add"(%f, %f) : (!hloml.float, !hloml.float) -> !hloml.int
    return %r : !hloml.int
  }
}

// -----

module {
  func.func @unregistered_hloml_op(%x: !hloml.int) -> !hloml.int {
    // expected-error: unknown operation in hloml dialect
    %r = "hloml.nonexistent_op"(%x) : (!hloml.int) -> !hloml.int
    return %r : !hloml.int
  }
}
