// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- primitives_and_arith.mlir - HLOML scalar and arithmetic IR ---===//
// SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @scalars_and_arith
  func.func @scalars_and_arith(%r_b: i1, %r_i: i64, %r_f: f64) -> !hloml.bool {
    // CHECK: hloml.const_unit
    %u = "hloml.const_unit"() : () -> !hloml.unit
    // CHECK: hloml.const_bool
    %b0 = "hloml.const_bool"(%r_b) : (i1) -> !hloml.bool
    // CHECK: hloml.const_int
    %i0 = "hloml.const_int"(%r_i) : (i64) -> !hloml.int
    // CHECK: hloml.const_float
    %f0 = "hloml.const_float"(%r_f) : (f64) -> !hloml.float
    // CHECK: hloml.const_string
    %s0 = "hloml.const_string"() : () -> !hloml.string
    // CHECK: hloml.int_add
    %sum = "hloml.int_add"(%i0, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_sub
    %dif = "hloml.int_sub"(%sum, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_mul
    %prd = "hloml.int_mul"(%dif, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_div
    %quo = "hloml.int_div"(%prd, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_rem
    %rem = "hloml.int_rem"(%quo, %i0) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.float_add
    %fa = "hloml.float_add"(%f0, %f0) : (!hloml.float, !hloml.float) -> !hloml.float
    // CHECK: hloml.float_mul
    %fm = "hloml.float_mul"(%fa, %f0) : (!hloml.float, !hloml.float) -> !hloml.float
    // CHECK: hloml.cmp
    %eq_i = "hloml.cmp"(%rem, %i0) : (!hloml.int, !hloml.int) -> !hloml.bool
    // CHECK: hloml.cmp
    %eq_f = "hloml.cmp"(%fm, %f0) : (!hloml.float, !hloml.float) -> !hloml.bool
    // CHECK: hloml.cmp
    %eq_s = "hloml.cmp"(%s0, %s0) : (!hloml.string, !hloml.string) -> !hloml.bool
    %eq_u = "hloml.cmp"(%u, %u) : (!hloml.unit, !hloml.unit) -> !hloml.bool
    %eq_b = "hloml.cmp"(%b0, %eq_i) : (!hloml.bool, !hloml.bool) -> !hloml.bool
    %eq_b2 = "hloml.cmp"(%eq_f, %eq_s) : (!hloml.bool, !hloml.bool) -> !hloml.bool
    %res = "hloml.cmp"(%eq_b, %eq_b2) : (!hloml.bool, !hloml.bool) -> !hloml.bool
    %fin = "hloml.cmp"(%res, %eq_u) : (!hloml.bool, !hloml.bool) -> !hloml.bool
    return %fin : !hloml.bool
  }
}
