// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- sroa_refs_and_float_loop.mlir - HLOML ref SROA & float loop --===//
// SPEC: specs/08-runtime-representation-and-ffi.md#flat-float-arrays-and-generational-write-barriers
// RUN: %olang_opt --hloml-sroa-refs %s | %FileCheck %s --check-prefix=SROA
// RUN: %olang_opt --hloml-opt %s | %FileCheck %s --check-prefix=OPT
// RUN: %olang_opt --hloml-opt %s | %olang_opt --convert-hloml-to-oml - | %olang_opt --oml-opt - | %FileCheck %s --check-prefix=OML
// RUN: %olang_opt --O2 %s | %FileCheck %s --check-prefix=O2

module {
  // SROA-LABEL: func.func @nbody_inner_float_ref_loop(
  // SROA-NOT: hloml.construct_record
  // SROA-NOT: hloml.project_field
  // SROA-NOT: hloml.mutate_field
  // OPT-LABEL: func.func @nbody_inner_float_ref_loop(
  // OPT-NOT: hloml.construct_record
  // OML-LABEL: func.func @nbody_inner_float_ref_loop(
  // OML-NOT: "oml.make_header"(%c1_i64
  // OML-NOT: oml.box_float
  // OML-NOT: oml.caml_modify
  // O2-LABEL: llvm.func @nbody_inner_float_ref_loop(
  // O2-NOT: llvm.mlir.constant(1277 : i64)
  // O2-NOT: @caml_modify
  // O2: llvm.fmul
  // O2: llvm.fadd
  func.func @nbody_inner_float_ref_loop(
      %pos: !hloml.float_array,
      %vel: !hloml.float_array,
      %n: !hloml.int,
      %dt: !hloml.float) -> !hloml.unit {
    %z_f64 = arith.constant 0.000000e+00 : f64
    %init_f = "hloml.const_float"(%z_f64) : (f64) -> !hloml.float
    %acc_ref = "hloml.construct_record"(%init_f) : (!hloml.float) -> !hloml.record
    cf.br ^bb2(%acc_ref : !hloml.record)

  ^bb1:
    %dead_s = "hloml.const_string"() {value = "dead"} : () -> !hloml.string
    %dead_b = "hloml.box_val"(%dead_s) : (!hloml.string) -> !hloml.val
    %dead_e = "hloml.make_exn"(%dead_b) {exn = "Match_failure"} : (!hloml.val) -> !hloml.adt
    %dead_r = "hloml.raise"(%dead_e) : (!hloml.adt) -> !hloml.val
    %dead_u = "hloml.unbox_val"(%dead_r) : (!hloml.val) -> !hloml.record
    cf.br ^bb2(%dead_u : !hloml.record)

  ^bb2(%r: !hloml.record):
    %c0_raw = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_raw) : (i64) -> !hloml.int
    cf.br ^bb3(%c0 : !hloml.int)

  ^bb3(%i: !hloml.int):
    %cmp = "hloml.cmp"(%i, %n) {predicate = "lt"} : (!hloml.int, !hloml.int) -> !hloml.bool
    %cond = "hloml.switch_int"(%cmp) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i1
    cf.cond_br %cond, ^bb4, ^bb5

  ^bb4:
    %z0_raw = arith.constant 0 : i64
    %z0 = "hloml.const_int"(%z0_raw) : (i64) -> !hloml.int
    %pi = "hloml.array_get"(%pos, %i) : (!hloml.float_array, !hloml.int) -> !hloml.float
    %prod = "hloml.float_mul"(%pi, %dt) : (!hloml.float, !hloml.float) -> !hloml.float
    %cur = "hloml.project_field"(%r, %z0) : (!hloml.record, !hloml.int) -> !hloml.float
    %nxt = "hloml.float_add"(%cur, %prod) : (!hloml.float, !hloml.float) -> !hloml.float
    %u = "hloml.mutate_field"(%r, %z0, %nxt) : (!hloml.record, !hloml.int, !hloml.float) -> !hloml.unit
    %c1_raw = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_raw) : (i64) -> !hloml.int
    %ni = "hloml.int_add"(%i, %c1) : (!hloml.int, !hloml.int) -> !hloml.int
    cf.br ^bb3(%ni : !hloml.int)

  ^bb5:
    %z1_raw = arith.constant 0 : i64
    %z1 = "hloml.const_int"(%z1_raw) : (i64) -> !hloml.int
    %final = "hloml.project_field"(%r, %z1) : (!hloml.record, !hloml.int) -> !hloml.float
    %uset = "hloml.array_set"(%vel, %z1, %final) : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    return %uset : !hloml.unit
  }
}
