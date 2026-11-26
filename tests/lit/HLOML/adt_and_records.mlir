// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- adt_and_records.mlir - HLOML ADT and record construction IR --===//
// SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @adt_and_record_ops
  func.func @adt_and_record_ops(%tag: !hloml.int, %idx: !hloml.int, %payload: !hloml.float) -> !hloml.int {
    // CHECK: hloml.construct_adt
    %variant = "hloml.construct_adt"(%tag, %payload) : (!hloml.int, !hloml.float) -> !hloml.adt
    // CHECK: hloml.read_tag
    %disc = "hloml.read_tag"(%variant) : (!hloml.adt) -> !hloml.int
    // CHECK: hloml.construct_record
    %rec = "hloml.construct_record"(%disc, %idx) : (!hloml.int, !hloml.int) -> !hloml.record
    // CHECK: hloml.project_field
    %f0 = "hloml.project_field"(%rec, %idx) : (!hloml.record, !hloml.int) -> !hloml.int
    // CHECK: hloml.mutate_field
    %u = "hloml.mutate_field"(%rec, %idx, %f0) : (!hloml.record, !hloml.int, !hloml.int) -> !hloml.unit
    return %f0 : !hloml.int
  }
}
