// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- stack_alloc_escape.mlir - Tuple forwarding & stack promotion --===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt --hloml-stack-alloc %s | %FileCheck %s

module {
  func.func private @sink_adt(!hloml.adt) -> !hloml.unit

  // CHECK-LABEL: func.func @forward_cross_block_tuple(
  // CHECK-NOT: hloml.construct_tuple
  // CHECK-NOT: hloml.stack_construct_tuple
  // CHECK-NOT: hloml.project_field
  // CHECK: hloml.int_add
  func.func @forward_cross_block_tuple(%a: !hloml.int, %b: !hloml.int) -> !hloml.int {
    %pair = "hloml.construct_tuple"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    cf.br ^bb1

  ^bb1:
    %c0_r = arith.constant 0 : i64
    %c0 = "hloml.const_int"(%c0_r) : (i64) -> !hloml.int
    %c1_r = arith.constant 1 : i64
    %c1 = "hloml.const_int"(%c1_r) : (i64) -> !hloml.int
    %x = "hloml.project_field"(%pair, %c0) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %y = "hloml.project_field"(%pair, %c1) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %sum = "hloml.int_add"(%x, %y) : (!hloml.int, !hloml.int) -> !hloml.int
    return %sum : !hloml.int
  }

  // CHECK-LABEL: func.func @promote_non_escaping_tuple_and_adt(
  // CHECK-NOT: "hloml.construct_tuple"
  // CHECK-NOT: "hloml.construct_adt"
  // CHECK: hloml.stack_construct_tuple
  // CHECK: hloml.stack_construct_adt
  func.func @promote_non_escaping_tuple_and_adt(
      %a: !hloml.int,
      %b: !hloml.int,
      %dyn_idx: !hloml.int,
      %dyn_tag: !hloml.int) -> !hloml.int {
    %tup = "hloml.construct_tuple"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %elem = "hloml.project_field"(%tup, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %adt = "hloml.construct_adt"(%dyn_tag, %elem) : (!hloml.int, !hloml.int) -> !hloml.adt
    %tag = "hloml.read_tag"(%adt) : (!hloml.adt) -> !hloml.int
    %out = "hloml.int_add"(%elem, %tag) : (!hloml.int, !hloml.int) -> !hloml.int
    return %out : !hloml.int
  }

  // CHECK-LABEL: func.func @preserve_return_and_call_escapes(
  // CHECK-NOT: hloml.stack_construct_tuple
  // CHECK-NOT: hloml.stack_construct_adt
  // CHECK: "hloml.construct_adt"
  // CHECK: "hloml.construct_tuple"
  func.func @preserve_return_and_call_escapes(%a: !hloml.int, %b: !hloml.int) -> !hloml.tuple {
    %t1_r = arith.constant 1 : i64
    %t1 = "hloml.const_int"(%t1_r) : (i64) -> !hloml.int
    %esc_adt = "hloml.construct_adt"(%t1, %a) : (!hloml.int, !hloml.int) -> !hloml.adt
    %_u = call @sink_adt(%esc_adt) : (!hloml.adt) -> !hloml.unit
    %esc_tup = "hloml.construct_tuple"(%a, %b) : (!hloml.int, !hloml.int) -> !hloml.tuple
    return %esc_tup : !hloml.tuple
  }

  // CHECK-LABEL: func.func @preserve_loop_backedge_tuple(
  // CHECK: "hloml.construct_tuple"
  // CHECK: hloml.stack_construct_tuple
  // CHECK: "hloml.construct_tuple"
  func.func @preserve_loop_backedge_tuple(
      %init: !hloml.int,
      %dyn_idx: !hloml.int,
      %cond: i1) -> !hloml.int {
    %seed = "hloml.construct_tuple"(%init, %init) : (!hloml.int, !hloml.int) -> !hloml.tuple
    cf.br ^bb1(%seed : !hloml.tuple)

  ^bb1(%cur: !hloml.tuple):
    %carried_elem = "hloml.project_field"(%cur, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %local_tup = "hloml.construct_tuple"(%carried_elem, %init) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %local_elem = "hloml.project_field"(%local_tup, %dyn_idx) : (!hloml.tuple, !hloml.int) -> !hloml.int
    %next_tup = "hloml.construct_tuple"(%local_elem, %init) : (!hloml.int, !hloml.int) -> !hloml.tuple
    cf.cond_br %cond, ^bb1(%next_tup : !hloml.tuple), ^bb2(%local_elem : !hloml.int)

  ^bb2(%ans: !hloml.int):
    return %ans : !hloml.int
  }
}
