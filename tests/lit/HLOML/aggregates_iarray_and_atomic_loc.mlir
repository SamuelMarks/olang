// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- aggregates_iarray_and_atomic_loc.mlir - HLOML 5.4/5.5 ops IR --===//
// SPEC: specs/07-domains-atomics-and-memory-model.md#atomic-record-fields
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @hloml_extended_ops
  func.func @hloml_extended_ops(
      %raw8: i8,
      %raw32: i32,
      %raw64: i64,
      %i: !hloml.int,
      %f: !hloml.float,
      %rec: !hloml.record,
      %cl: !hloml.closure) -> !hloml.int {
    // CHECK: hloml.const_char
    %ch = "hloml.const_char"(%raw8) : (i8) -> !hloml.char
    // CHECK: hloml.int_neg
    %in = "hloml.int_neg"(%i) : (!hloml.int) -> !hloml.int
    // CHECK: hloml.int_and
    %ia = "hloml.int_and"(%in, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_or
    %io = "hloml.int_or"(%ia, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_xor
    %ix = "hloml.int_xor"(%io, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_shl
    %isl = "hloml.int_shl"(%ix, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_lshr
    %ilsr = "hloml.int_lshr"(%isl, %i) : (!hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.int_ashr
    %iasr = "hloml.int_ashr"(%ilsr, %i) : (!hloml.int, !hloml.int) -> !hloml.int

    // CHECK: hloml.float_sub
    %fs = "hloml.float_sub"(%f, %f) : (!hloml.float, !hloml.float) -> !hloml.float
    // CHECK: hloml.float_div
    %fd = "hloml.float_div"(%fs, %f) : (!hloml.float, !hloml.float) -> !hloml.float
    // CHECK: hloml.float_neg
    %fn = "hloml.float_neg"(%fd) : (!hloml.float) -> !hloml.float

    // CHECK: hloml.box_int32
    %b32 = "hloml.box_int32"(%raw32) : (i32) -> !hloml.int32
    // CHECK: hloml.box_int64
    %b64 = "hloml.box_int64"(%raw64) : (i64) -> !hloml.int64
    // CHECK: hloml.box_nativeint
    %bn = "hloml.box_nativeint"(%raw64) : (i64) -> !hloml.nativeint

    // CHECK: hloml.box_val
    %tv0 = "hloml.box_val"(%iasr) : (!hloml.int) -> !hloml.val
    %tv1 = "hloml.box_val"(%b32) : (!hloml.int32) -> !hloml.val
    %tv2 = "hloml.box_val"(%b64) : (!hloml.int64) -> !hloml.val
    %tv3 = "hloml.box_val"(%bn) : (!hloml.nativeint) -> !hloml.val
    // CHECK: hloml.construct_tuple
    %tup = "hloml.construct_tuple"(%tv0, %tv1, %tv2, %tv3)
      : (!hloml.val, !hloml.val, !hloml.val, !hloml.val) -> !hloml.tuple
    // CHECK: hloml.construct_array
    %arr = "hloml.construct_array"(%iasr, %i) : (!hloml.int, !hloml.int) -> !hloml.array
    // CHECK: hloml.construct_iarray
    %iarr = "hloml.construct_iarray"(%tup) : (!hloml.tuple) -> !hloml.iarray
    // CHECK: hloml.construct_float_array
    %farr = "hloml.construct_float_array"(%fn, %f) : (!hloml.float, !hloml.float) -> !hloml.float_array

    // CHECK: hloml.array_len
    %alen = "hloml.array_len"(%iarr) : (!hloml.iarray) -> !hloml.int
    // CHECK: hloml.array_get
    %aget = "hloml.array_get"(%arr, %alen) : (!hloml.array, !hloml.int) -> !hloml.int
    // CHECK: hloml.array_set
    %u0 = "hloml.array_set"(%farr, %i, %fn) : (!hloml.float_array, !hloml.int, !hloml.float) -> !hloml.unit
    %ru0 = "hloml.box_val"(%aget) : (!hloml.int) -> !hloml.val
    %ru1 = "hloml.box_val"(%u0) : (!hloml.unit) -> !hloml.val
    // CHECK: hloml.record_with_update
    %rec2 = "hloml.record_with_update"(%rec, %ru0, %ru1)
      : (!hloml.record, !hloml.val, !hloml.val) -> !hloml.record

    // CHECK: hloml.atomic_field_loc
    %loc = "hloml.atomic_field_loc"(%rec2, %i) : (!hloml.record, !hloml.int) -> !hloml.atomic_loc
    // CHECK: hloml.atomic_loc_get
    %lcur = "hloml.atomic_loc_get"(%loc) : (!hloml.atomic_loc) -> !hloml.int
    // CHECK: hloml.atomic_loc_set
    %u1 = "hloml.atomic_loc_set"(%loc, %lcur) : (!hloml.atomic_loc, !hloml.int) -> !hloml.unit
    // CHECK: hloml.atomic_loc_exchange
    %lold = "hloml.atomic_loc_exchange"(%loc, %aget) : (!hloml.atomic_loc, !hloml.int) -> !hloml.int
    // CHECK: hloml.atomic_loc_cas
    %lok = "hloml.atomic_loc_cas"(%loc, %lold, %lcur)
      : (!hloml.atomic_loc, !hloml.int, !hloml.int) -> !hloml.bool
    // CHECK: hloml.atomic_loc_faa
    %lprev = "hloml.atomic_loc_faa"(%loc, %i) : (!hloml.atomic_loc, !hloml.int) -> !hloml.int

    // CHECK: hloml.switch_int
    %sw_b = "hloml.switch_int"(%lok) {cases = array<i64: 0, 1>} : (!hloml.bool) -> i64
    // CHECK: hloml.switch_int
    %sw_c = "hloml.switch_int"(%ch) {cases = array<i64: 65, 66>} : (!hloml.char) -> i64
    // CHECK: hloml.try_region
    %tried = "hloml.try_region"(%cl, %cl) : (!hloml.closure, !hloml.closure) -> !hloml.int
    %ev0 = "hloml.box_val"(%tried) : (!hloml.int) -> !hloml.val
    %ev1 = "hloml.box_val"(%lprev) : (!hloml.int) -> !hloml.val
    %ev2 = "hloml.box_val"(%u1) : (!hloml.unit) -> !hloml.val
    // CHECK: hloml.unbox_val
    %unb = "hloml.unbox_val"(%ev0) : (!hloml.val) -> !hloml.int
    %ev3 = "hloml.box_val"(%unb) : (!hloml.int) -> !hloml.val
    %ev4 = "hloml.box_val"(%sw_b) : (i64) -> !hloml.val
    %ev5 = "hloml.box_val"(%sw_c) : (i64) -> !hloml.val
    // CHECK: hloml.external_call
    %ext = "hloml.external_call"(%ev3, %ev1, %ev2, %ev4, %ev5) {noalloc = true, primitive = "caml_demo"}
      : (!hloml.val, !hloml.val, !hloml.val, !hloml.val, !hloml.val) -> !hloml.int
    return %ext : !hloml.int
  }
}
