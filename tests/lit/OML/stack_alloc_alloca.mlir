// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- stack_alloc_alloca.mlir - Entry-frame stack block lowering ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt --oml-opt %s | %FileCheck %s --check-prefix=OML
// RUN: %olang_opt --oml-opt %s | %olang_opt --convert-oml-to-llvm-statepoints - | %FileCheck %s --check-prefix=LLVM

module {
  // OML-LABEL: func.func @leaf_stack_tuple_and_adt(
  // OML-NOT: oml.alloc_small
  // OML: oml.alloc_stack_block
  // OML: oml.alloc_stack_block
  // LLVM-LABEL: llvm.func @leaf_stack_tuple_and_adt(
  // LLVM-SAME: gc-leaf-function
  // LLVM-NOT: @olang_rt_call_gc
  // LLVM: llvm.mlir.constant(3 : i64)
  // LLVM: llvm.alloca {{.*}} x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
  // LLVM: llvm.mlir.constant(2 : i64)
  // LLVM: llvm.alloca {{.*}} x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
  // LLVM: llvm.mlir.constant(2816 : i64)
  // LLVM: llvm.mlir.constant(1794 : i64)
  func.func @leaf_stack_tuple_and_adt(%ds: !oml.domain_state, %x: !oml.value, %y: !oml.value, %sel: i64) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %hdr_tup = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %tup = "oml.alloc_stack_block"(%hdr_tup) : (!oml.header) -> !oml.value
    "oml.store_init"(%tup, %c0, %x) : (!oml.value, i64, !oml.value) -> ()
    "oml.store_init"(%tup, %c1, %y) : (!oml.value, i64, !oml.value) -> ()
    %picked = "oml.load_field"(%tup, %sel) : (!oml.value, i64) -> !oml.value
    %hdr_adt = "oml.make_header"(%c1, %c2) : (i64, i64) -> !oml.header
    %adt = "oml.alloc_stack_block"(%hdr_adt) : (!oml.header) -> !oml.value
    "oml.store_init"(%adt, %c0, %picked) : (!oml.value, i64, !oml.value) -> ()
    %ht = "oml.header_tag"(%adt) : (!oml.value) -> i64
    %pu = "oml.untag_int"(%picked) : (!oml.value) -> i64
    %sum = llvm.add %pu, %ht : i64
    %out = "oml.tag_int"(%sum) : (i64) -> !oml.value
    return %out : !oml.value
  }

  // LLVM-LABEL: llvm.func @loop_hoisted_stack_alloca(
  // LLVM-SAME: gc-leaf-function
  // LLVM-NOT: @olang_rt_call_gc
  // LLVM: llvm.alloca {{.*}} x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
  // LLVM: ^bb1(
  // LLVM-NOT: llvm.alloca
  // LLVM: llvm.return
  func.func @loop_hoisted_stack_alloca(%n: i64, %sel: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    cf.br ^hdr(%c0, %c0 : i64, i64)

  ^hdr(%i: i64, %acc: i64):
    %lt = llvm.icmp "slt" %i, %n : i64
    cf.cond_br %lt, ^body, ^exit

  ^body:
    %ti = "oml.tag_int"(%i) : (i64) -> !oml.value
    %ta = "oml.tag_int"(%acc) : (i64) -> !oml.value
    %hdr = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %tup = "oml.alloc_stack_block"(%hdr) : (!oml.header) -> !oml.value
    "oml.store_init"(%tup, %c0, %ti) : (!oml.value, i64, !oml.value) -> ()
    "oml.store_init"(%tup, %c1, %ta) : (!oml.value, i64, !oml.value) -> ()
    %picked = "oml.load_field"(%tup, %sel) : (!oml.value, i64) -> !oml.value
    %pu = "oml.untag_int"(%picked) : (!oml.value) -> i64
    %sum = llvm.add %acc, %pu : i64
    %next = llvm.add %i, %c1 : i64
    cf.br ^hdr(%next, %sum : i64, i64)

  ^exit:
    return %acc : i64
  }
}
