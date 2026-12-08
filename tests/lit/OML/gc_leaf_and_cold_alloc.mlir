// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- gc_leaf_and_cold_alloc.mlir - GcLeaf SCC & cold bump alloc ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
// RUN: %olang_opt --oml-opt %s | %olang_opt --convert-oml-to-llvm-statepoints - | %FileCheck %s

module {
  // CHECK-LABEL: llvm.func @checksum_tree(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {passthrough = ["gc-leaf-function"], uwtable_kind = #llvm.uwtableKind<sync>}
  // CHECK-NOT: statepoint-example
  // CHECK-NOT: @olang_rt_call_gc
  func.func @checksum_tree(%ds: !oml.domain_state, %t: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ht = "oml.header_tag"(%t) : (!oml.value) -> i64
    %is_leaf = llvm.icmp "eq" %ht, %c0 : i64
    cf.cond_br %is_leaf, ^leaf, ^node

  ^leaf:
    %v = "oml.load_field"(%t, %c0) : (!oml.value, i64) -> !oml.value
    %vu = "oml.untag_int"(%v) : (!oml.value) -> i64
    %vt = "oml.tag_int"(%vu) : (i64) -> !oml.value
    return %vt : !oml.value

  ^node:
    %l = "oml.load_field"(%t, %c0) : (!oml.value, i64) -> !oml.value
    %m = "oml.load_field"(%t, %c1) : (!oml.value, i64) -> !oml.value
    %r = "oml.load_field"(%t, %c2) : (!oml.value, i64) -> !oml.value
    %cl = "oml.direct_call"(%ds, %l) {callee = @checksum_tree} : (!oml.domain_state, !oml.value) -> !oml.value
    %cr = "oml.direct_call"(%ds, %r) {callee = @checksum_tree} : (!oml.domain_state, !oml.value) -> !oml.value
    %clu = "oml.untag_int"(%cl) : (!oml.value) -> i64
    %mu = "oml.untag_int"(%m) : (!oml.value) -> i64
    %cru = "oml.untag_int"(%cr) : (!oml.value) -> i64
    %s1 = llvm.add %clu, %mu : i64
    %s2 = llvm.sub %s1, %cru : i64
    %out = "oml.tag_int"(%s2) : (i64) -> !oml.value
    return %out : !oml.value
  }

  // CHECK-LABEL: llvm.func @build_leaf_and_check(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", uwtable_kind = #llvm.uwtableKind<sync>}
  // CHECK: llvm.icmp "uge"
  // CHECK: llvm.cond_br {{.*}} weights([2000, 1])
  // CHECK: llvm.call @olang_rt_call_gc(
  // CHECK: llvm.call {{.*}}@checksum_tree(
  func.func @build_leaf_and_check(%ds: !oml.domain_state, %v: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = "oml.make_header"(%c1, %c0) : (i64, i64) -> !oml.header
    %blk = "oml.alloc_small"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    "oml.store_init"(%blk, %c0, %v) : (!oml.value, i64, !oml.value) -> ()
    %sum = "oml.direct_call"(%ds, %blk) {callee = @checksum_tree} : (!oml.domain_state, !oml.value) -> !oml.value
    return %sum : !oml.value
  }
}
