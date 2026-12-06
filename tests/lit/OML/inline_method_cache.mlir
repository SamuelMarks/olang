// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- inline_method_cache.mlir - Lock-free 2-word inline method cache ---===//
// SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
// RUN: %olang_opt --convert-oml-to-llvm %s | %FileCheck %s

module {
  // CHECK: llvm.mlir.global internal @__olang_method_cache_0(dense<[0, 0]> : tensor<2xi64>) {addr_space = 0 : i32} : !llvm.array<2 x i64>
  // CHECK-LABEL: llvm.func @dispatch_cached_method(
  func.func @dispatch_cached_method(
      %ds: !oml.domain_state,
      %obj: !oml.value,
      %tag_hash: i64,
      %slot: i64) -> !oml.value {
    // CHECK: llvm.mlir.addressof @__olang_method_cache_0 : !llvm.ptr
    // CHECK: llvm.icmp "eq" %{{.*}}, %{{.*}} : i64
    // CHECK: llvm.load %{{.*}} : !llvm.ptr -> i64
    // CHECK: llvm.call @olang_rt_lookup_method(
    // CHECK: llvm.call @olang_rt_note_inline_method_cache(
    %mfn = "oml.lookup_method_cached"(%obj, %tag_hash, %slot) : (!oml.value, i64, i64) -> !oml.value
    %res = "oml.apply_closure"(%ds, %mfn, %obj) : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    return %res : !oml.value
  }
}
