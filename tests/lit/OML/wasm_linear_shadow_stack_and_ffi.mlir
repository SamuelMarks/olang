// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- wasm_linear_shadow_stack_and_ffi.mlir - Wasm OML -> LLVM IR ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#webassembly-uniform-64-bit-value-abi-linear-shadow-stack-gc-and-host-bindings
// RUN: %olang_opt --oml-opt %s | %olang_opt --convert-oml-to-llvm-wasm - | %FileCheck %s

// CHECK-NOT: @olang_frametable_
// CHECK-NOT: statepoint-example
// CHECK-NOT: !llvm.ptr<1>
// CHECK-NOT: volatile

// CHECK: llvm.mlir.global internal constant @__olang_static_clos_0() {{.*}} : !llvm.struct<(i64, ptr, i64)> {
// CHECK:   llvm.mlir.zero : !llvm.struct<(i64, ptr, i64)>
// CHECK: }
// CHECK: llvm.func @host_log(i64) attributes {passthrough = {{\[}}["wasm-import-module", "env"], ["wasm-import-name", "host_log"]{{\]}}}

module {
  // CHECK-LABEL: llvm.func tailcc @Wasm__leaf_add(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64) -> i64 {
  // CHECK-NOT: llvm.alloca
  // CHECK: llvm.return
  func.func @Wasm__leaf_add(%ds: !oml.domain_state, %x: !oml.value, %y: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %xu = "oml.untag_int"(%x) : (!oml.value) -> i64
    %yu = "oml.untag_int"(%y) : (!oml.value) -> i64
    %sum = llvm.add %xu, %yu : i64
    %res = "oml.tag_int"(%sum) : (i64) -> !oml.value
    return %res : !oml.value
  }

  // CHECK-LABEL: llvm.func tailcc @Wasm__alloc_with_root(%arg0: !llvm.ptr, %arg1: i64) -> i64 {
  // CHECK: %[[TOT:.*]] = llvm.mlir.constant(10 : i64) : i64
  // CHECK-NEXT: %[[RB:.*]] = llvm.alloca %[[TOT]] x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
  // CHECK: %[[LR:.*]] = llvm.getelementptr inbounds %arg0[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, i64
  // CHECK-NEXT: %[[PREV:.*]] = llvm.load %[[LR]] : !llvm.ptr -> i64
  // CHECK: llvm.ptrtoint %{{.*}} : !llvm.ptr to i64
  // CHECK: llvm.ptrtoint %[[RB]] : !llvm.ptr to i64
  // CHECK: llvm.call @host_log(%{{.*}}) : (i64) -> ()
  // CHECK: llvm.call @olang_rt_call_gc
  // CHECK: llvm.store %[[PREV]], %[[LR]] : i64, !llvm.ptr
  // CHECK-NEXT: llvm.return
  func.func @Wasm__alloc_with_root(%ds: !oml.domain_state, %live: !oml.value) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c247 = arith.constant 247 : i64
    %log_fn = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "host_log"} : (i64) -> !oml.c_ptr
    %raw_live = "oml.untag_int"(%live) : (!oml.value) -> i64
    %ign = "oml.c_call_noalloc"(%log_fn, %raw_live) {c_ret_void = true, wasm_import_module = "env", wasm_import_name = "host_log"} : (!oml.c_ptr, i64) -> !oml.value
    %clos_hdr = "oml.make_header"(%c2, %c247) : (i64, i64) -> !oml.header
    %leaf_fn = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "Wasm__leaf_add"} : (i64) -> !oml.c_ptr
    %clos = "oml.alloc_closure"(%ds, %clos_hdr, %leaf_fn, %c2) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    %hdr = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %blk = "oml.alloc_small"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    "oml.store_init"(%blk, %c0, %live) : (!oml.value, i64, !oml.value) -> ()
    "oml.store_init"(%blk, %c1, %clos) : (!oml.value, i64, !oml.value) -> ()
    return %blk : !oml.value
  }

  // CHECK-LABEL: llvm.func tailcc @Wasm__even(%arg0: !llvm.ptr, %arg1: i64) -> i64 {
  // CHECK: llvm.call tailcc musttail @Wasm__odd(%arg0, %arg1) : (!llvm.ptr, i64) -> i64
  func.func @Wasm__even(%ds: !oml.domain_state, %n: !oml.value) -> !oml.value {
    %r = "oml.direct_call"(%ds, %n) {callee = @Wasm__odd} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  // CHECK-LABEL: llvm.func tailcc @Wasm__odd(%arg0: !llvm.ptr, %arg1: i64) -> i64 {
  // CHECK: llvm.call tailcc musttail @Wasm__even(%arg0, %arg1) : (!llvm.ptr, i64) -> i64
  func.func @Wasm__odd(%ds: !oml.domain_state, %n: !oml.value) -> !oml.value {
    %r = "oml.direct_call"(%ds, %n) {callee = @Wasm__even} : (!oml.domain_state, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  // CHECK-LABEL: llvm.func @wasm_run(%arg0: i64) -> i64 attributes {passthrough = {{\[}}["wasm-export-name", "wasm_run"]{{\]}}} {
  // CHECK: %[[DS:.*]] = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr
  // CHECK: llvm.call tailcc @Wasm__alloc_with_root(%[[DS]], %{{.*}}) : (!llvm.ptr, i64) -> i64
  func.func @wasm_run(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ds_fn = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "caml_domain_state_ptr"} : (i64) -> !oml.c_ptr
    %ds = "oml.c_call_noalloc"(%ds_fn) {wasm_export_name = "wasm_run"} : (!oml.c_ptr) -> !oml.domain_state
    %tx = "oml.tag_int"(%x) : (i64) -> !oml.value
    %blk = "oml.direct_call"(%ds, %tx) {callee = @Wasm__alloc_with_root} : (!oml.domain_state, !oml.value) -> !oml.value
    %fld = "oml.load_field"(%blk, %c0) : (!oml.value, i64) -> !oml.value
    %out = "oml.untag_int"(%fld) : (!oml.value) -> i64
    return %out : i64
  }
}
