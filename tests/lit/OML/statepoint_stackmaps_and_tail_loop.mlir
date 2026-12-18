// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- statepoint_stackmaps_and_tail_loop.mlir - Statepoints & Tail Loop ===//
// SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
// RUN: %olang_opt --convert-oml-to-llvm-statepoints %s | %FileCheck %s

// CHECK: llvm.func @olang_rt_call_gc(!llvm.ptr, i64)
// CHECK: llvm.func @olang_rt_shade_old_if_marking(!llvm.ptr<1>)
// CHECK-NOT: gc-leaf-function

module {
  // CHECK-LABEL: llvm.func @self_tail_loop(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", uwtable_kind = #llvm.uwtableKind<sync>}
  func.func @self_tail_loop(%ds: !oml.domain_state, %boxed: !oml.value, %n: !oml.value) -> !oml.value {
    // CHECK-NOT: llvm.alloca
    // CHECK-NOT: volatile
    // CHECK: llvm.br ^bb1(
    // CHECK: ^bb1({{.*}}: !llvm.ptr<1>, {{.*}}: !llvm.ptr<1>):
    %u = "oml.untag_int"(%n) : (!oml.value) -> i64
    %c0 = arith.constant 0 : i64
    %done = "oml.is_immediate"(%n) : (!oml.value) -> i1
    cf.cond_br %done, ^exit, ^step
  ^step:
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %c1 = arith.constant 1 : i64
    %next_n = "oml.tag_int"(%u) : (i64) -> !oml.value
    // CHECK: llvm.call @olang_rt_shade_old_if_marking
    "oml.caml_modify"(%ds, %boxed, %c0, %next_n) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    // CHECK: llvm.br ^bb1(
    %rec = "oml.direct_call"(%ds, %boxed, %next_n) {callee = @self_tail_loop} : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    return %rec : !oml.value
  ^exit:
    return %boxed : !oml.value
  }
}
