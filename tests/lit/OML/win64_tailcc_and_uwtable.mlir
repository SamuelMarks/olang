// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- win64_tailcc_and_uwtable.mlir - Win64 tailcc, static alloca & uwtable ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#windows-msvc-pe-coff-and-win64-arm64-abi-invariants
// RUN: %olang_opt --convert-oml-to-llvm-statepoints %s | %FileCheck %s --check-prefix=SP
// RUN: %olang_opt --convert-oml-to-llvm %s | %FileCheck %s --check-prefix=SH

// SP: llvm.func tailcc @Ext__peer(!llvm.ptr, !llvm.ptr<1>, !llvm.ptr<1>) -> !llvm.ptr<1>
// SH: llvm.func tailcc @Ext__peer(!llvm.ptr, i64, i64) -> i64

module {
  // SP-LABEL: llvm.func internal tailcc @ping_2(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {passthrough = ["gc-leaf-function"], uwtable_kind = #llvm.uwtableKind<sync>}
  // SH-LABEL: llvm.func internal tailcc @ping_2(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64) -> i64 attributes {uwtable_kind = #llvm.uwtableKind<sync>}
  func.func private @ping_2(%ds: !oml.domain_state, %n: !oml.value, %acc: !oml.value) -> !oml.value {
    // SP: llvm.mlir.constant(3 : i64) : i64
    // SP-NEXT: llvm.alloca {{.*}} x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // SP: llvm.mlir.constant(2816 : i64) : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %hdr = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %sblk = "oml.alloc_stack_block"(%hdr) : (!oml.header) -> !oml.value
    "oml.store_init"(%sblk, %c0, %acc) : (!oml.value, i64, !oml.value) -> ()
    %loaded = "oml.load_field"(%sblk, %c0) : (!oml.value, i64) -> !oml.value
    %nu = "oml.untag_int"(%n) : (!oml.value) -> i64
    %done = llvm.icmp "sle" %nu, %c0 : i64
    cf.cond_br %done, ^exit, ^step
  ^step:
    %n1u = llvm.sub %nu, %c1 : i64
    %n1 = "oml.tag_int"(%n1u) : (i64) -> !oml.value
    // SP: llvm.call tailcc tail @pong_7(
    // SH: llvm.call tailcc tail @pong_7(
    %r = "oml.direct_call"(%ds, %n1, %loaded, %loaded, %loaded, %loaded, %loaded, %loaded) {callee = @pong_7} : (!oml.domain_state, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value, !oml.value) -> !oml.value
    return %r : !oml.value
  ^exit:
    return %loaded : !oml.value
  }

  // SP-LABEL: llvm.func internal tailcc @pong_7(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>, %arg4: !llvm.ptr<1>, %arg5: !llvm.ptr<1>, %arg6: !llvm.ptr<1>, %arg7: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {passthrough = ["gc-leaf-function"], uwtable_kind = #llvm.uwtableKind<sync>}
  // SH-LABEL: llvm.func internal tailcc @pong_7(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64, %arg3: i64, %arg4: i64, %arg5: i64, %arg6: i64, %arg7: i64) -> i64 attributes {uwtable_kind = #llvm.uwtableKind<sync>}
  func.func private @pong_7(%ds: !oml.domain_state, %n: !oml.value, %a1: !oml.value, %a2: !oml.value, %a3: !oml.value, %a4: !oml.value, %a5: !oml.value, %a6: !oml.value) -> !oml.value {
    // SP: llvm.call tailcc tail @ping_2(
    // SH: llvm.call tailcc tail @ping_2(
    %r = "oml.direct_call"(%ds, %n, %a6) {callee = @ping_2} : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  // SP-LABEL: llvm.func tailcc @Msvc__cross_entry(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {garbageCollector = "statepoint-example", uwtable_kind = #llvm.uwtableKind<sync>}
  // SH-LABEL: llvm.func tailcc @Msvc__cross_entry(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64) -> i64 attributes {uwtable_kind = #llvm.uwtableKind<sync>}
  func.func @Msvc__cross_entry(%ds: !oml.domain_state, %x: !oml.value, %y: !oml.value) -> !oml.value {
    // SP: llvm.call tailcc tail @Ext__peer(
    // SH: llvm.call tailcc musttail @Ext__peer(
    %r = "oml.direct_call"(%ds, %x, %y) {callee = @Ext__peer} : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    return %r : !oml.value
  }

  // SP-LABEL: llvm.func @Msvc__entry(%arg0: !llvm.ptr) -> !llvm.ptr<1> attributes {passthrough = ["gc-leaf-function"], uwtable_kind = #llvm.uwtableKind<sync>}
  // SH-LABEL: llvm.func @Msvc__entry(%arg0: !llvm.ptr) -> i64 attributes {uwtable_kind = #llvm.uwtableKind<sync>}
  func.func @Msvc__entry(%ds: !oml.domain_state) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c247 = arith.constant 247 : i64
    %hdr = "oml.make_header"(%c2, %c247) : (i64, i64) -> !oml.header
    %code = "builtin.unrealized_conversion_cast"(%c0) {sym_name = "ping_2"} : (i64) -> !oml.c_ptr
    %cl = "oml.alloc_closure"(%ds, %hdr, %code, %c2) : (!oml.domain_state, !oml.header, !oml.c_ptr, i64) -> !oml.value
    return %cl : !oml.value
  }
  // SP: llvm.func internal @__olang_cshim_ping_2(%arg0: !llvm.ptr, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>) -> !llvm.ptr<1> attributes {passthrough = ["gc-leaf-function"], uwtable_kind = #llvm.uwtableKind<sync>}
  // SP: llvm.call tailcc tail @ping_2(%arg0, %arg2, %arg3)
  // SH: llvm.func internal @__olang_cshim_ping_2(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64, %arg3: i64) -> i64 attributes {uwtable_kind = #llvm.uwtableKind<sync>}
  // SH: llvm.call tailcc tail @ping_2(%arg0, %arg2, %arg3)
}
