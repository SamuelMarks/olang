// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- closures_exceptions_and_atomic_fields.mlir - OML 5.5 ops IR ---===//
// SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @oml_closures_traps_and_atomic_fields
  func.func @oml_closures_traps_and_atomic_fields(
      %ds: !oml.domain_state,
      %hdr: !oml.header,
      %code: !oml.c_ptr,
      %rec: !oml.value,
      %idx: i64,
      %delta: !oml.value) -> !oml.value {
    // CHECK: oml.const_block_global
    %glob = "oml.const_block_global"() {sym_name = "olang_const_0"} : () -> !oml.value
    // CHECK: oml.alloc_closure
    %cl = "oml.alloc_closure"(%ds, %hdr, %code, %idx, %glob)
      : (!oml.domain_state, !oml.header, !oml.c_ptr, i64, !oml.value) -> !oml.value
    // CHECK: oml.infix_offset
    %inf = "oml.infix_offset"(%cl, %idx) : (!oml.value, i64) -> !oml.value
    // CHECK: oml.apply_closure
    %app = "oml.apply_closure"(%ds, %inf, %rec) : (!oml.domain_state, !oml.value, !oml.value) -> !oml.value
    // CHECK: oml.direct_call
    %dir = "oml.direct_call"(%ds, %app) {callee = @known_fn} : (!oml.domain_state, !oml.value) -> !oml.value
    // CHECK: oml.lookup_method_cached
    %mfn = "oml.lookup_method_cached"(%dir, %idx, %idx) : (!oml.value, i64, i64) -> !oml.value

    // CHECK: oml.atomic_field_load_acq
    %fl = "oml.atomic_field_load_acq"(%rec, %idx) : (!oml.value, i64) -> !oml.value
    // CHECK: oml.atomic_field_store_rel
    "oml.atomic_field_store_rel"(%ds, %rec, %idx, %fl) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    // CHECK: oml.atomic_field_xchg_seqcst
    %fx = "oml.atomic_field_xchg_seqcst"(%ds, %rec, %idx, %mfn)
      : (!oml.domain_state, !oml.value, i64, !oml.value) -> !oml.value
    // CHECK: oml.atomic_field_cas_seqcst
    %fcas = "oml.atomic_field_cas_seqcst"(%ds, %rec, %idx, %fx, %fl)
      : (!oml.domain_state, !oml.value, i64, !oml.value, !oml.value) -> i1
    // CHECK: oml.atomic_field_faa_seqcst
    %ffaa = "oml.atomic_field_faa_seqcst"(%rec, %idx, %delta)
      : (!oml.value, i64, !oml.value) -> !oml.value

    // CHECK: oml.push_exn_trap
    %tok = "oml.push_exn_trap"(%ds) : (!oml.domain_state) -> i64
    // CHECK: oml.frametable_anchor
    "oml.frametable_anchor"(%ffaa, %mfn) : (!oml.value, !oml.value) -> ()
    // CHECK: oml.pop_exn_trap
    "oml.pop_exn_trap"(%ds, %tok) : (!oml.domain_state, i64) -> ()
    return %ffaa : !oml.value
  }

  // CHECK-LABEL: func.func @oml_raise_helper
  func.func @oml_raise_helper(%ds: !oml.domain_state, %exn: !oml.value) -> !oml.value {
    // CHECK: oml.raise_value
    %unr = "oml.raise_value"(%ds, %exn) : (!oml.domain_state, !oml.value) -> !oml.value
    return %unr : !oml.value
  }
}
