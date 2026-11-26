// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- domains_and_atomics.mlir - HLOML multicore and atomics IR ----===//
// SPEC: specs/07-domains-atomics-and-memory-model.md#atomics-and-memory-model
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @domains_atomics_and_dls
  func.func @domains_atomics_and_dls(%entry: !hloml.closure, %key: !hloml.dls_key, %v: !hloml.int) -> !hloml.int {
    // CHECK: hloml.atomic_make
    %cell = "hloml.atomic_make"(%v) : (!hloml.int) -> !hloml.atomic
    // CHECK: hloml.atomic_set
    %u0 = "hloml.atomic_set"(%cell, %v) : (!hloml.atomic, !hloml.int) -> !hloml.unit
    // CHECK: hloml.atomic_get
    %cur = "hloml.atomic_get"(%cell) : (!hloml.atomic) -> !hloml.int
    // CHECK: hloml.atomic_exchange
    %old = "hloml.atomic_exchange"(%cell, %cur) : (!hloml.atomic, !hloml.int) -> !hloml.int
    // CHECK: hloml.atomic_cas
    %ok = "hloml.atomic_cas"(%cell, %old, %v) : (!hloml.atomic, !hloml.int, !hloml.int) -> !hloml.bool
    // CHECK: hloml.atomic_fetch_add
    %prev = "hloml.atomic_fetch_add"(%cell, %v) : (!hloml.atomic, !hloml.int) -> !hloml.int
    // CHECK: hloml.dls_set
    %u1 = "hloml.dls_set"(%key, %prev) : (!hloml.dls_key, !hloml.int) -> !hloml.unit
    // CHECK: hloml.dls_get
    %dv = "hloml.dls_get"(%key) : (!hloml.dls_key) -> !hloml.int
    // CHECK: hloml.domain_spawn
    %dom = "hloml.domain_spawn"(%entry) : (!hloml.closure) -> !hloml.domain
    // CHECK: hloml.domain_join
    %joined = "hloml.domain_join"(%dom) : (!hloml.domain) -> !hloml.int
    %sum = "hloml.int_add"(%dv, %joined) : (!hloml.int, !hloml.int) -> !hloml.int
    return %sum : !hloml.int
  }
}
