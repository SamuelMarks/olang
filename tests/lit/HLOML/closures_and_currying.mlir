// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- closures_and_currying.mlir - HLOML closures and currying IR --===//
// SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @closure_currying
  func.func @closure_currying(%x: !hloml.int, %y: !hloml.int, %z: !hloml.int) -> !hloml.int {
    // CHECK: hloml.make_closure
    %cl = "hloml.make_closure"(%x) : (!hloml.int) -> !hloml.closure
    // CHECK: hloml.make_rec_closures
    %f, %g = "hloml.make_rec_closures"(%y) : (!hloml.int) -> (!hloml.closure, !hloml.closure)
    // CHECK: hloml.apply
    %part = "hloml.apply"(%cl, %x) : (!hloml.closure, !hloml.int) -> !hloml.closure
    // CHECK: hloml.apply
    %exact = "hloml.apply"(%part, %y) : (!hloml.closure, !hloml.int) -> !hloml.int
    // CHECK: hloml.apply
    %over = "hloml.apply"(%f, %exact, %y, %z) : (!hloml.closure, !hloml.int, !hloml.int, !hloml.int) -> !hloml.int
    // CHECK: hloml.make_lazy
    %lz = "hloml.make_lazy"(%g) : (!hloml.closure) -> !hloml.lazy
    // CHECK: hloml.force_lazy
    %forced = "hloml.force_lazy"(%lz) : (!hloml.lazy) -> !hloml.int
    %sum = "hloml.int_add"(%over, %forced) : (!hloml.int, !hloml.int) -> !hloml.int
    return %sum : !hloml.int
  }
}
