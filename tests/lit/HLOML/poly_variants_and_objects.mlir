// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- poly_variants_and_objects.mlir - HLOML polyvar and object IR -===//
// SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @poly_var_and_objects
  func.func @poly_var_and_objects(%hash: !hloml.int, %arg: !hloml.int) -> !hloml.int {
    // CHECK: hloml.poly_var_make
    %pv = "hloml.poly_var_make"(%hash, %arg) : (!hloml.int, !hloml.int) -> !hloml.poly_var
    // CHECK: hloml.poly_var_hash
    %tag = "hloml.poly_var_hash"(%pv) : (!hloml.poly_var) -> !hloml.int
    // CHECK: hloml.make_object
    %obj = "hloml.make_object"(%tag, %arg) : (!hloml.int, !hloml.int) -> !hloml.object
    // CHECK: hloml.clone_object
    %copy = "hloml.clone_object"(%obj) : (!hloml.object) -> !hloml.object
    // CHECK: hloml.method_lookup
    %mfn = "hloml.method_lookup"(%copy, %hash) : (!hloml.object, !hloml.int) -> !hloml.closure
    // CHECK: hloml.send_method
    %res = "hloml.send_method"(%copy, %hash, %arg) : (!hloml.object, !hloml.int, !hloml.int) -> !hloml.int
    %res2 = "hloml.apply"(%mfn, %res) : (!hloml.closure, !hloml.int) -> !hloml.int
    return %res2 : !hloml.int
  }
}
