// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- modules_and_functors.mlir - HLOML modules and functors IR ----===//
// SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
// RUN: %olang_opt %s | %FileCheck %s

module {
  // CHECK-LABEL: func.func @module_and_functor_ops
  func.func @module_and_functor_ops(%fn_mod: !hloml.module, %slot: !hloml.int, %v: !hloml.int) -> !hloml.int {
    // CHECK: hloml.pack_module
    %arg_mod = "hloml.pack_module"(%v) : (!hloml.int) -> !hloml.module
    // CHECK: hloml.apply_functor
    %res_mod = "hloml.apply_functor"(%fn_mod, %arg_mod) : (!hloml.module, !hloml.module) -> !hloml.module
    // CHECK: hloml.unpack_module
    %proj = "hloml.unpack_module"(%res_mod, %slot) : (!hloml.module, !hloml.int) -> !hloml.int
    return %proj : !hloml.int
  }
}
