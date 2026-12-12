(** Cross-target `WebAssembly` (`wasm32-wasip1`, `wasm32-wasip1-threads`, `wasm32-wasip2`, `wasm32-unknown-unknown`, and `wasm64-unknown-unknown`) `-emit-llvm-dialect`, `-emit-llvm`, `-S`, and `-c` driver verification. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang -nostdlib --target wasm32-wasip1 -O3 --wasm-relaxed-simd -g -emit-llvm %s -o %t.wasip1.ll && %FileCheck %s --check-prefix=WASIP1-LL --input-file=%t.wasip1.ll
   RUN: %olang -nostdlib --target wasm32-wasip1 -O3 --wasm-relaxed-simd -S %s -o %t.wasip1.s && %FileCheck %s --check-prefix=WASIP1-ASM --input-file=%t.wasip1.s
   RUN: %olang -nostdlib --target wasm32-unknown-unknown --wasm-exec-model=reactor -O2 -emit-llvm-dialect %s -o %t.unknown.mlir && %FileCheck %s --check-prefix=WASM-MLIR --input-file=%t.unknown.mlir
   RUN: %olang -nostdlib --target wasm64-unknown-unknown -O2 -emit-llvm %s -o %t.wasm64.ll && %FileCheck %s --check-prefix=WASM64-LL --input-file=%t.wasm64.ll
   RUN: rm -rf %t_dir && mkdir -p %t_dir && cat %s > %t_dir/wasm_cross_codegen.ml
   RUN: %olang -nostdlib --target wasm32-wasip1 -O2 -g -c %t_dir/wasm_cross_codegen.ml -o %t_dir/wasip1.o
   RUN: %olang -nostdlib --target wasm32-wasip1-threads -O2 -c %t_dir/wasm_cross_codegen.ml -o %t_dir/wasip1_threads.o
   RUN: %olang -nostdlib --target wasm32-wasip2 -O2 -c %t_dir/wasm_cross_codegen.ml -o %t_dir/wasip2.o
   RUN: %olang -nostdlib --target wasm32-unknown-unknown -O3 -flto=thin -c %t_dir/wasm_cross_codegen.ml -o %t_dir/unknown.lto.o
   RUN: %olang -nostdlib --target wasm64-unknown-unknown -O2 -c %t_dir/wasm_cross_codegen.ml -o %t_dir/wasm64.o
*)

(* WASIP1-LL: target triple = "wasm32-wasip1"
   WASIP1-LL-NOT: statepoint-example
   WASIP1-LL-DAG: define {{.*}}@wasm_add63(i64
   WASIP1-LL-DAG: !"Dwarf Version", i32 4

   WASIP1-ASM-DAG: wasm_add63:
   WASIP1-ASM-DAG: .export_name wasm_add63, "wasm_add63"

   WASM-MLIR-NOT: !llvm.ptr<1>
   WASM-MLIR: llvm.func @wasm_add63(

   WASM64-LL: target triple = "wasm64-unknown-unknown"
   WASM64-LL-NOT: statepoint-example
*)

(** Tail-recursive 63-bit accumulator exercising `return_call` and zero-statepoint Wasm lowering. *)
let rec sum_down (n : int) (acc : int) : int =
  if n <= 0 then acc else (sum_down [@tailcall]) (n - 1) (acc + n)

(** Exported `WebAssembly` C-ABI entrypoint synthesizing `@wasm_add63`. *)
let wasm_add63 (a : int) (b : int) : int = sum_down a b [@@wasm_export "wasm_add63"]
