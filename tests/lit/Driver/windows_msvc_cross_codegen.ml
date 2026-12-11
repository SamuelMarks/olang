(** Cross-target Windows MSVC (`x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`) `-emit-llvm`, `-S`, and `-c` COFF driver verification. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#windows-msvc-pe-coff-and-win64-arm64-abi-invariants
   RUN: %olang -nostdlib --target x86_64-pc-windows-msvc -O3 -march=x86-64-v3 -g -emit-llvm %s -o %t.x64.ll && %FileCheck %s --check-prefix=X64-LL --input-file=%t.x64.ll
   RUN: %olang -nostdlib --target x86_64-pc-windows-msvc -O3 -march=x86-64-v3 -S %s -o %t.x64.asm && %FileCheck %s --check-prefix=X64-ASM --input-file=%t.x64.asm
   RUN: %olang -nostdlib --target aarch64-pc-windows-msvc -O2 -march=arm64-neon-lse -gcodeview -emit-llvm %s -o %t.arm64.ll && %FileCheck %s --check-prefix=ARM64-LL --input-file=%t.arm64.ll
   RUN: %olang -nostdlib --target aarch64-pc-windows-msvc -O2 -S %s -o %t.arm64.asm && %FileCheck %s --check-prefix=ARM64-ASM --input-file=%t.arm64.asm
   RUN: rm -rf %t_dir && mkdir -p %t_dir && cat %s > %t_dir/windows_msvc_cross_codegen.ml
   RUN: %olang -nostdlib --target x86_64-pc-windows-msvc -O2 -g -c %t_dir/windows_msvc_cross_codegen.ml -o %t_dir/x64.obj
   RUN: %olang -nostdlib --target aarch64-pc-windows-msvc -O2 -g -c %t_dir/windows_msvc_cross_codegen.ml -o %t_dir/arm64.obj
   RUN: %olang -nostdlib --target x86_64-pc-windows-msvc -O3 -flto=thin -c %t_dir/windows_msvc_cross_codegen.ml -o %t_dir/x64.lto.obj
*)

(* X64-LL: target triple = "x86_64-pc-windows-msvc"
   X64-LL-DAG: $Windows_msvc_cross_codegen__step7 = comdat nodeduplicate
   X64-LL-DAG: !"CodeView", i32 1
   X64-LL-DAG: !"CodeViewGHash", i32 1
   X64-LL-NOT: Dwarf Version

   X64-ASM-DAG: .def Windows_msvc_cross_codegen__step7;
   X64-ASM-DAG: .section .text,"xr",one_only,Windows_msvc_cross_codegen__step7
   X64-ASM-DAG: .seh_proc Windows_msvc_cross_codegen__entry

   ARM64-LL: target triple = "aarch64-pc-windows-msvc"
   ARM64-LL-DAG: $Windows_msvc_cross_codegen__step7 = comdat nodeduplicate
   ARM64-LL-DAG: !"CodeViewGHash", i32 1

   ARM64-ASM-DAG: .def Windows_msvc_cross_codegen__step7;
   ARM64-ASM-DAG: .seh_proc Windows_msvc_cross_codegen__entry
*)

(** Seven-parameter exported helper exercising Win64 register calling convention, COMDATs, and SEH unwind emission. *)
let step7 (a : int) (b : int) (c : int) (d : int) (e : int) (f : int) (g : int) : int =
  a

(** Module root evaluation anchor invoking [step7]. *)
let exported_result : int = step7 42 1 2 3 4 5 6
