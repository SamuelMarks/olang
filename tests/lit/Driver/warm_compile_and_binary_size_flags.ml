(** End-to-end LIT verification of `-O0`, `-O2`, `-O3`, `-g`, and `-flto=thin` native linking and execution. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang -O0 %s -o %t.o0.exe && %t.o0.exe | %FileCheck %s
   RUN: %olang -O2 %s -o %t.o2.exe && %t.o2.exe | %FileCheck %s
   RUN: %olang -O3 %s -o %t.o3.exe && %t.o3.exe | %FileCheck %s
   RUN: %olang -O2 -g %s -o %t.dbg.exe && %t.dbg.exe | %FileCheck %s
   RUN: %olang -O3 -flto=thin %s -o %t.lto.exe && %t.lto.exe | %FileCheck %s
*)

(** Accumulates a tail-recursive triangular sum to exercise scalar lowering, startup linking, and `Stdlib` I/O. *)
let rec tri_sum (n : int) (acc : int) : int =
  if n <= 0 then acc else (tri_sum [@tailcall]) (n - 1) (acc + n)

(* CHECK: 5050
*)
let () =
  print_int (tri_sum 100 0);
  print_newline ()
