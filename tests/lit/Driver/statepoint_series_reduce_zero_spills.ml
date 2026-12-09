(** Clean-room LIT verification that `series_reduce` (`01_int63_scalar_collatz_crc`) lowers at `-O3`
    under statepoint GC (`gc "statepoint-example"` on `__entry`, `"gc-leaf-function"` on pure scalar
    `series_reduce`) to a pure register loop with zero `alloca`s, zero `volatile` spills, zero
    `memset`s, and zero `local_roots` linked-list writes. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang -O3 -nostdlib -emit-llvm %s -o %t.ll && %FileCheck %s < %t.ll
*)

(* CHECK-LABEL: define noundef ptr addrspace(1) @Statepoint_series_reduce_zero_spills__entry(
   CHECK-SAME: gc "statepoint-example"
   CHECK-LABEL: define {{(tailcc |ghccc )?}}nonnull ptr addrspace(1) @Statepoint_series_reduce_zero_spills__series_reduce(
   CHECK-SAME: #[[LEAF_ATTR:[0-9]+]]{{( comdat)?}} {
   CHECK-NOT: alloca
   CHECK-NOT: volatile
   CHECK-NOT: llvm.memset
   CHECK-NOT: local_roots
   CHECK: phi i64
   CHECK-NOT: alloca
   CHECK-NOT: volatile
   CHECK: ret ptr addrspace(1)
   CHECK: attributes #[[LEAF_ATTR]] = { {{.*}}"gc-leaf-function"{{.*}} }
*)
let rec series_reduce (n : int) (acc : int) : int =
  if n = 0 then acc
  else
    let next =
      (acc
      + (n * 2654435761)
      + (n * 40503)
      + (n * 65537)
      + (n * 1315423911))
      land 0x3fff_ffff_ffff_ffff
    in
    (series_reduce [@tailcall]) (n - 1) next

let result = series_reduce 1000 0x5a5a5a5a
