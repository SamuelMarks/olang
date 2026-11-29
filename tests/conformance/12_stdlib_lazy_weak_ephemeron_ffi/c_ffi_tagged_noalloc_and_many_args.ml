(** Clean-room conformance suite: `[@@noalloc]` `Val_long`/`Long_val` and >5-argument C FFI. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* C-STUBS: Inputs/ffi_stubs.c *)

external affine_noalloc : int -> int -> int = "olang_affine_noalloc" [@@noalloc]

external weighted_sum7 :
  int -> int -> int -> int -> int -> int -> int -> int
  = "olang_sum7_bytecode" "olang_sum7_native"
  [@@noalloc]

let () =
  let r1 = affine_noalloc 25 12 in
  let r2 = affine_noalloc (-10) 5 in
  let s7 = weighted_sum7 10 20 30 40 50 60 70 in
  print_endline (Printf.sprintf "r1=%d r2=%d s7=%d" r1 r2 s7)
