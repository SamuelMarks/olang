(** Clean-room conformance suite: `[@unboxed]` float/boxed-ints and `[@untagged]` int C ABI. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)
(* C-STUBS: Inputs/ffi_unboxed.c *)

external mix_unboxed :
  (float[@unboxed]) ->
  (int32[@unboxed]) ->
  (int64[@unboxed]) ->
  (nativeint[@unboxed]) ->
  (int[@untagged]) ->
  (float[@unboxed])
  = "olang_mix_unboxed_bytecode" "olang_mix_unboxed_native"
  [@@noalloc]

let () =
  let out1 = mix_unboxed 3.25 10l 100L 1000n 7 in
  let out2 = mix_unboxed (-1.5) (-4l) 50L (-20n) 3 in
  print_endline (Printf.sprintf "%.2f %.2f" out1 out2)
