(** Clean-room conformance suite: hexadecimal float literals, subnormals, and FMA. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#numeric-char-and-string-literals
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let max_finite = 0x1.ffff_ffff_ffff_fp+1023 in
  let min_subnormal = 0x0.0000_0000_0000_1p-1022 in
  let exact_fma = Float.fma 0x1.0p+20 0x1.0p+20 (-0x1.0p+40) in
  assert (max_finite = Float.max_float);
  assert (min_subnormal > 0.0 && Float.classify_float min_subnormal = FP_subnormal);
  assert (exact_fma = 0.0);
  let angle = 0.5 in
  let pythag = (Float.sin angle *. Float.sin angle) +. (Float.cos angle *. Float.cos angle) in
  assert (Float.abs (pythag -. 1.0) < 1e-12);
  Printf.printf "%.1f %b
" exact_fma (Float.exp 0.0 = 1.0)
