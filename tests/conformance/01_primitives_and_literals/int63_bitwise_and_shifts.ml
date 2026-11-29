(** Clean-room conformance suite: 63-bit bitwise logical operations and shifts. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let a = 0b1010_1100_0011 in
  let b = 0b0110_1010_1111 in
  assert ((a land b) lxor (a lxor b) = (a lor b));
  assert (lnot 0 = -1);
  assert (lnot (-1) = 0);
  assert ((1 lsl 62) = Int.min_int);
  assert ((Int.min_int asr 62) = -1);
  assert ((Int.min_int lsr 62) = 1);
  Printf.printf "%d %d %d
" (a land b) (Int.min_int asr 62) (Int.min_int lsr 62)
