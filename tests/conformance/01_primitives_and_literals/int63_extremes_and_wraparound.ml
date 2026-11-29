(** Clean-room conformance suite: 63-bit two's-complement extremes and wraparound. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  assert (Sys.int_size = 63);
  assert (Int.max_int + 1 = Int.min_int);
  assert (Int.min_int - 1 = Int.max_int);
  assert ((~-Int.min_int) == Int.min_int);
  assert (Int.max_int * 2 = -2);
  Printf.printf "%d %d %b
" (Int.max_int + 1) (Int.min_int - 1) ((~-Int.min_int) = Int.min_int)
