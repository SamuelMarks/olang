(** Clean-room conformance suite: 63-bit integer division, remainder, and zero trap. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let safe_div a b =
  try Some (a / b) with Division_by_zero -> None

let safe_rem a b =
  try Some (a mod b) with Division_by_zero -> None

let () =
  assert (-7 / 2 = -3 && -7 mod 2 = -1);
  assert (7 / -2 = -3 && 7 mod -2 = 1);
  assert (-7 / -2 = 3 && -7 mod -2 = -1);
  assert (Int.min_int / -1 = Int.min_int);
  assert (Int.min_int mod -1 = 0);
  assert (safe_div 10 0 = None && safe_rem 10 0 = None);
  Printf.printf "%d %d %d
" (-17 / 5) (-17 mod 5) (Int.min_int mod -1)
