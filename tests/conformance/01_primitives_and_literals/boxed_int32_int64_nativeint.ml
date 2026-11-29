(** Clean-room conformance suite: boxed Int32, Int64, and Nativeint semantics. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let i32 = Int32.add Int32.max_int 1l in
  let i64 = Int64.logxor 0xDEAD_BEEF_CAFE_BABEL 0x1111_2222_3333_4444L in
  let nat = Nativeint.shift_right_logical (-1n) 1 in
  assert (i32 = Int32.min_int);
  assert (Int64.to_int (Int64.of_int (-987654)) = -987654);
  assert (Nativeint.compare nat 0n > 0);
  Printf.printf "%ld %Ld %nd
" i32 i64 (Nativeint.rem 1234567n 97n)
