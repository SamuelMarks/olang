(** Clean-room conformance suite: char/string escapes including hex, decimal, octal, and Unicode. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#numeric-char-and-string-literals
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  assert (Char.code '\x00' = 0);
  assert (Char.code '\xff' = 255);
  assert (Char.code '\065' = 65);
  assert (Char.code '\o101' = 65);
  let utf8 = "\u{0041}\u{03BB}\u{1F680}" in
  assert (String.length utf8 = 1 + 2 + 4);
  assert (String.get_uint8 utf8 0 = 0x41);
  Printf.printf "%d %d %d
" (Char.code '\xff') (Char.code '\o101') (String.length utf8)
