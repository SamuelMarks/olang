(** Clean-room conformance suite: or-patterns binding identical variables at distinct offsets. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type shape =
  | LeftPair of int * string * int
  | RightPair of string * int * int

let score = function
  | LeftPair (x, tag, y) | RightPair (tag, y, x) ->
      (x * 10) + y + String.length tag

let () =
  let s1 = score (LeftPair (3, "ab", 4)) in
  let s2 = score (RightPair ("abcd", 4, 3)) in
  assert (s1 = 36 && s2 = 38);
  print_endline (Printf.sprintf "%d %d" s1 s2)
