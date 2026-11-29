(** Clean-room conformance suite: character ranges, fixed-length array patterns, and as-aliases. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let char_bucket = function
  | '0' .. '9' as c -> Char.code c - Char.code '0'
  | ('a' .. 'f' | 'A' .. 'F') as c -> Char.code (Char.lowercase_ascii c) - Char.code 'a' + 10
  | _ -> -1

let array_shape = function
  | [||] -> 0
  | [| single |] -> single
  | [| a; b; c |] as triple -> Array.length triple + a + b + c
  | many -> Array.length many * 100

let () =
  print_endline
    (Printf.sprintf "%d %d %d %d %d"
       (char_bucket '7')
       (char_bucket 'E')
       (array_shape [||])
       (array_shape [| 10; 20; 30 |])
       (array_shape [| 1; 2 |]))
