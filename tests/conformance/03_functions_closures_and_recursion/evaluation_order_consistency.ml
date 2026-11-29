(** Clean-room conformance suite: side-effect evaluation order consistency across constructs. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type pair_rec = { first : int; second : int }

let () =
  let buf = Buffer.create 32 in
  let mark label v =
    Buffer.add_string buf label;
    Buffer.add_char buf ';';
    v
  in
  let a = mark "let1" 10 in
  let b = mark "let2" 20 in
  let seq = (ignore (mark "seq1" 1); mark "seq2" 2) in
  let combine x y = x + y in
  let app = (Sys.opaque_identity combine) (mark "arg1" a) (mark "arg2" b) in
  let tup = (mark "tup1" 3, mark "tup2" 4) in
  let rec_v = { first = mark "rec1" 5; second = mark "rec2" 6 } in
  print_endline
    (Printf.sprintf "%d %d %d %d %s"
       seq app (fst tup + snd tup) (rec_v.first + rec_v.second) (Buffer.contents buf))
