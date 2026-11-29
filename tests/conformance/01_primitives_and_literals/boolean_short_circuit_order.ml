(** Clean-room conformance suite: left-to-right short-circuiting of && and ||. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let log = Buffer.create 16 in
  let step tag v =
    Buffer.add_char log tag;
    v
  in
  let r1 = step 'A' false && step 'B' true in
  let r2 = step 'C' true && step 'D' false && step 'E' true in
  let r3 = step 'F' true || step 'G' false in
  let r4 = step 'H' false || step 'I' true || step 'J' false in
  assert (not r1 && not r2 && r3 && r4);
  Printf.printf "%s
" (Buffer.contents log)
