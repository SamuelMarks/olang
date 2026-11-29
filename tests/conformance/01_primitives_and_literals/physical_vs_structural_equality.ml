(** Clean-room conformance suite: physical (== / !=) vs structural (= / <>) equality. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  assert (12345 == 12345);
  assert (not (12345 != 12345));
  let r1 = ref 99 in
  let r2 = ref 99 in
  assert (r1 = r2 && not (r1 <> r2));
  assert (r1 != r2 && not (r1 == r2));
  assert (r1 == r1);
  let s1 = Bytes.to_string (Bytes.of_string "ocaml5") in
  let s2 = Bytes.to_string (Bytes.of_string "ocaml5") in
  assert (s1 = s2);
  let b1 = Bytes.of_string "mut" in
  let b2 = Bytes.of_string "mut" in
  assert (b1 = b2 && b1 != b2);
  Printf.printf "%b %b %b
" (r1 = r2) (r1 == r2) (b1 != b2)
