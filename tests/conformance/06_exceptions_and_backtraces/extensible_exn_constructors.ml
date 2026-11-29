(** Clean-room conformance suite: extensible `type exn +=` constructors and matching. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type exn += CustomPair of int * string
type exn += CustomUnit

let decode_exn = function
  | CustomPair (code, msg) -> Printf.sprintf "pair:%d:%s" code msg
  | CustomUnit -> "unit"
  | _ -> "other"

let () =
  let e1 = CustomPair (404, "missing") in
  let e2 = CustomPair (404, "missing") in
  assert (e1 = e2);
  let caught =
    try raise e1 with ex -> decode_exn ex
  in
  print_endline (Printf.sprintf "%s %s %s" caught (decode_exn CustomUnit) (decode_exn Exit))
