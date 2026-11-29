(** Clean-room conformance suite: independent 0-based constant vs non-constant ADT tags. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type mixed =
  | Null0
  | Block0 of int
  | Null1
  | Block1 of int * string
  | Null2

let () =
  assert (Obj.is_int (Obj.repr Null0) && (Obj.magic Null0 : int) = 0);
  assert (Obj.is_int (Obj.repr Null1) && (Obj.magic Null1 : int) = 1);
  assert (Obj.is_int (Obj.repr Null2) && (Obj.magic Null2 : int) = 2);
  assert (Obj.is_block (Obj.repr (Block0 9)) && Obj.tag (Obj.repr (Block0 9)) = 0);
  assert (Obj.is_block (Obj.repr (Block1 (3, "x"))) && Obj.tag (Obj.repr (Block1 (3, "x"))) = 1);
  print_endline "adt_tags_ok"
