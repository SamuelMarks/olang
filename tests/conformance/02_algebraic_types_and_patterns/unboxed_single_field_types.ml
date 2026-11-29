(** Clean-room conformance suite: [@@unboxed] single-constructor ADT and single-field record. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type wrapped_int = Wrap of int [@@unboxed]
type wrapped_float = { raw : float } [@@unboxed]

let add_wrapped (Wrap a) (Wrap b) = Wrap (a + b)
let scale_float { raw } factor = { raw = raw *. factor }

let () =
  let w = add_wrapped (Wrap 19) (Wrap 23) in
  assert (Obj.is_int (Obj.repr w));
  let wf = scale_float { raw = 2.5 } 4.0 in
  let (Wrap n) = w in
  assert (n = 42 && wf.raw = 10.0);
  print_endline (Printf.sprintf "%d %.1f" n wf.raw)
