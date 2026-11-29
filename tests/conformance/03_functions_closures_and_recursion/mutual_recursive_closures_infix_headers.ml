(** Clean-room conformance suite: mutually recursive closures sharing an Infix_tag block. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#tagged-immediates-and-heap-headers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let build_mutual factor bias =
  let rec even_score n =
    if n <= 0 then bias else factor + odd_score (n - 1)
  and odd_score n =
    if n <= 0 then 0 else (factor * 2) + even_score (n - 1)
  in
  (even_score, odd_score)

let () =
  let f, g = Sys.opaque_identity (build_mutual 3 10) in
  assert (Obj.tag (Obj.repr f) = Obj.closure_tag);
  assert (Obj.tag (Obj.repr g) = Obj.infix_tag);
  print_endline (Printf.sprintf "%d %d" (f 6) (g 5))
