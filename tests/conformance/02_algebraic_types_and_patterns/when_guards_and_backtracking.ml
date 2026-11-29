(** Clean-room conformance suite: stateful when-guards failing and backtracking to later rows. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let () =
  let probes = ref 0 in
  let check_guard pred =
    incr probes;
    pred
  in
  let classify = function
    | Some x when check_guard (x > 100) -> "huge"
    | (Some _ | None as v) when check_guard (v = Some 42) -> "exact"
    | Some _ -> "other_some"
    | None -> "none"
  in
  let a = classify (Some 42) in
  let b = classify (Some 7) in
  let c = classify None in
  print_endline (Printf.sprintf "%s %s %s %d" a b c !probes)
