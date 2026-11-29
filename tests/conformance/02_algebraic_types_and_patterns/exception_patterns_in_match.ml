(** Clean-room conformance suite: exception patterns (`| exception E -> ...`) in match. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception BadInput of int

let compute n =
  if n < 0 then raise (BadInput (-n)) else n * 3

let run_checked n =
  match compute n with
  | 0 -> "zero"
  | v ->
      if v = 999 then raise (BadInput 999) else Printf.sprintf "ok:%d" v
  | exception BadInput code -> Printf.sprintf "caught:%d" code

let () =
  let r1 = run_checked (-7) in
  let r2 = run_checked 0 in
  let r3 = run_checked 5 in
  let outer =
    try run_checked 333 with BadInput c -> Printf.sprintf "body_exn:%d" c
  in
  print_endline (Printf.sprintf "%s %s %s %s" r1 r2 r3 outer)
