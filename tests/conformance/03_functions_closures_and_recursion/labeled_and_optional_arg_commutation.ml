(** Clean-room conformance suite: labeled and optional argument commutation and erasure. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#identifiers-and-operators
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let format_affine ~scale ?(bias = 10) ~input ?tag () =
  let core = (scale * input) + bias in
  match tag with
  | None -> Printf.sprintf "plain:%d" core
  | Some label -> Printf.sprintf "%s:%d" label core

let () =
  let r1 = format_affine ~input:4 ~scale:3 () in
  let r2 = format_affine ~bias:1 ~tag:"custom" ~scale:5 ~input:6 () in
  let opt_none : string option = None in
  let opt_some : int option = Some 25 in
  let r3 = format_affine ?tag:opt_none ?bias:opt_some ~input:2 ~scale:7 () in
  print_endline (Printf.sprintf "%s | %s | %s" r1 r2 r3)
