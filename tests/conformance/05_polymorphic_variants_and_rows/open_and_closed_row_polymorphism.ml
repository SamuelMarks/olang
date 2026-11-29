(** Clean-room conformance suite: open `[> ...]` and closed `[< ... > ...]` row polymorphism. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let emit_open flag : [> `Ok of int | `Retry ] =
  if flag then `Ok 42 else `Retry

let consume_closed (v : [< `Ok of int | `Retry | `Fatal of string > `Ok `Retry ]) =
  match v with
  | `Ok n -> n
  | `Retry -> 0
  | `Fatal msg -> -String.length msg

let () =
  let a = consume_closed (emit_open true) in
  let b = consume_closed (emit_open false) in
  let c = consume_closed (`Fatal "boom") in
  print_endline (Printf.sprintf "%d %d %d" a b c)
