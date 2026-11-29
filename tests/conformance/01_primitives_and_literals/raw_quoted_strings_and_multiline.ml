(** Clean-room conformance suite: raw quoted strings and #line location directives. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#comments-and-line-directives
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let plain_raw = {|alpha
beta "gamma"|}
let custom_raw = {delim|embedded |} and "quotes"|delim}

# 500 "synthetic_source.ml"
let line_probe = __LINE__

let () =
  assert (String.length plain_raw = 18);
  assert (String.contains custom_raw '|');
  assert (line_probe = 500);
  Printf.printf "%d %d %d
" (String.length plain_raw) (String.length custom_raw) line_probe
