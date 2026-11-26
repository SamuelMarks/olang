(** Clean-room lexer test covering nested comments and delimited raw strings. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#comments-and-line-directives
   RUN: %olang_fc1 -dump-tokens %s
   XFAIL: *
*)

(* Outer comment (* nested comment with "unterminated quote and *) still outer *)
let raw_plain = {|raw
string (* not a comment *)|}
let raw_delim = {tag|inner "|} text|tag}
let result_len = String.length raw_plain + String.length raw_delim
