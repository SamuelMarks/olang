(** Clean-room lexer test covering nested comments and delimited raw strings. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#comments-and-line-directives
   RUN: %olang_fc1 -dump-tokens %s | %FileCheck %s
*)

(* Outer comment (* nested comment with "unterminated quote and *) still outer *)
(*
   CHECK: IDENT(raw_plain)
   CHECK: RAW_STRING(delim=,len=30)
*)
let raw_plain = {|raw
string (* not a comment *)|}
(*
   CHECK: IDENT(raw_delim)
   CHECK: RAW_STRING(delim=tag,len=14)
*)
let raw_delim = {tag|inner "|} text|tag}
(*
   CHECK: UIDENT(String)
   CHECK: EOF
*)
let result_len = String.length raw_plain + String.length raw_delim
