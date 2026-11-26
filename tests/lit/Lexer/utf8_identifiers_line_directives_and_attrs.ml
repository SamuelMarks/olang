(** Clean-room lexer test covering operators, line directives, and attributes. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#attributes-and-extension-nodes
   RUN: %olang_fc1 -dump-tokens %s
   XFAIL: *
*)

# 100 "virtual_lexer_input.ml"
let ( |+> ) lhs rhs = (lhs * 2) + rhs [@@inline]
let computed = (3 |+> 4) [@tailcall]
