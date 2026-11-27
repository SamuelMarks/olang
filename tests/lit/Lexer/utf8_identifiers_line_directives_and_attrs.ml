(** Clean-room lexer test covering UTF-8 identifiers, line directives, and attributes. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#attributes-and-extension-nodes
   RUN: %olang_fc1 -dump-tokens %s | %FileCheck %s
*)

# 100 "virtual_lexer_input.ml"
(*
   CHECK: virtual_lexer_input.ml:105:1 KW(let)
   CHECK: virtual_lexer_input.ml:105:7 INFIX_OP(|+>)
   CHECK: virtual_lexer_input.ml:105:39 ATTR_ATAT
*)
let ( |+> ) lhs rhs = (lhs * 2) + rhs [@@inline]
(*
   CHECK: virtual_lexer_input.ml:110:5 IDENT(λ_computed)
   CHECK: virtual_lexer_input.ml:110:28 ATTR_AT
*)
let λ_computed = (3 |+> 4) [@tailcall]
