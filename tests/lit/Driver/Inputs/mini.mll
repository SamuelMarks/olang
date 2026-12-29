{
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Minimal lexer header for `olang-tools lex` LIT verification. *)
}
rule tok = parse
  | ["0"-"9"]+ { 1 }
  | eof { 0 }
