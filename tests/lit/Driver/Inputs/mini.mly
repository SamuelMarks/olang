%{
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
%}
%token NUM EOF
%start main
%type <int> main
%%
main:
  | NUM EOF { 1 }
;
