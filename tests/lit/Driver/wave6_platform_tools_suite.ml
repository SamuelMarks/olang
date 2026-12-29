(** Wave 6 LIT test: `olang-tools` (`fmt`, `dep`, `doc`, `objinfo`, `lex`, and `yacc`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: %olang_tools fmt %s | %FileCheck %s --check-prefix=FMT
   RUN: %olang_tools dep -modules %s | %FileCheck %s --check-prefix=DEP
   RUN: %olang_tools doc --markdown %s | %FileCheck %s --check-prefix=DOC
   RUN: %olang_bc compile -c %s -o %t.dir/w6tool.ocmo
   RUN: %olang_tools objinfo %t.dir/w6tool.ocmo | %FileCheck %s --check-prefix=OBJ
   RUN: %olang_tools lex %p/Inputs/mini.mll -o %t.dir/mini_lex.ml
   RUN: %FileCheck %s --check-prefix=LEX --input-file=%t.dir/mini_lex.ml
   RUN: %olang_tools yacc -v -b %t.dir/mini_parse %p/Inputs/mini.mly
   RUN: %FileCheck %s --check-prefix=YACC-ML --input-file=%t.dir/mini_parse.ml
   RUN: %FileCheck %s --check-prefix=YACC-MLI --input-file=%t.dir/mini_parse.mli
   RUN: %FileCheck %s --check-prefix=YACC-OUT --input-file=%t.dir/mini_parse.output
*)

(* FMT: (** Computes doubled value while preserving docstrings. *)
   DEP: List String
   DOC: compute_double
   OBJ: Wave6_platform_tools_suite
   LEX: let rec tok
   YACC-ML: type token
   YACC-MLI: val main
   YACC-OUT: State 0
*)

(** Computes doubled value while preserving docstrings. *)
let compute_double (xs : int list) : string =
  let mapped = List.map (fun v -> v * 2) xs in
  String.concat "," (List.map string_of_int mapped)
