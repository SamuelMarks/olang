(** Clean-room frontend driver phase flag skeleton test (XFAIL until -E lands). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#comments-and-line-directives
   RUN: %olang_fc1 -E %s
   XFAIL: *
*)

let banner = "olang driver preprocess phase"
