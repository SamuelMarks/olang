(** Clean-room frontend driver phase flag test verifying live `-E` preprocessing. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#comments-and-line-directives
   RUN: %olang_fc1 -E %s | %FileCheck %s
*)

(*
   CHECK: *)
   CHECK: let banner = "olang driver preprocess phase"
*)
let banner = "olang driver preprocess phase"
