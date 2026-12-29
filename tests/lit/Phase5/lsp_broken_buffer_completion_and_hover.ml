(** Phase 5 LIT regression: `olang-lsp` error-recovering broken-buffer `completion` and `hover`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#binary-cmi-cmt-v2-schemas-drop-in-dune-personas-ppx-bridge-and-error-recovering-lsp
   RUN: %olang_tools lsp < %p/Inputs/broken_buffer_session.rpc | %FileCheck %s
*)

(* CHECK: "completionProvider"
   CHECK: "textDocument/publishDiagnostics"
   CHECK: "alpha"
   CHECK: "beta"
   CHECK: "fold_left"
   CHECK: val good_fn : int -> int
*)

(** Placeholder anchor declaration keeping this `.ml` LIT carrier warning-free. *)
let anchor_value : int = 5
