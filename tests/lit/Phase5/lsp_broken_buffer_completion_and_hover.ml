(** Phase 5 LIT regression: `olang-lsp` error-recovering broken-buffer `completion` and `hover`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/10-artifacts-build-and-platform-tools.md#binary-cmi-cmt-v2-schemas-drop-in-dune-personas-ppx-bridge-and-error-recovering-lsp
   RUN: rm -rf %t.dir && mkdir -p %t.dir
   RUN: printf 'Content-Length: 58\r\n\r\n%%s' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' > %t.dir/in.rpc
   RUN: printf 'Content-Length: 52\r\n\r\n%%s' '{"jsonrpc":"2.0","method":"initialized","params":{}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 300\r\n\r\n%%s' '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///workspace/broken_phase5.ml","languageId":"ocaml","version":1,"text":"type rec_t = { alpha : int; beta : int }\nlet good_fn x = x + 1\nlet br = { alpha = 1; beta = 2 }\nlet bad_type : int = true\nlet _ = br."}}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 167\r\n\r\n%%s' '{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///workspace/broken_phase5.ml"},"position":{"line":4,"character":11}}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 304\r\n\r\n%%s' '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///workspace/broken_phase5.ml","version":2},"contentChanges":[{"text":"type rec_t = { alpha : int; beta : int }\nlet good_fn x = x + 1\nlet br = { alpha = 1; beta = 2 }\nlet bad_type : int = true\nlet _ = List."}]}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 167\r\n\r\n%%s' '{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///workspace/broken_phase5.ml"},"position":{"line":4,"character":13}}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 161\r\n\r\n%%s' '{"jsonrpc":"2.0","id":4,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///workspace/broken_phase5.ml"},"position":{"line":1,"character":4}}}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 44\r\n\r\n%%s' '{"jsonrpc":"2.0","id":5,"method":"shutdown"}' >> %t.dir/in.rpc
   RUN: printf 'Content-Length: 33\r\n\r\n%%s' '{"jsonrpc":"2.0","method":"exit"}' >> %t.dir/in.rpc
   RUN: %olang_tools lsp < %t.dir/in.rpc | %FileCheck %s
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
