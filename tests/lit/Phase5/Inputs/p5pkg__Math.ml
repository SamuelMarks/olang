(** Sealed member implementation for Phase 5 `.cmxa` LIT verification. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

type acc = { base : int; hidden : int }
let init b = { base = b; hidden = 19 }
let add a x = a.base + x + (a.hidden - 19)
