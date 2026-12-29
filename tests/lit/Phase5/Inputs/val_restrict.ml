(** Phase 5 negative soundness fixture: expansive value-restriction rejection. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

let cell = ref None
let () =
  cell := Some 7;
  (* ERROR@+1: type int *)
  cell := Some "forged"
