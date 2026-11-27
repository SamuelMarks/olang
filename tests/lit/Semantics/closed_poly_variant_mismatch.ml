(** Clean-room negative semantic test: closed polymorphic variant tag mismatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#polymorphic-variants-and-row-polymorphism
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

let accept_closed (v : [< `Alpha | `Beta of int ]) =
  match v with
  | `Alpha -> 0
  | `Beta n -> n

(* ERROR@+1: does not allow tag(s) `Gamma *)
let rejected = accept_closed `Gamma
