(** Clean-room negative semantic test: private object method row mismatch. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/05-objects-and-classes.md#objects-and-method-dispatch
   RUN: %olang_test check-errors --mode oracle %s
*)

class secret_box =
  object (self)
    method private hidden = 7
    method expose = self#hidden
  end

let instance = new secret_box

(* ERROR@+1: no method hidden *)
let illegal_call = instance#hidden
