(** Phase 5 negative soundness regression: private types, GADT existential escape, value restriction, and signature sealing. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %p/Inputs/gadt_escape.ml
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %p/Inputs/val_restrict.ml
   RUN: not %olang_fc1 -fsyntax-only %p/Inputs/sealed_forbid.ml
*)

(** Module guarding a `private` variant constructor against external forgery. *)
module Guarded : sig
  type t = private Token of int
  val mint : int -> t
end = struct
  type t = Token of int
  let mint (n : int) : t = Token n
end

(** Attempting to construct a `private` variant outside its defining signature must be rejected. *)
let illegal_forge () : Guarded.t =
  (* ERROR@+1: private *)
  Guarded.Token 99
