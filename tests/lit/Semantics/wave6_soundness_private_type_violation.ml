(** Wave 6 LIT test: OCaml 5.5 soundness checks (private types, variance/injectivity, cyclic types, unboxed, PPX). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

(** Module guarding a private variant constructor against outside forgery. *)
module Guarded : sig
  type t = private Locked of int
  val make : int -> t
end = struct
  type t = Locked of int
  let make (n : int) : t = Locked n
end

(** Attempt to directly construct a `private` variant outside its defining module must fail. *)
let forge_private () : Guarded.t =
  (* ERROR@+1: private *)
  Guarded.Locked 42
