(** Clean-room parser roundtrip unparse test across OCaml 5 surface constructs. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#identifiers-and-operators
   RUN: %olang_fc1 -fdebug-unparse %s
   XFAIL: *
*)

type _ expr =
  | Lit : int -> int expr
  | Add : int expr * int expr -> int expr

type _ Effect.t += Ping : int Effect.t

module type S = sig
  val base : int
end

module Make (X : S) = struct
  let bump delta = X.base + delta
end

let sample_obj =
  object
    val x = 10
    method read = x
  end
