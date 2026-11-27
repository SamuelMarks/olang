(** Clean-room negative semantic test: generative functor fresh abstract types. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#applicative-and-generative-functors
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

module Fresh () : sig
  type t
  val zero : t
end = struct
  type t = int
  let zero = 0
end

module A = Fresh ()
module B = Fresh ()

(* ERROR@+1: A.t is not compatible with type B.t *)
let bad_eq : B.t = A.zero
