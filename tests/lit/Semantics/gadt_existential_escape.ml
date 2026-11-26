(** Clean-room negative semantic test: GADT existential type escaping scope. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test check-errors --mode oracle %s
*)

type dyn = Pack : 'a -> dyn

(* ERROR@+2: escape its scope *)
let leak (Pack payload) =
  payload
