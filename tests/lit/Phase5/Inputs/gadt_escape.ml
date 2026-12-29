(** Phase 5 negative soundness fixture: GADT existential escape rejection. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

type dyn = Pack : 'a -> dyn
(* ERROR@+2: escape its scope *)
let leak (Pack v) =
  v
