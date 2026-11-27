(** Clean-room GADT refutation clause `.` test proving uninhabited branch elimination. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test check-errors --mode oracle %s
   RUN: %olang_test check-errors --mode fc1 --compiler-bin %olang_fc1 %s
*)

type zero = Zero_witness
type 'n succ = Succ_witness of 'n

type ('a, _) vec =
  | VNil : ('a, zero) vec
  | VCons : 'a * ('a, 'n) vec -> ('a, 'n succ) vec

let sample_vec = VCons (Zero_witness, VNil)
let sample_succ = Succ_witness Zero_witness

let head_nonempty (type a n) (v : (a, n succ) vec) : a =
  match v with
  | VCons (x, _) -> x
  | _ -> .
