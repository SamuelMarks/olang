(** OCaml 5.5 end-to-end ADT, [@atomic] field, and mutual tail-call lowering pipeline test. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#atomic-record-fields
   RUN: %olang_fc1 -emit-oml %s | %FileCheck %s --check-prefix=OML
   RUN: %olang_fc1 -emit-llvm-dialect %s | %FileCheck %s --check-prefix=LLVM
*)

type box_counter = { mutable plain : int; mutable ticks : int [@atomic] }

type choice = Empty | Full of int

(* OML: !oml.domain_state
   OML: oml.atomic_field_load_acq
   LLVM: @olang_frametable_
   LLVM: atomic acquire
*)
let read_ticks c = Atomic.Loc.get [%atomic.loc c.ticks]

let inspect = function
  | Empty -> 0
  | Full v -> v + 1
