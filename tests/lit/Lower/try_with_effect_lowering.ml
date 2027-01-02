(** OCaml 5.3/5.5 `try ... with | [exn -> ...] | effect ...` lowering and fusion pipeline test. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_fc1 -emit-hloml %s | %FileCheck %s --check-prefix=HLOML
   RUN: %olang_fc1 -emit-oml %s | %FileCheck %s --check-prefix=OML
   RUN: %olang_fc1 -emit-llvm-dialect %s | %FileCheck %s --check-prefix=LLVM
*)

exception Boom of int
type _ Effect.t += Ping : int -> int Effect.t

(* HLOML-NOT: olang_global_k
   HLOML: hloml.match_with_deep
   HLOML-NOT: olang_global_k
   OML-NOT: olang_global_k
   LLVM-NOT: olang_global_k
*)
let compute_pure (x : int) : int =
  try Effect.perform (Ping x) with
  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)

let compute_mixed (x : int) : int =
  try
    if x < 0 then raise (Boom (-x))
    else Effect.perform (Ping x)
  with
  | Boom n -> n + 100
  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)
