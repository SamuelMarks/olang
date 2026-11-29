(** Clean-room conformance suite: OCaml 5.3 UTF-8 identifiers, primed bindings, and `effect` context. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/01-lexical-and-syntax.md#utf-8-source-and-unicode-identifiers
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t += Pulse : int -> int Effect.t

let ( |+> ) lhs rhs = (lhs * 3) + rhs
let ( <~> ) a b = a - b
let ( ~!! ) n = n * 2

let compute_utf8 (élan : int) : int =
  let café = élan |+> 4 in
  let café' = ~!!café in
  let naïve_step = café' <~> 5 in
  let naïve_step'' = naïve_step + 9 in
  let résumé_über = naïve_step'' |+> café in
  let ø_offset = 11 in
  résumé_über + ø_offset

let disambiguate_effect_context (seed : int) : int =
  let effect_acc = ref seed in
  let effect' x = x + !effect_acc in
  let tag_score (v : [ `Effect of int | `Plain ]) : int =
    match v with `Effect n -> n * 2 | `Plain -> 0
  in
  let handled =
    match Effect.perform (Pulse (tag_score (`Effect 6))) with
    | v -> effect' v
    | effect (Pulse p), k ->
        effect_acc := !effect_acc + p;
        Effect.Deep.continue k (p + 3)
  in
  handled + !effect_acc

let () =
  let u = compute_utf8 5 in
  let e = disambiguate_effect_context 10 in
  print_endline (string_of_int u ^ " " ^ string_of_int e)
