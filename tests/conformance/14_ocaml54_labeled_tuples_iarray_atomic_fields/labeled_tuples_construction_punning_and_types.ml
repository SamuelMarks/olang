(** Clean-room conformance suite: OCaml 5.4 labeled tuples, label punning, and mixed tuple types. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#labeled-tuples
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type coord = x:int * y:string

type mixed_entry = x:int * int * y:string * bool

let make_coord (x : int) (y : string) : coord = (~x, ~y)

let scale_coord (factor : int) (c : coord) : coord =
  let (~x, ~y) = c in
  (~x:(x * factor), ~y:(y ^ "!"))

let build_mixed (x : int) (raw : int) (y : string) (ok : bool) : mixed_entry =
  (~x, raw + 5, ~y, ok)

let summarize_mixed (m : mixed_entry) : string =
  let (~x, unlabeled_mid, ~y, unlabeled_flag) = m in
  string_of_int (x + unlabeled_mid)
  ^ ":"
  ^ y
  ^ ":"
  ^ if unlabeled_flag then "T" else "F"

let () =
  let explicit : coord = (~x:12, ~y:"vec") in
  let punned = make_coord 12 "vec" in
  let same = explicit = punned in
  let scaled = scale_coord 3 punned in
  let (~x:sx, ~y:sy) = scaled in
  let mixed = build_mixed sx 10 sy same in
  print_endline (summarize_mixed mixed)
