(** Clean-room conformance suite: explicit `'a.` polymorphic recursion on non-regular types. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type 'a complete_tree =
  | Tip of 'a
  | PairBranch of ('a * 'a) complete_tree

let rec depth : 'a. 'a complete_tree -> int = function
  | Tip _ -> 0
  | PairBranch sub -> 1 + depth sub

let rec count_leaves : 'a. ('a -> int) -> 'a complete_tree -> int =
  fun weight tree ->
    match tree with
    | Tip v -> weight v
    | PairBranch sub -> count_leaves (fun (l, r) -> weight l + weight r) sub

let () =
  let tree =
    PairBranch (PairBranch (PairBranch (Tip (((1, 2), (3, 4)), ((5, 6), (7, 8))))))
  in
  print_endline (Printf.sprintf "%d %d" (depth tree) (count_leaves (fun x -> x) tree))
