(** Clean-room benchmark 05: algebraic binary tree allocation, pattern matching, and GC nursery churn. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)

type tree =
  | Leaf of int
  | Node of tree * int * tree

let rec build_tree (depth : int) (seed : int) : tree =
  if depth <= 0 then Leaf ((seed * 17) land 0xffff)
  else
    let left = build_tree (depth - 1) ((seed * 3) + 1) in
    let right = build_tree (depth - 1) ((seed * 5) + 2) in
    Node (left, seed land 0xfff, right)

let rec checksum_tree (t : tree) : int =
  match t with
  | Leaf v -> v
  | Node (l, tag, r) -> (checksum_tree l + tag) - checksum_tree r

let () =
  let long_lived = build_tree 13 42 in
  let acc = ref (checksum_tree long_lived) in
  for iter = 1 to 180 do
    let short_tree = build_tree 11 iter in
    acc := !acc + checksum_tree short_tree
  done;
  acc := !acc + checksum_tree long_lived;
  print_int !acc;
  print_newline ()
