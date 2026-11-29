(** Clean-room conformance suite: OCaml 5.5 generalized local `let type`, `module type`, & `class`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/04-modules-and-functors.md#generalized-local-definitions
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let evaluate_scoped_declarations (seed : int) : int =
  let type local_tree = Leaf of int | Branch of local_tree * local_tree in
  let module Config = struct
    let bias = seed + 5
    let scale x = x * 3
  end in
  let module type READ_BIAS = sig
    val bias : int
  end in
  let module Biased : READ_BIAS = Config in
  let class accumulator =
    object
      method base = Biased.bias
      method add (delta : int) = Biased.bias + delta
    end
  in
  let class type acc_view =
    object
      method base : int
      method add : int -> int
    end
  in
  let exception Short_circuit of int in
  let open Config in
  let rec sum_tree t =
    match t with
    | Leaf v -> v
    | Branch (l, r) -> sum_tree l + sum_tree r
  in
  let tree_sum = sum_tree (Branch (Leaf (scale 4), Leaf bias)) in
  let obj : acc_view = (new accumulator :> acc_view) in
  let combined = obj#add tree_sum + obj#base in
  try
    if combined > 20 then raise (Short_circuit (combined + 7)) else combined
  with Short_circuit out -> out

let () =
  let a = evaluate_scoped_declarations 10 in
  let b = evaluate_scoped_declarations 2 in
  print_endline (string_of_int a ^ " " ^ string_of_int b)
