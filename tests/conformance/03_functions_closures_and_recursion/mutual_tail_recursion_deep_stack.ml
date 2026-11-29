(** Clean-room conformance suite: 10,000,000-step 3-way mutual tail recursion (`[@tailcall]`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let rec state_a fuel acc =
  if fuel = 0 then acc
  else (state_b [@tailcall]) (fuel - 1) (acc + 1)

and state_b fuel acc =
  if fuel = 0 then acc
  else (state_c [@tailcall]) (fuel - 1) (acc + 2)

and state_c fuel acc =
  if fuel = 0 then acc
  else (state_a [@tailcall]) (fuel - 1) (acc - 1)

let () =
  let final_acc = state_a 10_000_000 0 in
  print_endline (Printf.sprintf "%d" final_acc)
