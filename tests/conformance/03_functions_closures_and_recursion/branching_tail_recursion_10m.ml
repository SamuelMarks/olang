(** Clean-room conformance suite: 10,000,000-iteration branching tail recursion in O(1) stack space. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#ocaml-552-codegen-and-gc-invariants
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let rec collatz_mix (fuel : int) (acc : int) : int =
  if fuel <= 0 then
    acc
  else if (fuel land 1) = 0 then
    collatz_mix (fuel - 1) ((acc lxor fuel) land 0x3fffffff)
  else
    let next = (acc + (fuel land 255)) land 0x3fffffff in
    collatz_mix (fuel - 1) next

let () =
  let res = collatz_mix 10_000_000 17 in
  print_int res;
  print_newline ()
