(** Clean-room conformance suite: cyclic non-functional value definitions (`let rec`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#algebraic-data-types-and-records
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let rec take n xs =
  if n <= 0 then []
  else
    match xs with
    | [] -> []
    | h :: t -> h :: take (n - 1) t

let () =
  let rec cycle_ab = 3 :: 7 :: cycle_ab in
  let rec ping = 1 :: pong and pong = 2 :: ping in
  let sum_ab = List.fold_left ( + ) 0 (take 6 cycle_ab) in
  let sum_pp = List.fold_left ( + ) 0 (take 5 ping) in
  print_endline (Printf.sprintf "%d %d" sum_ab sum_pp)
