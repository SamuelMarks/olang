(** Clean-room conformance suite: multi-column Maranget pattern matrix compilation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#pattern-matching-compilation-and-exhaustiveness
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type flag = On | Off

let dispatch a b c d =
  match a, b, c, d with
  | On, Some 0, _ :: _, true -> 10
  | On, Some n, [], _ -> 20 + n
  | Off, None, [x; y], false -> 30 + x + y
  | _, Some n, x :: _, true -> 40 + n + x
  | _, _, _, _ -> 99

let () =
  let r1 = dispatch On (Some 0) [1] true in
  let r2 = dispatch On (Some 4) [] false in
  let r3 = dispatch Off None [2; 5] false in
  let r4 = dispatch Off (Some 3) [6; 7] true in
  let r5 = dispatch Off None [] true in
  print_endline (Printf.sprintf "%d %d %d %d %d" r1 r2 r3 r4 r5)
