(** Clean-room conformance suite: arity 1..8 currying, partial, exact, and over-application. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let sum8 a b c d e f g h =
  a + (2 * b) + (3 * c) + (4 * d) + (5 * e) + (6 * f) + (7 * g) + (8 * h)

let make_adder base =
  fun x y -> base + x + y

let over_apply_target n =
  let k = n * 10 in
  fun a b -> k + a - b

let () =
  let exact = sum8 1 2 3 4 5 6 7 8 in
  let p1 = sum8 1 in
  let p3 = p1 2 3 in
  let p7 = p3 4 5 6 7 in
  let step_by_step = p7 8 in
  let over1 = (Sys.opaque_identity make_adder) 100 20 3 in
  let over2 = (Sys.opaque_identity over_apply_target) 5 9 2 in
  assert (exact = step_by_step);
  print_endline (Printf.sprintf "%d %d %d" exact over1 over2)
