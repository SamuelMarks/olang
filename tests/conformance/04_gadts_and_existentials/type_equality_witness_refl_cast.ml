(** Clean-room conformance suite: Leibniz/GADT equality witness `Refl` type casting. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type (_, _) eq = Refl : ('a, 'a) eq

let sym (type a b) (Refl : (a, b) eq) : (b, a) eq = Refl

let trans (type a b c) (Refl : (a, b) eq) (Refl : (b, c) eq) : (a, c) eq = Refl

let cast (type a b) (Refl : (a, b) eq) (x : a) : b = x

let lift_list (type a b) (Refl : (a, b) eq) : (a list, b list) eq = Refl

let () =
  let p1 : (int, int) eq = trans (sym Refl) Refl in
  let xs = cast (lift_list p1) [10; 20; 30] in
  print_endline (Printf.sprintf "%d" (List.fold_left ( + ) 0 xs))
