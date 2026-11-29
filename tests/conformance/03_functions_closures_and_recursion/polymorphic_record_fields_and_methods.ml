(** Clean-room conformance suite: higher-rank polymorphic record fields (`'a. 'a -> 'a`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphism-and-value-restriction
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type mapper = {
  len : 'a. 'a list -> int;
  dup : 'a. 'a -> 'a * 'a;
}

let apply_both (m : mapper) =
  let a, b = m.dup 21 in
  let s1, s2 = m.dup "poly" in
  (a + b + m.len [1; 2; 3], s1 ^ "_" ^ s2 ^ Printf.sprintf ":%d" (m.len ["x"; "y"]))

let () =
  let m = { len = List.length; dup = (fun x -> (x, x)) } in
  let n, label = apply_both m in
  print_endline (Printf.sprintf "%d %s" n label)
