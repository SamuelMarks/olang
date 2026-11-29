(** Clean-room conformance suite: OCaml 5.5 higher-rank polymorphic function parameters. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/02-core-types-and-patterns.md#polymorphic-function-parameters
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

let apply_heterogeneous (id : 'a. 'a -> 'a) : int * string * bool =
  (id 42, id "ok", id true)

let build_lists (wrap : 'a. 'a -> 'a list) : int * int =
  let ints = wrap 10 in
  let strs = wrap "poly" in
  (List.length ints, List.length strs)

let pair_both
    (dup : 'a. 'a -> 'a * 'a)
    (pick : 'b. 'b * 'b -> 'b) : int * string =
  let n = pick (dup 99) in
  let s = pick (dup "rank2") in
  (n, s)

let () =
  let n1, s1, b1 = apply_heterogeneous (fun x -> x) in
  let len_i, len_s = build_lists (fun x -> [ x; x; x ]) in
  let n2, s2 = pair_both (fun v -> (v, v)) (fun (l, _r) -> l) in
  print_endline
    (string_of_int n1 ^ ":" ^ s1 ^ ":"
   ^ (if b1 then "true" else "false")
   ^ " " ^ string_of_int (len_i + len_s) ^ " "
   ^ string_of_int n2 ^ ":" ^ s2)
