(** Clean-room conformance suite: OCaml 5.5 `external` nominal types and GADT `.` refutation. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#external-nominal-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type tag_a = external "tag_a"
type tag_b = external "tag_b"
type tag_a_alias = tag_a

type (_, _) eq = Refl : ('x, 'x) eq

type _ handle_kind =
  | KindA : int -> tag_a handle_kind
  | KindB : string -> tag_b handle_kind

let refute_distinct_externals (w : (tag_a, tag_b) eq) : int =
  match w with _ -> .

let refute_external_vs_int (w : (tag_a, int) eq) : int =
  match w with _ -> .

let witness_reflexive (Refl : (tag_a, tag_a_alias) eq) ( n : int ) : int =
  n + 100

let extract_kind_a (h : tag_a handle_kind) : int =
  match h with
  | KindA v -> v * 2

let extract_kind_b (h : tag_b handle_kind) : string =
  match h with
  | KindB s -> s ^ "!"

let () =
  ignore refute_distinct_externals;
  ignore refute_external_vs_int;
  let r1 = witness_reflexive Refl 23 in
  let r2 = extract_kind_a (KindA 19) in
  let r3 = extract_kind_b (KindB "nominal") in
  print_endline (string_of_int r1 ^ " " ^ string_of_int r2 ^ " " ^ r3)
