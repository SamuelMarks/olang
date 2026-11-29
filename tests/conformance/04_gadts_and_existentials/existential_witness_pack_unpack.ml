(** Clean-room conformance suite: existential GADT witness packing and heterogeneous lists. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ ty =
  | TInt : int ty
  | TStr : string ty
  | TPair : 'a ty * 'b ty -> ('a * 'b) ty

type dyn = Pack : 'a ty * 'a -> dyn

let rec render : type a. a ty -> a -> string =
  fun witness v ->
    match witness with
    | TInt -> string_of_int v
    | TStr -> v
    | TPair (lt, rt) -> "(" ^ render lt (fst v) ^ "," ^ render rt (snd v) ^ ")"

let render_dyn (Pack (t, v)) = render t v

let () =
  let items = [ Pack (TInt, 42); Pack (TStr, "gadt"); Pack (TPair (TInt, TStr), (7, "ok")) ] in
  print_endline (String.concat ";" (List.map render_dyn items))
