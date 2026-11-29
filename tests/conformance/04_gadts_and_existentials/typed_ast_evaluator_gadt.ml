(** Clean-room conformance suite: typed expression evaluator GADT (`'a expr -> 'a`). *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ expr =
  | LitInt : int -> int expr
  | LitBool : bool -> bool expr
  | Add : int expr * int expr -> int expr
  | Eq : int expr * int expr -> bool expr
  | If : bool expr * 'a expr * 'a expr -> 'a expr
  | Pair : 'a expr * 'b expr -> ('a * 'b) expr

let rec eval : type a. a expr -> a = function
  | LitInt n -> n
  | LitBool b -> b
  | Add (x, y) -> eval x + eval y
  | Eq (x, y) -> eval x = eval y
  | If (cond, t_br, f_br) -> if eval cond then eval t_br else eval f_br
  | Pair (l, r) -> (eval l, eval r)

let () =
  let term =
    Pair
      ( If (Eq (Add (LitInt 20, LitInt 22), LitInt 42), LitInt 100, LitInt 0),
        Eq (LitInt 5, LitInt 6) )
  in
  let n, b = eval term in
  print_endline (Printf.sprintf "%d %b" n b)
