(** Clean-room conformance suite: GADT refutation clauses (`.`) on Peano length-indexed vectors. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type z = Z_tag
type 'n s = S_tag of 'n

type ('a, _) vec =
  | Nil : ('a, z) vec
  | Cons : 'a * ('a, 'n) vec -> ('a, 'n s) vec

let hd (type a n) (v : (a, n s) vec) : a =
  match v with
  | Cons (x, _) -> x
  | _ -> .

let tl (type a n) (v : (a, n s) vec) : (a, n) vec =
  match v with
  | Cons (_, rest) -> rest
  | _ -> .

let rec zip : type a b n. (a, n) vec -> (b, n) vec -> (a * b, n) vec =
  fun va vb ->
    match va, vb with
    | Nil, Nil -> Nil
    | Cons (x, xs), Cons (y, ys) -> Cons ((x, y), zip xs ys)
    | _, _ -> .

let () =
  let _unused = (Z_tag, S_tag Z_tag) in
  let v1 = Cons (10, Cons (20, Nil)) in
  let v2 = Cons (3, Cons (4, Nil)) in
  let z = zip v1 v2 in
  let a1, b1 = hd z in
  let a2, b2 = hd (tl z) in
  print_endline (Printf.sprintf "%d %d" (a1 * b1) (a2 * b2))
