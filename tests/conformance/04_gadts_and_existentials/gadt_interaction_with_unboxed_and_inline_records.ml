(** Clean-room conformance suite: GADTs with inline records and `[@@unboxed]` existentials. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/03-gadts-and-polymorphic-variants.md#generalized-algebraic-data-types
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ cmd =
  | Fetch : { key : string; fallback : int } -> int cmd
  | Concat : { lhs : string; rhs : string } -> string cmd

type any_int_fn = AnyFn : ('a * ('a -> int)) -> any_int_fn [@@unboxed]

let exec : type a. a cmd -> a = function
  | Fetch { key; fallback } -> String.length key + fallback
  | Concat { lhs; rhs } -> lhs ^ ":" ^ rhs

let eval_any (AnyFn (seed, f)) = f seed

let () =
  let n = exec (Fetch { key = "abc"; fallback = 39 }) in
  let s = exec (Concat { lhs = "hi"; rhs = "lo" }) in
  let total = List.fold_left (fun acc item -> acc + eval_any item) 0
    [ AnyFn (10, fun x -> x * 2); AnyFn ("hello", String.length) ]
  in
  print_endline (Printf.sprintf "%d %s %d" n s total)
