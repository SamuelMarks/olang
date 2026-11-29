(** Clean-room conformance suite: OCaml 5.3 interleaved value, `exception`, and `effect` arms. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception Negative_budget of int
exception Discontinued_stream

type _ Effect.t +=
  | Step : int -> int Effect.t
  | Halt : int Effect.t

let rec tail_sum (n : int) (acc : int) : int =
  if n <= 0 then acc else tail_sum (n - 1) (acc + (n land 7))

let evaluate_mode (mode : int) : int =
  match
    if mode < 0 then raise (Negative_budget mode)
    else if mode = 0 then 0
    else if mode = 1 then
      let a = Effect.perform (Step 10) in
      let b = Effect.perform (Step 25) in
      a + b
    else
      let prefix = Effect.perform (Step 5) in
      prefix + Effect.perform Halt
  with
  | 0 -> tail_sum 50_000 0
  | exception Negative_budget b -> 1000 - b
  | effect (Step delta), k -> Effect.Deep.continue k (delta * 2)
  | effect Halt, k ->
      (try Effect.Deep.discontinue k Discontinued_stream
       with Discontinued_stream -> 404)
  | n -> tail_sum 50_000 n

let () =
  let r_zero = evaluate_mode 0 in
  let r_neg = evaluate_mode (-17) in
  let r_step = evaluate_mode 1 in
  let r_halt = evaluate_mode 2 in
  print_endline
    (string_of_int r_zero ^ " " ^ string_of_int r_neg ^ " "
   ^ string_of_int r_step ^ " " ^ string_of_int r_halt)
