(** Clean-room conformance suite: OCaml 5.3 `match ... with effect ...` state and yield handlers. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | Get : int Effect.t
  | Put : int -> unit Effect.t
  | Yield : int -> bool Effect.t

let stateful_stream (steps : int) : int =
  let rec loop rem acc =
    if rem <= 0 then acc
    else
      let cur = Effect.perform Get in
      let next = (cur * 3 + rem) mod 97 in
      Effect.perform (Put next);
      let keep = Effect.perform (Yield next) in
      loop (rem - 1) (if keep then acc + next else acc)
  in
  loop steps 0

let run_pipeline (init_state : int) (steps : int) : int * int * int =
  let state_cell = ref init_state in
  let kept_sum = ref 0 in
  let yield_count = ref 0 in
  let final_acc =
    match stateful_stream steps with
    | result -> result + !state_cell
    | effect Get, k -> Effect.Deep.continue k !state_cell
    | effect (Put next_state), k ->
        state_cell := next_state;
        Effect.Deep.continue k ()
    | effect (Yield v), k ->
        incr yield_count;
        let accept = v mod 2 = 0 in
        if accept then kept_sum := !kept_sum + v;
        Effect.Deep.continue k accept
  in
  (final_acc, !kept_sum, !yield_count)

let () =
  let acc, kept, count = run_pipeline 7 12 in
  print_endline
    (string_of_int acc ^ " " ^ string_of_int kept ^ " " ^ string_of_int count)
