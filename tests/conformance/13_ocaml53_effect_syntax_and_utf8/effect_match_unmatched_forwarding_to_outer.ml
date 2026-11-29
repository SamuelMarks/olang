(** Clean-room conformance suite: nested OCaml 5.3 `effect` arms forwarding unmatched effects. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

type _ Effect.t +=
  | Outer_env : int Effect.t
  | Middle_scale : int -> int Effect.t
  | Inner_tick : unit Effect.t
  | Unhandled_probe : int Effect.t

let run_three_layers (base : int) : int * int =
  let ticks = ref 0 in
  let total =
    match
      match
        match
          Effect.perform Inner_tick;
          let env_v = Effect.perform Outer_env in
          let scaled = Effect.perform (Middle_scale (env_v + 3)) in
          Effect.perform Inner_tick;
          scaled + Effect.perform Outer_env
        with
        | v -> v + 1
        | effect Inner_tick, k ->
            incr ticks;
            Effect.Deep.continue k ()
      with
      | v -> v * 2
      | effect (Middle_scale x), k -> Effect.Deep.continue k (x * 10)
    with
    | v -> v + 5
    | effect Outer_env, k -> Effect.Deep.continue k base
  in
  (total, !ticks)

let forwards_past_unrelated_inner () : int =
  match
    match
      Effect.perform Inner_tick;
      Effect.perform Unhandled_probe + 8
    with
    | v -> v * 3
    | effect Inner_tick, k -> Effect.Deep.continue k ()
  with
  | v -> v + 2
  | effect Unhandled_probe, k -> Effect.Deep.continue k 100

let () =
  let total, ticks = run_three_layers 7 in
  let forwarded = forwards_past_unrelated_inner () in
  print_endline
    (string_of_int total ^ " " ^ string_of_int ticks ^ " "
   ^ string_of_int forwarded)
