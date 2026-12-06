(** Clean-room conformance suite: effect-free handler elision, 3-arm tail-resumptive fusion, unhandled effect forwarding, and escaped continuations. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

(** Exception carried by [Effect.Deep.discontinue] when [Abort] is handled. *)
exception Exit_with of int

(** Unused local effect testing [EffectFusionKind::EffectFreeBody] handler elision. *)
type _ Effect.t += E : int Effect.t

(** Three-operation stateful + aborting effect family testing [OneShotTailResumptive] fusion. *)
type _ Effect.t +=
  | Read : int Effect.t
  | Add : int -> unit Effect.t
  | Abort : int -> int Effect.t

(** Paired inner/outer effects testing unhandled effect forwarding past an inner fused handler. *)
type _ Effect.t +=
  | Inner_eff : int -> int Effect.t
  | Outer_eff : int -> int Effect.t

(** Non-linear suspension effect whose continuation escapes into an [option ref] cell. *)
type _ Effect.t += Suspend_escape : int -> int Effect.t

(** Executes an effect-free [match ... with effect E, k -> ...] 100,000 times inside a tight loop.
    @return Deterministic 30-bit masked accumulator across all 100,000 iterations. *)
let test_effect_free_loop () : int =
  let acc = ref 0 in
  for i = 1 to 100_000 do
    let step_val =
      match ((i * 7) lxor (i lsr 3)) land 0xff with
      | v -> v + (i land 3)
      | effect E, k -> Effect.Deep.continue k 0
    in
    acc := (!acc + step_val) land 0x3fffffff
  done;
  !acc

(** Runs a 3-effect [match body () with ...] handler where [body] performs effects through nested local helpers.
    @param init Initial integer stored in the handler [state] cell.
    @param abort_at Threshold above which the nested helper performs [Abort].
    @return Pair [(outcome, final_state)] where [outcome] negates the abort code on [Exit_with]. *)
let run_three_effect_state_machine (init : int) (abort_at : int) : int * int =
  let state = ref init in
  let read_pair_sum () : int =
    let first = Effect.perform Read in
    Effect.perform (Add 3);
    let second = Effect.perform Read in
    first + second
  in
  let advance_with_guard (step_idx : int) : int =
    let snap = read_pair_sum () in
    Effect.perform (Add (step_idx * 2));
    let updated = Effect.perform Read in
    if updated >= abort_at then Effect.perform (Abort (updated + 100))
    else snap + updated
  in
  let body () : int =
    let mut_sum = ref 0 in
    for step_idx = 1 to 6 do
      mut_sum := !mut_sum + advance_with_guard step_idx
    done;
    !mut_sum + Effect.perform Read
  in
  let outcome =
    try
      match body () with
      | v -> v
      | effect Read, k -> Effect.Deep.continue k !state
      | effect Add d, k ->
          state := !state + d;
          Effect.Deep.continue k ()
      | effect Abort code, k -> Effect.Deep.discontinue k (Exit_with code)
    with Exit_with code -> -code
  in
  (outcome, !state)

(** Exercises nested outer + inner handlers where the inner fused handler intercepts [Inner_eff]
    while forwarding unhandled [Outer_eff] cleanly to the outer fiber handler.
    @param rounds Number of outer/inner interaction rounds.
    @return Triple [(total_sum, inner_count, outer_count)]. *)
let test_nested_forwarding (rounds : int) : int * int * int =
  let inner_count = ref 0 in
  let outer_count = ref 0 in
  let total =
    match
      let acc = ref 0 in
      for r = 1 to rounds do
        let round_val =
          match
            let a = Effect.perform (Inner_eff r) in
            let b = Effect.perform (Outer_eff (a + r)) in
            let c = Effect.perform (Inner_eff (b land 31)) in
            a + b + c
          with
          | v -> v + 1
          | effect Inner_eff x, k ->
              incr inner_count;
              Effect.Deep.continue k ((x * 3) + 2)
        in
        acc := !acc + round_val
      done;
      !acc
    with
    | v -> v + 10
    | effect Outer_eff y, k ->
        incr outer_count;
        Effect.Deep.continue k ((y * 2) + 5)
  in
  (total, !inner_count, !outer_count)

(** Stores a captured continuation [k] in an [option ref], resumes it after the initial handler
    returns ([GeneralFiber]), and verifies [Effect.Continuation_already_resumed] on second resume.
    @return Quadruple [(first_return, resumed_return, second_continue_trapped, second_discontinue_trapped)]. *)
let test_nonlinear_escaped_continuation () : int * int * bool * bool =
  let saved : (int, int) Effect.Deep.continuation option ref = ref None in
  let first_return =
    match
      let resumed_val = Effect.perform (Suspend_escape 12) in
      (resumed_val * 4) + 7
    with
    | v -> v
    | effect Suspend_escape tag, k ->
        saved := Some k;
        tag + 1000
  in
  let resumed_return =
    match !saved with
    | None -> -1
    | Some k -> Effect.Deep.continue k 20
  in
  let second_continue_trapped =
    match !saved with
    | None -> false
    | Some k -> (
        try
          ignore (Effect.Deep.continue k 99);
          false
        with Effect.Continuation_already_resumed -> true)
  in
  let second_discontinue_trapped =
    match !saved with
    | None -> false
    | Some k -> (
        try
          ignore (Effect.Deep.discontinue k (Exit_with 1));
          false
        with Effect.Continuation_already_resumed -> true)
  in
  ( first_return,
    resumed_return,
    second_continue_trapped,
    second_discontinue_trapped )

(** Entry point executing all four effect fusion and forwarding conformance cases. *)
let () =
  let ef_sum = test_effect_free_loop () in
  let ok_out, ok_state = run_three_effect_state_machine 5 10_000 in
  let ab_out, ab_state = run_three_effect_state_machine 5 30 in
  let fwd_total, in_cnt, out_cnt = test_nested_forwarding 25 in
  let esc_first, esc_resumed, trap_cont, trap_disc =
    test_nonlinear_escaped_continuation ()
  in
  assert (ab_out < 0);
  assert (in_cnt = 50 && out_cnt = 25);
  assert (esc_first = 1012 && esc_resumed = 87);
  assert (trap_cont && trap_disc);
  Printf.printf
    "ef=%d ok=%d,%d abort=%d,%d fwd=%d,%d,%d esc=%d,%d,%b,%b"
    ef_sum
    ok_out
    ok_state
    ab_out
    ab_state
    fwd_total
    in_cnt
    out_cnt
    esc_first
    esc_resumed
    trap_cont
    trap_disc;
  print_newline ()
