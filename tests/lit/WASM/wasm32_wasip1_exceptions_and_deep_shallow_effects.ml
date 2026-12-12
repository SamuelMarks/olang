(** End-to-end `wasm32-wasip1` native `WebAssembly` exception unwinding, fused local `match ... with effect`, and `Asyncify` captured `Effect.Deep` & `Effect.Shallow` continuations under `Wasmtime`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#webassembly-continuation-fibers-and-native-exception-unwinding
   REQUIRES: wasmtime, wasm-opt, wasm-rt-wasip1
   RUN: %olang --target wasm32-wasip1 -O2 %s -o %t.wasm
   RUN: %wasmtime run -W tail-call=y -W exceptions=y %t.wasm | %FileCheck %s
*)

(* CHECK: exn_caught=29 finally_ran=true
   CHECK: fused_local=480
   CHECK: deep_captured=142 discontinue_caught=91
   CHECK: shallow_steps=56
*)

exception Bail of int * string
exception Cancelled of int

type _ Effect.t += LocalRead : int Effect.t
type _ Effect.t += LocalAdd : int -> unit Effect.t
type _ Effect.t += YieldDeep : int -> int Effect.t
type _ Effect.t += YieldShallow : int -> int Effect.t

type step_state =
  | Done of int
  | Paused of int * (int, step_state) Effect.Deep.continuation

let run_native_exn_test () : int * bool =
  let finally_ran = ref false in
  let res =
    try
      Fun.protect
        ~finally:(fun () -> finally_ran := true)
        (fun () ->
          let base = 23 in
          if base > 0 then raise (Bail (base, "tag_ok")) else 0)
    with Bail (code, msg) -> code + String.length msg
  in
  (res, !finally_ran)

let run_fused_local_effects () : int =
  let state = ref 15 in
  let body =
    match
      let a = Effect.perform LocalRead in
      Effect.perform (LocalAdd 30);
      let b = Effect.perform LocalRead in
      (a * 10) + b
    with
    | v -> v + !state
    | effect LocalRead, k -> Effect.Deep.continue k (!state * 2)
    | effect (LocalAdd d), k ->
        state := !state + d;
        Effect.Deep.continue k ()
  in
  body + !state

let suspend_computation () : int =
  let a = Effect.perform (YieldDeep 10) in
  let b = Effect.perform (YieldDeep 25) in
  a + b + 2

let start_captured_deep (thunk : unit -> int) : step_state =
  Effect.Deep.match_with thunk ()
    {
      retc = (fun v -> Done v);
      exnc = raise;
      effc =
        (fun (type a) (eff : a Effect.t) ->
          match eff with
          | YieldDeep v ->
              Some
                (fun (k : (a, step_state) Effect.Deep.continuation) ->
                  Paused (v, k))
          | _ -> None);
    }

let rec drive_captured_deep (st : step_state) : int =
  match st with
  | Done final_v -> final_v
  | Paused (yielded, k) -> drive_captured_deep (Effect.Deep.continue k (yielded * 4))

let run_discontinue_test () : int =
  let st =
    start_captured_deep (fun () ->
        try Effect.perform (YieldDeep 5) + 100
        with Cancelled fallback -> fallback + 14)
  in
  match st with
  | Done v -> v
  | Paused (_, k) -> (
      match Effect.Deep.discontinue k (Cancelled 77) with
      | Done v -> v
      | Paused _ -> -1)

let rec drive_shallow
    (k : (int, int) Effect.Shallow.continuation)
    (resume_val : int) : int =
  Effect.Shallow.continue_with k resume_val
    {
      retc = (fun r -> r);
      exnc = raise;
      effc =
        (fun (type a) (eff : a Effect.t) ->
          match eff with
          | YieldShallow n ->
              Some
                (fun (k_next : (a, int) Effect.Shallow.continuation) ->
                  drive_shallow k_next ((n * 2) + 1))
          | _ -> None);
    }

let run_shallow_test () : int =
  let fib =
    Effect.Shallow.fiber (fun init ->
        let x = Effect.perform (YieldShallow (init + 4)) in
        let y = Effect.perform (YieldShallow (x + 5)) in
        x + y)
  in
  drive_shallow fib 3

let () =
  let exn_v, fin_ok = run_native_exn_test () in
  Printf.printf "exn_caught=%d finally_ran=%b\n" exn_v fin_ok;
  Printf.printf "fused_local=%d\n" (run_fused_local_effects ());
  let deep_v = drive_captured_deep (start_captured_deep suspend_computation) in
  let disc_v = run_discontinue_test () in
  Printf.printf "deep_captured=%d discontinue_caught=%d\n" deep_v disc_v;
  Printf.printf "shallow_steps=%d\n" (run_shallow_test ())
