(** Clean-room conformance suite: OCaml 5.3+ `try ... with | [exn -> ...] | effect ...` handlers. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax
   RUN: %olang_test diff-oracle --mode calibrate %s
   RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s
*)

exception Boom of int

type _ Effect.t +=
  | Ping : int -> int Effect.t
  | Flag : bool -> bool Effect.t
  | Forward_me : int -> int Effect.t

let compute_pure (do_perform : bool) (x : int) : int =
  try
    if do_perform then Effect.perform (Ping x)
    else x + 100
  with
  | effect (Ping v), k -> Effect.Deep.continue k (v + 8)

let compute_mixed (mode : int) : int =
  try
    match mode with
    | 0 -> 10
    | 1 -> raise (Boom 77)
    | 2 ->
        let n = Effect.perform (Ping 20) in
        let b = Effect.perform (Flag true) in
        if b then n + 20 else 0
    | 3 ->
        let r = Effect.perform (Ping 10) in
        raise (Boom r)
    | 4 -> Effect.perform (Ping 50)
    | _ -> Effect.perform (Forward_me 6) + Effect.perform (Ping 5)
  with
  | Boom n -> n + 1000
  | effect (Ping v), k when v < 40 ->
      1 + Effect.Deep.continue k (v + 8)
  | effect (Flag b), k ->
      Effect.Deep.continue k (not (not b))

let run_with_outer (mode : int) : int =
  match compute_mixed mode with
  | v -> v
  | effect (Ping v), k -> Effect.Deep.continue k (v * 2)
  | effect (Forward_me y), k -> Effect.Deep.continue k (y * 100)

let () =
  Printf.printf "%d %d\n" (compute_pure true 34) (compute_pure false 34);
  Printf.printf "%d %d %d %d %d %d\n"
    (run_with_outer 0)
    (run_with_outer 1)
    (run_with_outer 2)
    (run_with_outer 3)
    (run_with_outer 4)
    (run_with_outer 5)
