(** End-to-end `wasm32-wasip1-threads` `Domain.spawn`, `Domain.join`, `Atomic.fetch_and_add`, and OCaml 5.4 `[@atomic]` record fields under `Wasmtime`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/07-domains-atomics-and-memory-model.md#webassembly-shared-linear-memory-domains-and-atomics
   REQUIRES: wasmtime, wasm-rt-wasip1-threads
   RUN: %olang --target wasm32-wasip1-threads -O2 %s -o %t.wasm
   RUN: %wasmtime run -S threads=y -W threads=y -W shared-memory=y -W tail-call=y -W exceptions=y %t.wasm | %FileCheck %s
*)

(* CHECK: joined_sum=3998000 atomic_counter=4000
   CHECK: field_hits=4000 field_weight=10000 cas_winner=true
*)

type shared_metrics = {
  mutable hits : int [@atomic];
  mutable weight : int [@atomic];
}

let worker (id : int) (counter : int Atomic.t) (winner : int Atomic.t) (m : shared_metrics) : int =
  let _ = Atomic.compare_and_set winner 0 id in
  let local_acc = ref 0 in
  for step = 1 to 1_000 do
    let pair = (step, id) in
    let s, w = pair in
    local_acc := !local_acc + ((s * 2) - w + 1);
    ignore (Atomic.fetch_and_add counter 1);
    ignore (Atomic.Loc.fetch_and_add [%atomic.loc m.hits] 1);
    ignore (Atomic.Loc.fetch_and_add [%atomic.loc m.weight] id)
  done;
  !local_acc

let () =
  let counter = Atomic.make 0 in
  let winner = Atomic.make 0 in
  let metrics = { hits = 0; weight = 0 } in
  let domains =
    Array.init 4 (fun idx ->
        Domain.spawn (fun () -> worker (idx + 1) counter winner metrics))
  in
  let joined_sum = Array.fold_left (fun acc d -> acc + Domain.join d) 0 domains in
  let w_id = Atomic.get winner in
  let cas_ok = w_id >= 1 && w_id <= 4 in
  Printf.printf "joined_sum=%d atomic_counter=%d\n" joined_sum (Atomic.get counter);
  Printf.printf
    "field_hits=%d field_weight=%d cas_winner=%b\n"
    (Atomic.Loc.get [%atomic.loc metrics.hits])
    (Atomic.Loc.get [%atomic.loc metrics.weight])
    cas_ok
