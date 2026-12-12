(** End-to-end `wasm32-wasip1` `10,000,000`-step mutual `return_call` tail recursion and 63-bit `Int.min_int`/`Int.max_int` arithmetic under `Wasmtime`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#webassembly-uniform-64-bit-value-abi-linear-shadow-stack-gc-and-host-bindings
   REQUIRES: wasmtime, wasm-rt-wasip1
   RUN: %olang --target wasm32-wasip1 -O2 %s -o %t.wasm
   RUN: %wasmtime run -W tail-call=y -W exceptions=y %t.wasm | %FileCheck %s
*)

(* CHECK: int_size=63 word_size=64
   CHECK: min_int=-4611686018427387904 max_int=4611686018427387903
   CHECK: wrap_ok=true shift_ok=true div_ok=true
   CHECK: mutual_10m=50000005000000
*)

let rec even_tail (n : int) (acc : int) : int =
  if n <= 0 then acc
  else (odd_tail [@tailcall]) (n - 1) (acc + n)

and odd_tail (n : int) (acc : int) : int =
  if n <= 0 then acc
  else (even_tail [@tailcall]) (n - 1) (acc + n)

let () =
  Printf.printf "int_size=%d word_size=%d\n" Sys.int_size Sys.word_size;
  Printf.printf "min_int=%d max_int=%d\n" Int.min_int Int.max_int;
  let wrap_ok =
    (Sys.opaque_identity Int.max_int) + 1 = Int.min_int
    && (Sys.opaque_identity Int.min_int) - 1 = Int.max_int
  in
  let high_pos = 1 lsl 61 in
  let high_neg = -high_pos in
  let shift_ok =
    (high_pos asr 5) = (1 lsl 56)
    && (high_neg asr 5) = -(1 lsl 56)
    && ((Int.min_int lsr 62) = 1)
  in
  let big_q = Int.max_int / 7 in
  let big_r = Int.max_int mod 7 in
  let div_ok = (big_q * 7) + big_r = Int.max_int in
  Printf.printf "wrap_ok=%b shift_ok=%b div_ok=%b\n" wrap_ok shift_ok div_ok;
  let sum_10m = even_tail 10_000_000 0 in
  Printf.printf "mutual_10m=%d\n" sum_10m
