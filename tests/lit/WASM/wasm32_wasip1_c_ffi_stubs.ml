(** End-to-end `wasm32-wasip1` `<caml/*.h>` allocating C FFI stub (`CAMLparam2` + `CAMLlocal2` + `caml_callback_exn`) under `Wasmtime`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
   REQUIRES: wasmtime, wasm-rt-wasip1, wasi-sdk
   RUN: %olang --target wasm32-wasip1 -O2 %p/Inputs/wasm_c_stub.c %s -o %t.wasm
   RUN: %wasmtime run -W tail-call=y -W exceptions=y %t.wasm | %FileCheck %s
*)

(* CHECK: normal: combined=38 cb=74 tag=wasm_ffi_gc_ok
   CHECK: exn: combined=24 cb=-999 tag=wasm_ffi_gc_ok
*)

external wasm_c_pair_and_callback :
  int * string -> (int -> int) -> int * int * string
  = "olang_wasm_c_stub_pair_and_callback"

exception CallbackAbort

let make_seed (n : int) : int * string =
  (n, String.concat "_" [ "wasm"; "ffi"; "gc"; "ok" ])

let () =
  let combined_ok, cb_ok, s_ok =
    wasm_c_pair_and_callback (make_seed 24) (fun x ->
        let _garbage = Array.init 200 (fun i -> (i, i + x, "nursery_churn")) in
        Gc.minor ();
        Gc.full_major ();
        (x * 3) + 2)
  in
  Printf.printf "normal: combined=%d cb=%d tag=%s\n" combined_ok cb_ok s_ok;

  let combined_exn, cb_exn, s_exn =
    wasm_c_pair_and_callback (make_seed 10) (fun _ ->
        Gc.minor ();
        raise CallbackAbort)
  in
  Printf.printf "exn: combined=%d cb=%d tag=%s\n" combined_exn cb_exn s_exn
