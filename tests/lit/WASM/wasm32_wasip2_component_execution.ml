(** End-to-end `wasm32-wasip2` WASI `0.2.0` Component Model execution under `Wasmtime` and `--emit-wit` verification. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#webassembly-wasi-and-freestanding-system-semantics
   REQUIRES: wasmtime, wasm-rt-wasip2
   RUN: rm -rf %t_dir && mkdir -p %t_dir
   RUN: %olang --target wasm32-wasip2 --emit-wit -O2 %s -o %t_dir/wasip2_component.wasm
   RUN: %FileCheck %s --check-prefix=WIT --input-file=%t_dir/wasip2_component.wit
   RUN: %wasmtime run -W tail-call=y -W exceptions=y -S cli-exit-with-code=y %t_dir/wasip2_component.wasm | %FileCheck %s --check-prefix=EXEC
*)

(* WIT: // SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   WIT: package olang:wasip2-component@0.1.0;
   WIT: world wasip2-component-world {

   EXEC: wasip2_component_ok=true digest=131328
*)

let compute_component_digest (limit : int) : int =
  let tbl : (int, int) Hashtbl.t = Hashtbl.create 64 in
  for i = 1 to limit do
    Hashtbl.replace tbl (i land 31) (i * 17)
  done;
  Hashtbl.fold (fun k v acc -> acc + k + v) tbl 0

let () =
  let d = compute_component_digest 256 in
  Printf.printf "wasip2_component_ok=%b digest=%d\n" (d > 0) d
