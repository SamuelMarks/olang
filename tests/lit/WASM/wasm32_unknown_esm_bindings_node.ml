(** End-to-end `wasm32-unknown-unknown` `--emit-js` ES Module & TypeScript bindings with `[@@wasm_export]` `int`, `float`, and `string` functions executed in `Node.js`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/08-runtime-representation-and-ffi.md#webassembly-uniform-64-bit-value-abi-linear-shadow-stack-gc-and-host-bindings
   REQUIRES: node, wasm-rt-unknown
   RUN: rm -rf %t_dir && mkdir -p %t_dir
   RUN: %olang --target wasm32-unknown-unknown --emit-js -O2 %s -o %t_dir/esm_guest.wasm
   RUN: %FileCheck %s --check-prefix=DTS --input-file=%t_dir/esm_guest.d.ts
   RUN: %node --input-type=module -e 'import { pathToFileURL } from "node:url"; const mod = await import(pathToFileURL(process.argv[1]).href); const logs = []; const inst = await mod.instantiate({ stdout: (s) => logs.push(s.trim()) }); const i = inst.exports.add_int63(4611686018427387000n, 903n); const f = inst.exports.affine_f64(3.5, 4.0, 2.25); const s = inst.exports.format_banner("OCaml-Wasm", 552); console.log(`init=${logs.join(",")} int63=${i} f64=${f} str=${s}`);' %t_dir/esm_guest.mjs | %FileCheck %s --check-prefix=NODE
*)

(* DTS: export interface OlangExports {
   DTS: readonly add_int63: ({{.*}}: bigint | number, {{.*}}: bigint | number) => bigint;
   DTS: readonly affine_f64: ({{.*}}: number, {{.*}}: number, {{.*}}: number) => number;
   DTS: readonly format_banner: ({{.*}}: string, {{.*}}: bigint | number) => string;

   NODE: init=esm_reactor_booted int63=4611686018427387903 f64=16.25 str=[OCaml-Wasm#552]
*)

let add_int63 (a : int) (b : int) : int = a + b [@@wasm_export "add_int63"]

let affine_f64 (x : float) (scale : float) (bias : float) : float =
  (x *. scale) +. bias
[@@wasm_export "affine_f64"]

let format_banner (label : string) (ver : int) : string =
  "[" ^ label ^ "#" ^ string_of_int ver ^ "]"
[@@wasm_export "format_banner"]

let () = print_endline "esm_reactor_booted"
