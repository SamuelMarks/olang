(** End-to-end verification of `olang-check.wasm` under `Wasmtime` and `olang_frontend_wasm.wasm` + `olang-frontend.mjs` under `Node.js`. *)
(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
   SPEC: specs/09-stdlib-and-system-libraries.md#webassembly-wasi-and-freestanding-system-semantics
   REQUIRES: wasmtime, node, olang-frontend-wasm, olang-check-wasm
   RUN: rm -rf %t_dir && mkdir -p %t_dir && cat %s > %t_dir/sample_unit.ml
   RUN: %wasmtime run --dir=%t_dir::. %olang_check_wasm --version | %FileCheck %s --check-prefix=WASI-VER
   RUN: %wasmtime run --dir=%t_dir::. %olang_check_wasm -fsyntax-only sample_unit.ml
   RUN: %wasmtime run --dir=%t_dir::. %olang_check_wasm -fdebug-unparse sample_unit.ml | %FileCheck %s --check-prefix=WASI-FMT
   RUN: %wasmtime run --dir=%t_dir::. %olang_check_wasm -emit-cmi sample_unit.ml -o sample_unit.ocmi | %FileCheck %s --check-prefix=WASI-CMI
   RUN: %node --input-type=module -e 'import { readFile } from "node:fs/promises"; import { pathToFileURL } from "node:url"; const { createOlangFrontend, cmiBytesToUint8Array } = await import(pathToFileURL(process.argv[1]).href); const fe = await createOlangFrontend(await readFile(process.argv[2])); const src = await readFile(process.argv[3], "utf8"); const chk = fe.check(src, { filename: "sample_unit.ml" }); const fmt = fe.format(src, { filename: "sample_unit.ml" }); const cmi = fe.compileCmi(src, { filename: "sample_unit.ml" }); const bytes = cmiBytesToUint8Array(cmi.cmi_artifact); const magic = new TextDecoder().decode(bytes.subarray(0, 8)); console.log(`ver=${fe.version()} chk=${chk.status} has_sig=${chk.inferred_signature.includes("val run_effect")} fmt=${fmt.status} cmi_unit=${cmi.cmi_artifact.module_name} magic=${magic}`);' %olang_frontend_mjs %olang_frontend_wasm %t_dir/sample_unit.ml | %FileCheck %s --check-prefix=NODE-FE
*)

(* WASI-VER: olang-check 0.0.2 (clean-room OCaml 5.5.2 WebAssembly frontend)
   WASI-FMT: let run_effect
   WASI-CMI: val run_effect : int -> int
   NODE-FE: ver=olang-frontend-wasm 0.0.2 chk=ok has_sig=true fmt=ok cmi_unit=Sample_unit magic=OLANGCMI
*)

type _ Effect.t += Ping : int -> int Effect.t

let run_effect (seed : int) : int =
  match Effect.perform (Ping seed) + 1 with
  | v -> v
  | effect (Ping n), k -> Effect.Deep.continue k (n * 3)
