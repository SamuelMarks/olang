<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# olang

![doc coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen)
![test coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen)
[![CI & Release](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml)

`olang` is an OCaml 5 (`5.0` through `5.5.2`) compiler written from scratch in Rust on top of MLIR 23 and LLVM 23. It compiles OCaml to native binaries on Linux, macOS, BSD, and Windows MSVC, and cross-compiles to WebAssembly for WASI, Node.js, and the browser.

Alongside the ahead-of-time compiler, this repository ships an 80-module standard library (`stdlib/`), a multicore/fiber/GC runtime with 41 `<caml/*.h>` C FFI headers, a GC-backed bytecode VM with an interactive REPL and time-travel debugger, a mixed C/OCaml library packager (`olang-mklib`), and platform tools (`lex`, `yacc`, `dep`, `objinfo`, `fmt`, `doc`, `lsp`). Everything in the tree is authored clean-room under `Apache-2.0 WITH LLVM-exception`.

## Quick Start

Prebuilt toolchains for Linux, macOS, Windows MSVC, and WebAssembly are attached to GitHub Releases. If you are working from a local checkout (see [Building from Source](#building-from-source)), substitute `cargo run --release -p olang-driver --` for `olang`.

```sh
# Compile and link a native executable (with DWARF / PDB debug info)
olang -O2 -g -o app lib.mli lib.ml main.ml

# Link C FFI stubs and standard system libraries
olang -O2 -o service unix.cmxa str.cmxa stubs.c main.ml

# Cross-compile to WebAssembly (WASI CLI, WASI 0.2 component, or Browser/Node ES module)
olang -O3 --target wasm32-wasip1 main.ml -o app.wasm
olang -O3 --target wasm32-wasip2 --emit-wit service.ml -o service.wasm
olang -O3 --target wasm32-unknown-unknown --emit-js web_api.ml -o web_api.wasm

# Install drop-in ocamlc / ocamlopt / ocamlmklib aliases for Dune and opam workflows
olang --install-opam-aliases ~/.local/bin
```

For quick iteration without waiting on LLVM codegen, `olang-bc` compiles to bytecode in a few milliseconds and includes a REPL and a checkpointing reverse debugger:

```sh
# Evaluate expressions interactively
olang-bc repl -e 'let sq x = x * x;; #show sq;; sq 21;;'

# Compile and run portable bytecode
olang-bc compile -o app.bc lib.ml main.ml
olang-bc run app.bc

# Step forward and backward (`backstep` / `reverse_continue`), restoring heap and stdout
olang-bc debug -e 'b fn bump; c; locals; c; rc; locals; q' app.bc
```

## Why `olang`?

**An SSA mid-end for OCaml 5.** `ocamlopt` compiles very quickly by lowering Lambda/Flambda IR straight through `Cmm` and `Mach` to target assembly, which leaves standard mid-end optimizations on the table. Modeled on [LLVM Flang](https://flang.llvm.org/), `olang` lowers typed OCaml through two MLIR dialects before handing off to LLVM 23: high-level algebraic passes (functor inlining, closure and unboxed-worker specialization, Maranget switch DAG compilation, local effect-handler fusion, float loop unboxing, and stack allocation of non-escaping values) happen first, before pointers are bit-tagged or GC write barriers are inserted. Across the 8-workload `v0.0.2` baseline in [`BENCHMARKS.md`](BENCHMARKS.md) (with [`benchmarks/suite/`](benchmarks/suite/) now expanded to 9 workloads), `olang -O3` binaries run in `0.34x` the time of `ocamlopt 5.5.2` natively (and `0.48x` under `wasmtime`).

**OCaml 5.0 through 5.5.2.** Supports deep and shallow algebraic effect handlers, multicore `Domain`s and `Atomic`s, GADTs, polymorphic variants, row-typed objects, and applicative/generative functors, along with newer language additions:
- **5.2 / 5.3**: `Dynarray`, `match ... with effect` handler arms, and UTF-8 identifiers.
- **5.4**: Labeled tuples, immutable `iarray`, interior `[@atomic]` record fields, `Pair`, `Pqueue`, and `Repr`.
- **5.5**: Polymorphic parameters, modular explicits, `let type` local generative types, `Printf.Args` / `Format.Args` (`lprintf` / `lasprintf`), `Gc.Tweak`, `Domain.count` / `Domain.self_index`, updated `String`/`Bytes` search APIs, and `OSEC-2026-21..26` runtime/stdlib hardening.

**Windows MSVC and WebAssembly without workarounds.** Emits native PE/COFF executables and CodeView `.pdb` symbols directly via the MSVC / `lld-link` toolchain on `x86_64` and `aarch64` Windows (using Win32 `FlsAlloc`/TEB fibers for effects), PIE ELF binaries on Linux/BSD (`x86_64`, `aarch64`, `riscv64`, `s390x`, `ppc64le`), Mach-O binaries on macOS, and five WebAssembly targets.

**Permissively licensed.** Every compiler crate, runtime archive, header, and `stdlib` module is written from clean-room specifications ([`specs/`](specs/)) under `Apache-2.0 WITH LLVM-exception`, so generated static objects and runtime archives can be linked freely with C, C++, and Rust projects (including cross-language ThinLTO).

## WebAssembly

`olang` supports five WebAssembly target triples:

| Target | Default Entry | Use Case |
| :--- | :--- | :--- |
| `wasm32-wasip1` | `_start` (command) | WASI Preview 1 CLI tools and server sandboxes (`wasmtime`, `wasmer`, `wazero`), including `wasi-sdk` C FFI stubs |
| `wasm32-wasip1-threads` | `_start` (command) | Multicore WASI with shared linear memory, `Domain.spawn`, `Atomic.t`, and multi-domain GC |
| `wasm32-wasip2` | `_start` (command) | WASI Preview 2 (`0.2`) Component Model binaries with `--emit-wit` `.wit` definitions |
| `wasm32-unknown-unknown` | `_initialize` (reactor) | Freestanding modules for browsers, Node.js, Deno, Bun, and Workers; pairs with `--emit-js` |
| `wasm64-unknown-unknown` | `_initialize` (reactor) | 64-bit `Memory64` freestanding modules addressing beyond `4 GiB` |

A few details worth noting if you are targeting Wasm:
- **63-bit `int` semantics are preserved.** Rather than shrinking OCaml `int` to 31 bits on `wasm32`, runtime values keep the same 64-bit tagged layout as native 64-bit platforms, so `Int.max_int`, polymorphic variant hashes, and `Marshal` payloads behave identically to native `ocamlopt`.
- **Zero-cost exceptions and SCC-scoped Asyncify.** `raise` and `try ... with` compile to native WebAssembly exception-handling tags (`--wasm-eh=native`). Local `match ... with effect` handlers fuse into plain SSA control flow; Binaryen `wasm-opt --asyncify` is only run when a program actually captures non-local continuations (`--wasm-effects=auto`) and is restricted to effect-capturing call-graph SCCs so pure recursive functions retain `return_call` tail-call optimization.
- **Tail calls and SIMD.** Curried and mutual tail recursion lowers to Wasm `return_call` / `return_call_indirect`, and unboxed `floatarray` loops vectorize to `simd128` (`f64x2`).

### Host Interop (`--emit-js` and `--emit-wit`)

Tag OCaml functions with `[@@wasm_export]` and imports with `[@@wasm_import]` to generate zero-dependency ES Module wrappers (`.mjs`), TypeScript types (`.d.ts`), and WIT interfaces (`.wit`) that marshal `string`, `bytes`, `int`, `float`, and `bool` automatically:

```ocaml
(* math_api.ml *)
external host_log : string -> unit = "host_log" [@@wasm_import "env" "log"]

let greet_and_sum (who : string) (a : int) (b : int) : string =
  let total = a + b in
  host_log ("computed for " ^ who);
  who ^ ": " ^ string_of_int total
[@@wasm_export "greetAndSum"]
```

```sh
olang -O3 -flto=thin --wasm-opt --target wasm32-unknown-unknown --emit-js --emit-wit math_api.ml -o math_api.wasm
```

```ts
import { instantiate } from "./math_api.mjs";

const app = await instantiate({
  imports: { env: { log: (msg: string) => console.info("[ocaml]", msg) } },
});
console.log(app.exports.greetAndSum("Ada", 34, 8)); // "Ada: 42"
```

### Browser & WASI Compiler Frontend (`olang-frontend-wasm`)

The pure-Rust frontend (lexer, parser, formatter, and type/effect checker, with all 80 `stdlib/*.mli` signatures embedded) also compiles to WebAssembly without LLVM, so it can run inside browser playgrounds, editors, or WASI sandboxes:

- **`olang-frontend.wasm` + `olang-frontend.{mjs,d.ts}`**: ES Module SDK exposing `check()`, `format()`, `formatSource()`, `compileCmi()`, `completeAt()`, `hoverAt()`, tokenization, and symbol dumps over an in-memory virtual filesystem.
- **`olang-check.wasm`**: Standalone `wasm32-wasip1` CLI (`wasmtime run --dir=. olang-check.wasm --json-diagnostics src/main.ml`).

## Tools Included

| Binary | What It Does |
| :--- | :--- |
| `olang` | Ahead-of-time native and WebAssembly compiler/linker driver with drop-in `ocamlopt` / `ocamlc` Dune & opam personas (`--install-opam-aliases`, `-config`, `-c`, `-a` `.cmxa`/`.cma`, `-shared` `.cmxs`, `-pack`/`-for-pack`, `-output-obj`/`-output-complete-exe`, `-I`, `-H`, `-open`, `[@@deriving]`, binary-AST `-ppx`, `.cmi`/`.ocmi` & `.cmx`/`.ocmx` & `.cmt`/`.cmti` v2 interop, 74 warning mnemonics/groups `-w`/`-warn-error`, `-O0`..`-O3`, `-flto=thin`, `-g`). |
| `olang-mklib` | Drop-in `ocamlmklib` mixed C/OCaml library packager producing static (`lib*.a` / `*.lib`), shared (`dll*.so` / `.dylib` / `.dll`), and OCaml (`.cmxa` / `.cma`) archives. |
| `olang-bc` | Unbounded GC-backed bytecode compiler (`compile` / `olangc`), portable VM with `TailCall` TCO, 80-unit `stdlib.ocma`, and C FFI (`run` / `olangrun`), interactive TTY toplevel (`repl`), and `Arc`-COW periodic-checkpoint time-travel debugger (`debug`). |
| `olang-tools` | Lexer generator (`lex`), LALR(1) + Menhir parser generator (`yacc`), dependency analyzer (`dep`), artifact inspector (`objinfo`), Wadler/Oppen AST-attached comment-preserving formatter (`fmt`), cross-referenced HTML/Markdown doc generator (`doc`), and error-recovering multi-file UTF-16 JSON-RPC Language Server with Dune / `.merlin` discovery (`lsp`). Can also be symlinked as `olang-lex`, `olang-fmt`, `olang-lsp`, etc. |
| `olang-check` | Pure-Rust typechecker, formatter, IDE query engine, and `.ocmi` interface compiler (no LLVM dependency; builds natively and for `wasm32-wasip1`). |
| `olang-fc1` | Low-level frontend driver (modeled on `clang -cc1` / `flang -fc1`) for running individual phases: `-E`, `-dump-tokens`, `-fdebug-unparse`, `-fsyntax-only`, `-fdebug-dump-symbols`, `-emit-cmi`, `-emit-cmt`, `-emit-hloml`, `-emit-oml`, and `-emit-llvm-dialect`. |
| `olang-opt` | MLIR pass runner and verifier for the `hloml` and `oml` dialects (modeled on `mlir-opt` / `fir-opt`). |
| `olang-test` | Test harness driving `llvm-lit`, 2-way and 4-way differential fuzzing against `ocamlopt`, multi-module external corpus builds, `hyperfine` benchmarks, and repository quality/coverage audits. |

Run any binary with `--help` for its full flag list.

## Building from Source

### Prerequisites

1. **Rust** (`stable`, Edition 2024) via `rustup`. [`rust-toolchain.toml`](rust-toolchain.toml) selects the pinned toolchain and components automatically.
2. **LLVM & MLIR 23** (`llvm-config`, MLIR C & IRDL libraries, `mlir-tblgen`, `FileCheck`, `lld`, and `lit`):
   - **macOS (Homebrew)**: [`.cargo/config.toml`](.cargo/config.toml) defaults to `/opt/homebrew/opt/llvm@23`:
     ```sh
     brew install llvm@23 lld@23 lit
     ```
   - **Linux**: Install LLVM/MLIR 23 (`clang-23` and `lld-23` are also needed for ThinLTO) and point `mlir-sys` at your installation:
     ```sh
     export MLIR_SYS_230_PREFIX="/path/to/llvm-23"
     export TABLEGEN_230_PREFIX="/path/to/llvm-23"
     ```
   - **Windows MSVC (`x86_64` & `aarch64`)**: Install Visual Studio 2022 Build Tools (*Desktop development with C++* + Windows 10/11 SDK) and unpack LLVM/MLIR 23 into a **path without spaces** (e.g. `C:/llvm23`, avoiding `cmd /C` space-splitting inside `tblgen`):
     ```powershell
     $env:MLIR_SYS_230_PREFIX = "C:/llvm23/Library"
     $env:TABLEGEN_230_PREFIX = "C:/llvm23/Library"
     $env:LIBCLANG_PATH       = "C:/llvm23/Library/bin"
     $env:PATH                = "C:/llvm23/Library/bin;$env:PATH"
     ```
3. **WebAssembly cross-compilation** *(optional)*:
   ```sh
   rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-wasip2 wasm32-unknown-unknown
   ```
   Install `wasi-sdk` (`WASI_SDK_PATH`) if compiling `.c` FFI stubs to WASI, Binaryen (`wasm-opt`) for post-link Wasm optimization/Asyncify, `wasm-tools` for `wasip2` components, and `wasmtime` / Node.js 22+ for running Wasm tests.
4. **Official OCaml 5.x** *(optional, `ocamlc.opt` / `ocamlopt.opt` on `PATH`)*, used only as an external black-box oracle for differential testing and benchmarks.

### Build & Test

```sh
# Build the compiler, runtime, and CLI tools
cargo build --workspace

# Optional: cross-compile the WebAssembly runtime archives and browser/WASI frontend
cargo build --release -p olang-rt \
  --target wasm32-wasip1 \
  --target wasm32-wasip1-threads \
  --target wasm32-wasip2 \
  --target wasm32-unknown-unknown
cargo build --release -p olang-frontend-wasm --lib --target wasm32-unknown-unknown
cargo build --release -p olang-frontend-wasm --bin olang-check --target wasm32-wasip1

# Run unit and integration tests across the workspace
cargo test --workspace
```

## How the Compiler Works

```text
  .ml / .mli
      │
      ▼
  olang-fc1        Lexer, parser, module/functor & HM/GADT/effect typechecker
      │            (also emits binary .cmi / .ocmi and .cmt / .cmti / .ocmt v2 artifacts)
      ▼
  hloml dialect    High-level OCaml 5 MLIR (ADTs, closures, functors, objects,
      │            deep/shallow effects, domains, atomics)
      ▼
  oml dialect      Runtime/GC MLIR (63-bit tagging, 64-bit block headers,
      │            minor bump alloc, caml_modify barriers, safepoints, fibers, FFI)
      ▼
  LLVM 23 IR   ──► Native object / executable (.exe, ELF PIE, Mach-O, .cmxa, .cmxs)
               ──► WebAssembly (.wasm + optional .mjs / .d.ts / .wit)
```

Both MLIR dialects are specified declaratively in IRDL under [`dialects/`](dialects/) and loaded at runtime into MLIR 23:

- **[`hloml`](dialects/hloml.irdl.mlir)** preserves OCaml types and algebraic structure so the mid-end can inline functors, specialize curried closures and unboxed scalar worker/wrappers, lower pattern matrices to Maranget switch DAGs, apply destination-passing `[@tail_mod_cons]`, unbox `ref` cells and float loops, fuse local effect handlers, and promote non-escaping blocks to the stack.
- **[`oml`](dialects/oml.irdl.mlir)** lowers values to OCaml 5's 64-bit word representation (`(v << 1) | 1` tagged 63-bit immediates and `[wosize:54 | color:2 | tag:8]` heap block headers) and models minor-heap bump allocation, `caml_modify` generational/SATB write barriers, safepoint polls, continuation fiber switches, and C FFI root framing explicitly in SSA before lowering to LLVM (`gc.statepoint` stackmaps and span-exact DWARF debug info on native targets; a linear-memory shadow stack on WebAssembly).
- **`olang-rt`** (`libolang_rt.a` / `olang_rt.lib`) implements per-domain `2 MiB` minor nurseries with parallel STW minor collection, a `32 KiB` BiBOP slab/bitmap major heap with concurrent mutator-paced SATB mark/sweep and evacuating `Gc.compact`, `Weak`/`Ephemeron`/finalizers, deferred-safepoint `Gc.Memprof`, growable `2 KiB` pooled continuation fibers with cross-domain migration and `sigaltstack`/VEH `Stack_overflow` recovery across `x86_64`, `aarch64`, `riscv64`, `s390x`, and `ppc64le`, `mmap`-backed `<pid>.events` `Runtime_events` rings, domain-multiplexed `Thread`, CRC-verified `Dynlink`, ASLR-safe `intext` `Marshal`, POSIX/Win32 `Unix`, and 41 `<caml/*.h>` C FFI headers.

### Repository Layout

- [`crates/`](crates/): 22 Rust crates separating syntax, typechecking, MLIR dialects/lowering, LLVM codegen, the native/Wasm runtime (`olang-rt`), bytecode VM (`olang-bc`), developer tools (`olang-tools`), browser frontend (`olang-frontend-wasm`), and test/oracle tooling.
- [`dialects/`](dialects/): IRDL definitions for `hloml` and `oml`.
- [`stdlib/`](stdlib/): 80-unit OCaml 5.5.2 standard and companion libraries (`Stdlib`, `Effect`, `Domain`, `Atomic`, `Unix`, `Str`, `Thread`, `Dynlink`, `Runtime_events`, etc.).
- [`specs/`](specs/): Clean-room language, runtime ABI, stdlib, and artifact specifications.
- [`tests/`](tests/): `llvm-lit` phase/dialect tests ([`tests/lit/`](tests/lit/), 11 suites) and 17 end-to-end OCaml 5 conformance suites ([`tests/conformance/`](tests/conformance/)).
- [`benchmarks/`](benchmarks/) & [`BENCHMARKS.md`](BENCHMARKS.md): `hyperfine` benchmark suite comparing native and `wasmtime` execution against `ocamlopt.opt 5.5.2`.

## Testing, Differential Verification & Benchmarks

To run the `llvm-lit` + `FileCheck` and conformance test suites (`199` tests across `28` suites):

```sh
cargo build --workspace
cargo run -p olang-test -- configure-lit
lit -v tests/lit.site.cfg.py
```

When an official OCaml 5.5.2 toolchain is installed on `PATH`, `olang` can be checked directly against `ocamlopt.opt` as a black box:

```sh
# Compare a program's exit code and stdout/stderr against ocamlopt.opt
cargo run -p olang-test -- diff-oracle --mode compare path/to/prog.ml

# Generate and differentially test random well-typed multi-module OCaml 5 programs
# (2-way native/WASI or 4-way across ocamlopt.opt, olang native, olang wasm32-wasip1, and olang-bc)
cargo run -p olang-test -- fuzz-gen --seed 1 --count 1000 --out-dir target/fuzz --mode compare --olang-bin target/release/olang
cargo run -p olang-test -- fuzz-gen --seed 1 --count 1000 --out-dir target/fuzz-4way --mode compare --four-way --target wasm32-wasip1 --olang-bin target/release/olang --olang-bc-bin target/release/olang-bc

# Fetch, verify SPDX licenses, and stage external multi-module test suites (multicoretests, sandmark, janestreet-base, qcheck, alcotest)
cargo run -p olang-test -- corpus fetch

# Run native or WebAssembly benchmarks against ocamlopt.opt 5.5.2 (updates BENCHMARKS.md)
./benchmarks/run_benchmarks.sh
./benchmarks/run_benchmarks.sh --wasm --warmup 2 --runs 5
```

## Contributing & Clean-Room Policy

Because upstream `ocaml/ocaml` is distributed under the LGPL, `olang` maintains a strict clean-room boundary documented in [`specs/CLEAN_ROOM_PROTOCOL.md`](specs/CLEAN_ROOM_PROTOCOL.md):

- **Do not** read, copy, translate, or paraphrase source code or `testsuite/` files from upstream `ocaml/ocaml`, or copy prose/examples from `CC-BY-SA` documentation.
- Language semantics and ABI details are implemented from [`specs/`](specs/) and verified only by running installed `ocamlc.opt` / `ocamlopt.opt` binaries as external black-box subprocesses.

The Rust workspace enforces `100%` documentation coverage, `100%` line/function/branch test coverage, SPDX license headers on all files, a single structured `OlangError` enum (no `anyhow` or dynamic error boxing), and forbids `.unwrap()`, `.expect()`, and `panic!`. Before opening a pull request, install the repository [`pre-commit`](.pre-commit-config.yaml) hooks (`pre-commit install`) or run the checks directly:

```sh
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items
cargo run -p olang-test -- spdx-audit
cargo run -p olang-test -- doc-audit
cargo run -p olang-test -- doc-shield
cargo run -p olang-test -- hygiene-audit
cargo run -p olang-test -- coverage-audit --summary-json target/llvm-cov-summary.json
cargo run -p olang-test -- test-shield --summary-json target/llvm-cov-summary.json
```

## License

Licensed under the **Apache License, Version 2.0 with LLVM Exceptions** (`Apache-2.0 WITH LLVM-exception`). See [`LICENSE`](LICENSE) and [`REUSE.toml`](REUSE.toml) for details.
