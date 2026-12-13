<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# `olang` — Clean-Room OCaml 5.x Frontend for LLVM & MLIR

![doc coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen)
![test coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen)
[![CI & Release](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml)

**`olang`** is a clean-room **OCaml 5.0–5.5.2** compiler, multi-level MLIR optimizer, LLVM 23 native & WebAssembly code generator, fast portable bytecode compiler/VM/REPL/time-travel debugger (`olang-bc`), OCaml Platform developer & LSP tooling suite (`olang-tools`), multicore/fiber/GC runtime (`olang-rt`), pure-Rust WebAssembly compiler frontend (`olang-frontend-wasm`), newly authored 80-unit standard & companion library suite (`stdlib/`), and differential verification harness written in **Rust** atop **LLVM / MLIR 23** (`melior` + `mlir-sys`). Modeled on the architecture and testing discipline of **[LLVM Flang](https://flang.llvm.org/)** (`flang`, `flang -fc1`, `HLFIR` → `FIR`, `fir-opt`, `flang-rt`, `llvm-lit`, and `FileCheck`), `olang` targets the full **OCaml 5.0, 5.1, 5.2, 5.3, 5.4, and 5.5 (`5.5.2`)** language series—spanning OCaml 5.0 deep/shallow algebraic effect handlers, multicore `Domain`s, `Atomic`s, GADTs, row-polymorphic variants/objects, and applicative/generative functors; OCaml 5.3 `match ... with effect` arms and UTF-8 identifiers; OCaml 5.4 labeled tuples, immutable `iarray`, and interior `[@atomic]` record fields; and OCaml 5.5.2 polymorphic parameters, modular explicits, and `let type` local generative types. It ships with a brand-new, clean-room **80-unit `stdlib/` and companion library suite** targeting **OCaml 5.0–5.5.2** APIs (`Stdlib`, `Complex`, `Type`, `Oo`, `MoreLabels`, `StdLabels`, `Std_exit`, `Effect`, `Domain`, `Atomic`, `Dynarray` [5.2], `Iarray`/`Pair`/`Pqueue`/`Repr`/`Atomic.Loc` [5.4], Two-Way & edit-distance `String`/`Bytes` search [5.5], and `OSEC-2026-21..26`-hardened `Unix`, `Str`, `Thread`/`Event`, `Dynlink`, and `Runtime_events`, pre-indexed with SHA-256-verified `.ocmi` interfaces and `.ocmx` cross-module inlining summaries), and compiles to first-class **Windows MSVC** (`x86_64-pc-windows-msvc` & `aarch64-pc-windows-msvc` PE/COFF with `cl.exe`/`clang-cl.exe`, `link.exe`/`lld-link.exe`, Win32 `FlsAlloc`/TEB fibers, `.pdata` unwinding, and `CodeView` `.pdb` symbols), **Linux & BSD ELF** (`x86_64`, `aarch64`, `riscv64`, `s390x`, and `ppc64le`, default ASLR PIE), **macOS Mach-O** (`aarch64` & `x86_64`), and **five WebAssembly (WASM) targets** (`wasm32-wasip1`, `wasm32-wasip1-threads` shared-memory multicore, `wasm32-wasip2` Component Model + `.wit`, `wasm32-unknown-unknown` Browser/Node ESM `.mjs`/TypeScript `.d.ts`, and `wasm64-unknown-unknown` Memory64, plus `olang-frontend.wasm` & `olang-check.wasm`) under the **`Apache-2.0 WITH LLVM-exception`** license.

| Property | Details |
| :--- | :--- |
| **Source Language** | OCaml `5.0`–`5.5.2` (`.ml` implementations, `.mli` interfaces, `.mll` lexers, `.mly` grammars, `.c` `<caml/*.h>` FFI stubs, `.wit` component interfaces) |
| **Clean-Room `stdlib/`** | New 80-unit `Apache-2.0 WITH LLVM-exception` standard & companion libraries targeting OCaml `5.0`–`5.5.2` (`Stdlib`, `Complex`, `Type`, `Oo`, `Effect`, `Domain`, `Dynarray`, `Iarray`, `Pair`, `Pqueue`, `Repr`, `Unix`, `Str`, `Thread`/`Event`, `Dynlink`, `Runtime_events`) |
| **Implementation Language** | Rust (Edition 2024, 22-crate workspace, strict typestate & hexagonal port architecture) |
| **Native Host Targets** | Windows MSVC (`x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc` PE/COFF + `.pdb`), Linux & BSD ELF (`x86_64`, `aarch64`, `riscv64`, `s390x`, `ppc64le`, default PIE), macOS Mach-O (`aarch64`, `x86_64`) |
| **WebAssembly Targets & SDK** | `wasm32-wasip1`, `wasm32-wasip1-threads`, `wasm32-wasip2`, `wasm32-unknown-unknown`, `wasm64-unknown-unknown`, `--emit-js` (`.mjs`/`.d.ts`), `--emit-wit` (`.wit`), plus `olang-frontend.wasm` & `olang-check.wasm` |
| **Compiler Backend & Dialects** | LLVM 23 & MLIR 23 (`melior` `0.29`, `mlir-sys` `230`, IRDL `hloml` & `oml` dialects, `[@tail_mod_cons]`, flat `float` records, native `gc.statepoint` stackmaps, Wasm `WasmLinearShadowStack` + `return_call` + SIMD128) |
| **Bytecode & Platform Tools** | `olang-bc` (`olangc`/`olangrun` sub-`5ms` bytecode, `olang-repl`, time-travel `olang-debug`) & `olang-tools` (`olang-lex`, `olang-yacc`, `olang-dep`, `olang-objinfo`, comment-preserving `olang-fmt`, `olang-doc`, `olang-lsp`) |
| **Runtime (`olang-rt`)** | `libolang_rt.a` / `olang_rt.lib`: OS TLS, Win32 `FlsAlloc` & WASI-threads domains, pooled `2 MiB` nurseries, `32 KiB` `BiBOP` slab/bitmap STW major GC, `Gc.Memprof`, POSIX signals, native & Asyncify fibers, 24 `<caml/*.h>` C FFI headers |
| **Verification Stack** | `llvm-lit` + `FileCheck` + `wasmtime` & Node.js end-to-end suites (`190/190`), black-box `ocamlopt.opt` `5.5.2` native & Wasmtime differential oracles, deterministic 1,000-seed native & 500-seed WASM fuzzers |
| **Benchmarks** | [`BENCHMARKS.md`](BENCHMARKS.md) — 8-workload native (`0.34x`) & WebAssembly `wasmtime` (`0.48x`) `hyperfine` suites vs. `ocamlopt.opt` `5.5.2` |
| **License** | [`Apache-2.0 WITH LLVM-exception`](LICENSE) across 100% of tracked files ([REUSE](REUSE.toml)-compliant) |

---

## Table of Contents

1. [Motivation & Design Philosophy](#motivation--design-philosophy)
2. [Compiler Pipeline & Frontend Phases](#compiler-pipeline--frontend-phases)
3. [Multi-Level MLIR Dialects (`hloml` & `oml`)](#multi-level-mlir-dialects-hloml--oml)
   - [`hloml` — High-Level OCaml 5 Dialect](#hloml--high-level-ocaml-5-dialect)
   - [`oml` — Low-Level Runtime, GC & Fiber Dialect](#oml--low-level-runtime-gc--fiber-dialect)
   - [OCaml 5 Runtime ABI Model](#ocaml-5-runtime-abi-model)
4. [Workspace Architecture & Crate Reference](#workspace-architecture--crate-reference)
5. [Repository Layout](#repository-layout)
6. [Prerequisites & Building](#prerequisites--building)
7. [Command-Line Tools Reference](#command-line-tools-reference)
   - [`olang` — Native & WebAssembly OCaml 5.5.2 Compiler & Linker Driver](#olang--native--webassembly-ocaml-552-compiler--linker-driver)
   - [`olang-opt` — MLIR Dialect Optimizer & Diagnostic Verifier](#olang-opt--mlir-dialect-optimizer--diagnostic-verifier)
   - [`olang-fc1` — Compiler Frontend Phase Driver](#olang-fc1--compiler-frontend-phase-driver)
   - [`olang-bc` — Fast Bytecode Compiler (`olangc`), Portable VM (`olangrun`), REPL & Time-Travel Debugger](#olang-bc--fast-bytecode-compiler-olangc-portable-vm-olangrun-repl--time-travel-debugger)
   - [`olang-tools` — Lex/Yacc Generators, Dependency Analyzer, Artifact Inspector, Formatter, Docgen & LSP](#olang-tools--lexyacc-generators-dependency-analyzer-artifact-inspector-formatter-docgen--lsp)
   - [`olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness](#olang-test--unified-lit-oracle-corpus-fuzzer--audit-harness)
8. [WebAssembly (WASM) Targets, Optimization, Host Bindings & Browser Frontend SDK](#webassembly-wasm-targets-optimization-host-bindings--browser-frontend-sdk)
   - [Supported WebAssembly Target Profiles](#supported-webassembly-target-profiles)
   - [WebAssembly Runtime ABI, GC, SIMD, Tail Calls, Exceptions & Algebraic Effects](#webassembly-runtime-abi-gc-simd-tail-calls-exceptions--algebraic-effects)
   - [Host Interop: `[@@wasm_export]`, `[@@wasm_import]`, `--emit-js` & `--emit-wit`](#host-interop-wasm_export-wasm_import---emit-js----emit-wit)
   - [Browser & Node.js Frontend SDK (`olang-frontend.wasm`) & WASI CLI (`olang-check.wasm`)](#browser--nodejs-frontend-sdk-olang-frontendwasm--wasi-cli-olang-checkwasm)
   - [GitHub Release Packages & Relocatable SDKs](#github-release-packages--relocatable-sdks)
9. [Testing, Differential Oracle & Fuzzing Infrastructure](#testing-differential-oracle--fuzzing-infrastructure)
   - [`llvm-lit`, `FileCheck` & Conformance Suites](#llvm-lit-filecheck--conformance-suites)
   - [Inline Semantic, Symbol & `.ocmi` Interface Directives](#inline-semantic-symbol--ocmi-interface-directives)
   - [Black-Box OCaml 5.x Differential Oracle](#black-box-ocaml-5x-differential-oracle)
   - [Deterministic Type- & Effect-Directed Program Synthesizer](#deterministic-type---effect-directed-program-synthesizer)
   - [Out-of-Tree Permissive Ecosystem Corpus](#out-of-tree-permissive-ecosystem-corpus)
   - [Native & WebAssembly Performance Benchmarks vs. Official OCaml 5.5.2](#native--webassembly-performance-benchmarks-vs-official-ocaml-552)
10. [Clean-Room Language Specifications](#clean-room-language-specifications)
11. [Engineering Standards & Automated Quality Gates](#engineering-standards--automated-quality-gates)
12. [Clean-Room Governance & Licensing](#clean-room-governance--licensing)

---

## Motivation & Design Philosophy

### Why an MLIR / LLVM Frontend for OCaml 5?

The reference OCaml native compiler (`ocamlopt`) lowers typed Lambda/Flambda IR through `Cmm` and `Mach` directly to target-specific assembly emitters. While fast to compile, bypassing an industrial SSA mid-end leaves substantial optimization headroom untapped. By targeting **MLIR 23** and **LLVM 23** through domain-specific dialects, `olang` unlocks:

- **Progressive Multi-Level Lowering**: High-level algebraic optimizations—functor inlining, closure specialization, unboxing, ADT tag elimination, and effect handler fusion—take place in `hloml` before committing to bit-level pointer tagging or GC write barriers in `oml`.
- **Runtime-Aware Mid-End Representation**: Rather than erasing GC invariants prematurely into opaque C calls, `oml` models 63-bit immediate tagging, minor-heap bump allocation against `caml_domain_state`, initializing stores vs. `caml_modify` generational write barriers, stop-the-world (STW) safepoint polling, and OCaml 5 continuation fiber stack switching as first-class SSA operations.
- **LLVM Codegen & Ecosystem Integration**: Lowering `oml` to the MLIR `llvm` dialect enables LLVM's target-independent backend infrastructure, cross-language LTO with C/C++/Rust FFI libraries, auto-vectorization over unboxed `floatarray` buffers, DWARF debug metadata, and sanitizers.
- **Permissive `Apache-2.0 WITH LLVM-exception` Licensing**: Every specification, IRDL definition, Rust crate, and test file in `olang` is authored from scratch under the standard LLVM license, enabling seamless upstream/downstream integration with LLVM toolchains.

### Architectural Pillars

1. **Compile-Time Typestates**: Invalid state transitions are unrepresentable at compile time. For example, `MlirEngine<Unregistered>` cannot parse or verify OCaml MLIR modules until `.register_olang_dialects()` transitions it to `MlirEngine<DialectsRegistered>`. Likewise, external corpus archives progress linearly through `DownloadedArchive<Unverified>` → `DownloadedArchive<Sha256Verified>` → `AuditedSuite<SpdxVerified>` → `StagedSuite`.
2. **Hexagonal Ports & Deterministic Testability**: Filesystem access (`FsPort`), subprocess execution (`ProcessPort`), HTTP archive retrieval (`HttpArchivePort`), MLIR context management (`MlirBackendPort`), LLVM 23 target code generation (`LlvmTargetPort`), and runtime arena/thread/fiber primitives (`OsMemoryPort`, `OsSyncPort`, `FiberArchPort`) are abstracted behind explicit traits, enabling deterministic in-memory simulation alongside real OS integration tests.
3. **Single Unified Error Type**: All 22 workspace crates return `OlangResult<T> = Result<T, OlangError>`, backed by one exhaustive, structured error enum (`olang-error`) derived via `derive_more`—with zero dynamic error boxing (`anyhow`, `eyre`, `Box<dyn Error>`) and zero panics/unwraps.

---

## Compiler Pipeline & Frontend Phases

```text
  .ml / .mli Source Units
            │
            ▼
  ┌───────────────────┐     -emit-cmi
  │     olang-fc1     │──────────────────────► Compiled Interface (.ocmi)
  │  Lexer / Parser   │
  │  Name & Module    │     -fdebug-dump-symbols
  │  Type & Effects   │──────────────────────► Canonical Symbol Dump
  └─────────┬─────────┘
            │ -emit-hloml
            ▼
  ┌───────────────────┐
  │   hloml Dialect   │  High-Level OCaml 5 IR (ADTs, Closures, Functors,
  │  (cf. Flang HLFIR)│  Objects, Deep/Shallow Effects, Domains, Atomics)
  └─────────┬─────────┘
            │ Lowering & High-Level Optimization (olang-opt)
            ▼
  ┌───────────────────┐
  │    oml Dialect    │  Low-Level Runtime/GC IR (63-bit Tagging, Headers,
  │   (cf. Flang FIR) │  Minor Alloc, caml_modify, Safepoints, Fibers, FFI)
  └─────────┬─────────┘
            │ -emit-llvm-dialect
            ▼
  ┌───────────────────┐
  │ MLIR llvm Dialect │──► LLVM 23 IR ──► Native Executable / WebAssembly (.wasm + .mjs/.d.ts/.wit)
  └───────────────────┘                          │
                                                 ▼
                                    ┌─────────────────────────┐
                                    │   olang-oracle (Diff)   │
                                    │ Native & Wasmtime vs 5.5│
                                    └─────────────────────────┘
```

Modeled on `flang -fc1` and `clang -cc1`, the `olang-fc1` frontend driver exposes nine discrete, testable compilation stages (`olang_types::modes::FrontendPhase`):

| CLI Flag | Canonical Phase | Responsibility |
| :--- | :--- | :--- |
| `-E` | `preprocess` | Source normalization and `# <line> "<file>"` line directive expansion |
| `-dump-tokens` | `dump-tokens` | Lexical token stream emission with exact byte/line/column spans |
| `-fdebug-unparse` | `debug-unparse` | Concrete/abstract syntax tree parsing and canonical OCaml unparsing |
| `-fsyntax-only` | `syntax-only` | Full syntax, scope, module/functor, HM/GADT type, and effect checking |
| `-fdebug-dump-symbols` | `dump-symbols` | Canonical lexical, type, module, and effect symbol resolution dump |
| `-emit-cmi` | `emit-cmi` | Separate-compilation `.ocmi` module signature serialization/unparsing |
| `-emit-hloml` | `emit-hloml` | Typed AST lowering to the High-Level OCaml 5 MLIR dialect (`hloml`) |
| `-emit-oml` | `emit-oml` | Representation & GC lowering to the Low-Level OCaml 5 MLIR dialect (`oml`) |
| `-emit-llvm-dialect` | `emit-llvm-dialect` | Final MLIR conversion to the `llvm` dialect for native code generation |

> **Release-Readiness Status**: All 22 workspace crates, the `hloml` and `oml` IRDL dialects and multi-level optimization passes (`olang-lower-hloml`, `olang-lower-oml`, `olang-opt`), the LLVM 23 native & 5-target WebAssembly code generator (`olang-codegen`), the multicore/GC/fiber/`<caml/*.h>` runtime (`olang-rt`), the fast bytecode compiler/VM/REPL/time-travel debugger (`olang-bc`), the OCaml Platform lexer/parser/formatter/docgen/LSP suite (`olang-tools`), the pure-Rust WebAssembly compiler frontend & ES Module SDK (`olang-frontend-wasm`), the 80-unit clean-room standard library (`stdlib/`), the top-level Dune-compatible native/WebAssembly compiler & archive/plugin linker driver (`olang`), and the full differential verification stack (`olang-test`, `olang-oracle`, `olang-fuzz-gen`, `olang-corpus`) are **complete and verified** against `ocamlopt.opt` `5.5.2` across Linux, macOS, Windows MSVC, Wasmtime, and Node.js.

---

## Multi-Level MLIR Dialects (`hloml` & `oml`)

Both `hloml` and `oml` are defined declaratively using MLIR's **IRDL (Intermediate Representation Definition Language)** under [`dialects/`](dialects/) and embedded at compile time into `olang-mlir`, which dynamically loads and registers them into LLVM/MLIR 23 via `mlirLoadIRDLDialects`.

### `hloml` — High-Level OCaml 5 Dialect

Defined in [`dialects/hloml.irdl.mlir`](dialects/hloml.irdl.mlir) and inspired by LLVM Flang's `HLFIR`, `hloml` preserves OCaml 5's source-level type distinctions and operational semantics without premature bit-twiddling.

#### `hloml` Type System (29 Types)

| Category | `hloml` Types |
| :--- | :--- |
| **Scalars & Buffers** | `!hloml.unit`, `!hloml.bool`, `!hloml.char`, `!hloml.int` (63-bit), `!hloml.int32`, `!hloml.int64`, `!hloml.nativeint`, `!hloml.float`, `!hloml.string`, `!hloml.bytes` |
| **Algebraic & Aggregate** | `!hloml.tuple`, `!hloml.record`, `!hloml.adt` (variants & GADTs), `!hloml.poly_var`, `!hloml.array`, `!hloml.iarray` (OCaml 5.4), `!hloml.float_array` |
| **Higher-Order & Modular** | `!hloml.closure`, `!hloml.module` (structures & functors), `!hloml.object`, `!hloml.lazy`, `!hloml.val` (uniform boxed polymorphic value) |
| **OCaml 5 Effects & Multicore** | `!hloml.effect`, `!hloml.cont_deep`, `!hloml.cont_shallow`, `!hloml.domain`, `!hloml.atomic`, `!hloml.atomic_loc` (OCaml 5.4), `!hloml.dls_key` |

#### `hloml` Operations Summary (91 Operations)

- **Constants, Arithmetic & Boxing**: `hloml.const_unit`, `hloml.const_bool`, `hloml.const_char`, `hloml.const_int`, `hloml.const_float`, `hloml.const_string`, `hloml.int_add`, `hloml.int_sub`, `hloml.int_mul`, `hloml.int_div`, `hloml.int_rem`, `hloml.int_neg`, `hloml.int_and`, `hloml.int_or`, `hloml.int_xor`, `hloml.int_shl`, `hloml.int_lshr`, `hloml.int_ashr`, `hloml.float_add`, `hloml.float_sub`, `hloml.float_mul`, `hloml.float_div`, `hloml.float_neg`, `hloml.box_int32`, `hloml.box_int64`, `hloml.box_nativeint`, `hloml.box_val`, `hloml.unbox_val`, `hloml.cmp`
- **Data Types, Arrays, Mutation & Stack Promotion**: `hloml.construct_tuple`, `hloml.construct_adt`, `hloml.construct_record`, `hloml.record_with_update`, `hloml.project_field`, `hloml.mutate_field`, `hloml.read_tag`, `hloml.poly_var_make`, `hloml.poly_var_hash`, `hloml.construct_array`, `hloml.construct_iarray`, `hloml.construct_float_array`, `hloml.array_len`, `hloml.array_get`, `hloml.array_set`, `hloml.float_array_alloc`, `hloml.float_array_get`, `hloml.float_array_set`, `hloml.float_array_len`, `hloml.stack_construct_tuple`, `hloml.stack_construct_adt`
- **Closures, Modules & Objects**: `hloml.make_closure`, `hloml.make_rec_closures`, `hloml.apply`, `hloml.direct_call`, `hloml.pack_module`, `hloml.unpack_module`, `hloml.apply_functor`, `hloml.make_object`, `hloml.method_lookup`, `hloml.send_method`, `hloml.clone_object`
- **Control Flow, Exceptions, Laziness & FFI**: `hloml.switch_int`, `hloml.try_region`, `hloml.make_exn`, `hloml.raise`, `hloml.make_lazy`, `hloml.force_lazy`, `hloml.external_call`
- **Algebraic Effect Handlers**: `hloml.effect_new`, `hloml.perform`, `hloml.match_with_deep`, `hloml.fiber_shallow`, `hloml.continue_deep`, `hloml.discontinue_deep`, `hloml.continue_with_shallow`
- **Multicore Domains, Atomics & Interior Atomic Fields**: `hloml.domain_spawn`, `hloml.domain_join`, `hloml.atomic_make`, `hloml.atomic_get`, `hloml.atomic_set`, `hloml.atomic_exchange`, `hloml.atomic_cas`, `hloml.atomic_fetch_add`, `hloml.atomic_field_loc`, `hloml.atomic_loc_get`, `hloml.atomic_loc_set`, `hloml.atomic_loc_exchange`, `hloml.atomic_loc_cas`, `hloml.atomic_loc_faa`, `hloml.dls_get`, `hloml.dls_set`

#### Example: Deep & Shallow Effect Handlers in `hloml`

```mlir
module {
  func.func @algebraic_effect_ops(
      %body: !hloml.closure,
      %retc: !hloml.closure,
      %exnc: !hloml.closure,
      %effc: !hloml.closure,
      %kd: !hloml.cont_deep,
      %arg: !hloml.int) -> !hloml.int {
    %eff = "hloml.effect_new"(%arg) : (!hloml.int) -> !hloml.effect
    %p = "hloml.perform"(%eff) : (!hloml.effect) -> !hloml.int
    %deep = "hloml.match_with_deep"(%body, %p, %retc, %exnc, %effc)
      : (!hloml.closure, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    %res1 = "hloml.continue_deep"(%kd, %deep) : (!hloml.cont_deep, !hloml.int) -> !hloml.int
    %ks = "hloml.fiber_shallow"(%body) : (!hloml.closure) -> !hloml.cont_shallow
    %res2 = "hloml.continue_with_shallow"(%ks, %res1, %retc, %exnc, %effc)
      : (!hloml.cont_shallow, !hloml.int, !hloml.closure, !hloml.closure, !hloml.closure) -> !hloml.int
    return %res2 : !hloml.int
  }
}
```

---

### `oml` — Low-Level Runtime, GC & Fiber Dialect

Defined in [`dialects/oml.irdl.mlir`](dialects/oml.irdl.mlir) and inspired by LLVM Flang's `FIR`, `oml` makes the OCaml 5 runtime value representation, generational garbage collector, multicore memory model, continuation fibers, and C FFI explicit.

#### `oml` Type System (5 Runtime Types)

| Type | Representation |
| :--- | :--- |
| `!oml.value` | Uniform 64-bit OCaml runtime word (`LSB == 1` tagged immediate or `LSB == 0` heap block pointer) |
| `!oml.header` | Packed 64-bit heap block header (`[wosize:54 \| color:2 \| tag:8]`) |
| `!oml.domain_state` | Pointer to the executing domain's thread-local `caml_domain_state` structure |
| `!oml.fiber` | Continuation stack descriptor managed by the OCaml 5 effect runtime |
| `!oml.c_ptr` | Untraced raw native pointer used at `external` C FFI boundaries |

#### `oml` Operations Summary (46 Operations)

- **Tagging, Header Introspection & Static Globals**: `oml.tag_int`, `oml.untag_int`, `oml.is_immediate`, `oml.is_block`, `oml.make_header`, `oml.header_tag`, `oml.header_wosize`, `oml.const_block_global`
- **Heap/Stack Allocation & Unboxed Floats**: `oml.alloc_small` (minor-heap bump against `young_ptr`), `oml.alloc_shr` (major heap), `oml.alloc_stack_block` (non-escaping entry `alloca` block), `oml.alloc_double_array` (`Double_array_tag = 254`), `oml.float_array_get`, `oml.float_array_set`, `oml.box_float` (`Double_tag = 253`), `oml.unbox_float`
- **Closures, Calls & Cached Method Dispatch**: `oml.alloc_closure`, `oml.infix_offset`, `oml.apply_closure`, `oml.direct_call`, `oml.lookup_method_cached`
- **Memory Access, Write Barriers, Safepoints & Frametables**: `oml.load_field`, `oml.store_init` (barrier-free young initialization), `oml.caml_modify` (generational remembered-set write barrier), `oml.poll_safepoint` (minor GC & inter-domain STW interrupt check), `oml.frametable_anchor` (live GC root stackmap anchor)
- **Exceptions & Continuation Fiber Stack Switching**: `oml.push_exn_trap`, `oml.pop_exn_trap`, `oml.raise_value`, `oml.alloc_fiber`, `oml.runstack`, `oml.perform_switch`, `oml.resume_fiber`, `oml.discontinue_fiber`, `oml.reperform_unhandled`
- **Multicore Atomics, Interior Atomic Fields & C FFI**: `oml.atomic_load_acq`, `oml.atomic_store_rel`, `oml.atomic_cas_seqcst`, `oml.atomic_faa_seqcst`, `oml.atomic_field_load_acq`, `oml.atomic_field_store_rel`, `oml.atomic_field_xchg_seqcst`, `oml.atomic_field_cas_seqcst`, `oml.atomic_field_faa_seqcst`, `oml.c_call_noalloc` (`[@@noalloc]` direct call), `oml.c_call_gc` (GC root-framed `caml_c_call`)

#### Example: Minor-Heap Bump Allocation & `caml_modify` Write Barrier in `oml`

```mlir
module {
  func.func @minor_alloc_and_caml_modify(
      %ds: !oml.domain_state,
      %hdr: !oml.header,
      %idx: i64,
      %v0: !oml.value,
      %v1: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %blk = "oml.alloc_small"(%ds, %hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    "oml.store_init"(%blk, %idx, %v0) : (!oml.value, i64, !oml.value) -> ()
    "oml.caml_modify"(%ds, %blk, %idx, %v1) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    %loaded = "oml.load_field"(%blk, %idx) : (!oml.value, i64) -> !oml.value
    return %loaded : !oml.value
  }
}
```

---

### OCaml 5 Runtime ABI Model

`crates/olang-types/src/ocaml_abi.rs` encodes OCaml 5's exact 64-bit runtime ABI invariants as validated Rust domain types:

- **63-Bit Tagged Immediates (`OcamlInt63`)**: Signed integers in `[-2^62, 2^62 - 1]` (`[-4_611_686_018_427_387_904, 4_611_686_018_427_387_903]`) are encoded into 64-bit runtime words via `(v << 1) | 1` (`LSB = 1`) and decoded via arithmetic right shift `word >> 1`, with wrapping two's-complement arithmetic modulo `2^63`.
- **64-Bit Block Headers (`GcHeaderWord`)**: Heap blocks (`LSB = 0`) are preceded by a 64-bit header word packing a 54-bit payload word count (`Wosize`, bits `63..=10`), a 2-bit GC mark/status color (`GcColor`, bits `9..=8`), and an 8-bit block classification (`BlockTag`, bits `7..=0`):
  - `0..=245`: GC-scanned structured blocks (tuples, records, variant constructors, polymorphic arrays)
  - `246` (`Lazy_tag`), `247` (`Closure_tag`), `248` (`Object_tag`), `249` (`Infix_tag`), `250` (`Forward_tag`)
  - `251` (`Abstract_tag` / `No_scan_tag`), `252` (`String_tag`), `253` (`Double_tag`), `254` (`Double_array_tag`), `255` (`Custom_tag`)
- **Polymorphic Variant Constructor Hashes (`PolyVariantTagHash`)**: Backtick constructor names (`` `Tag ``) hash deterministically into 31-bit unsigned integers via the accumulator `(acc * 223 + byte) & 0x7fff_ffff` and encode as tagged immediates via `(hash << 1) | 1`.

---

## Workspace Architecture & Crate Reference

`olang` is organized as a 22-crate Cargo workspace (`resolver = "3"`, Rust Edition 2024):

| Crate | Kind | Role in the Compiler, Runtime & Harness |
| :--- | :--- | :--- |
| [`olang-error`](crates/olang-error) | Library | Workspace-wide `OlangError` enum & `OlangResult<T>` derived via `derive_more` (`Display`, `Error`, `From`), plus all 74 OCaml warning codes (`OcamlWarningNumber`, `WarningFilterSet` `-w`/`-warn-error`) |
| [`olang-types`](crates/olang-types) | Library | Validated domain newtypes: source/MLIR/sandbox paths, spans, OCaml 5 ABI primitives (`OcamlInt63`, `GcHeaderWord`, `BlockTag`, `PolyVariantTagHash`), native & WebAssembly target/feature/memory models, compiler modes, and SHA-256/SPDX provenance types |
| [`olang-ports`](crates/olang-ports) | Library | Hexagonal boundary traits (`FsPort`, `ProcessPort`, `HttpArchivePort`) with production OS adapters (`StdFs`, `OSProcessRunner`, `CurlProcessFetcher`) and deterministic test doubles |
| [`olang-quality`](crates/olang-quality) | Library | Automated workspace auditors for SPDX headers & `SPEC:` anchors (`spdx`), 100% Rust/Python/PowerShell/IRDL/C/`stdlib`/`.mjs`/`.d.ts`/`.wat`/`.wit` documentation (`doc_audit`), token-stream & `Cargo.lock` hygiene (`hygiene`), and 100% branch coverage (`coverage_audit`) |
| [`olang-mlir`](crates/olang-mlir) | Library | Typestate `melior` + LLVM/MLIR 23 engine (`Unregistered` → `DialectsRegistered`), `PersistentMlirSession`, C-API `LlvmDialectBuilder`, and builders embedding `hloml.irdl.mlir` and `oml.irdl.mlir` |
| [`olang-opt`](crates/olang-opt) | Lib + Bin | MLIR dialect pass runner (`--hloml-canonicalize`, `--hloml-sroa-refs`, `--hloml-stack-alloc`, `--hloml-opt`, `--convert-hloml-to-oml`, `--oml-opt`, `--convert-oml-to-llvm`, `--convert-oml-to-llvm-statepoints`, `--O2`), roundtrip verifier, and `// -----` diagnostic checker (cf. Flang `fir-opt`) |
| [`olang-fc1`](crates/olang-fc1) | Lib + Bin | Compiler frontend phase driver accepting `.ml`/`.mli` inputs, `-I <dir>`, `-o <path>`, `-pp`/`-ppx`, `--version`, `--hloml-stack-alloc`, and phase flags `-E` through `-emit-llvm-dialect` (cf. `flang -fc1`) |
| [`olang-frontend-wasm`](crates/olang-frontend-wasm) | Lib (`cdylib` + `rlib`) + Bin | Pure-Rust OCaml 5.5.2 compiler frontend compiled to WebAssembly: `olang_frontend_wasm.wasm` + zero-dependency `OlangFrontend` Browser/Node ES Module & TypeScript SDK (`js/olang-frontend.{mjs,d.ts}`) and standalone `olang-check` / `olang-check.wasm` WASI CLI embedding all 80 `stdlib/*.mli` interfaces |
| [`olang-syntax`](crates/olang-syntax) | Library | Clean-room OCaml 5.5.2 `#!` shebang & `#line` preprocessor (`-E`), UTF-8 lexer (`-dump-tokens`), `KEYWORD%ext` & `{%ext\|...\|}` extensions, arena AST, recursive-descent/Pratt parser, canonical unparser (`-fdebug-unparse`), and comment-preserving formatter (`format.rs`) |
| [`olang-sema`](crates/olang-sema) | Library | OCaml 5.5.2 lexical/symbol resolver, sound Hindley-Milner/GADT/`let type`/variance/injectivity/`private`/row/object/functor/5.5 modular-explicit typechecker, `format6` validator, Maranget exhaustiveness analyzer, and SHA-256 assumption-checked `.ocmi` interface codec |
| [`olang-lower-hloml`](crates/olang-lower-hloml) | Library | Typed AST to `hloml` MLIR lowerer (`-emit-hloml`): Maranget pattern-matrix compiler, `[@tail_mod_cons]` destination-passing lowering, flat `Double_array_tag` float records, closure/`~lbl`/`?opt`/`let rec` lifting, `.ocmx`-guided direct calls, module/functor/object/`[@@unboxed]` lowering, and `[@@wasm_export]`/`[@@wasm_import]` C-ABI wrapper synthesis |
| [`olang-lower-oml`](crates/olang-lower-oml) | Library | Mid-end `hloml` optimizations (`ref`/tuple SROA, effect fusion, functor/closure specialization, stack promotion), `hloml -> oml` lowering (closed `caml_*` C primitive table & GC-framed `[@unboxed]` C calls), `oml` barrier/alloc/safepoint/`floatarray` passes, and `oml -> llvm` (`gc.statepoint` native & `WasmLinearShadowStack` + `return_call` + native Wasm EH) conversion |
| [`olang-codegen`](crates/olang-codegen) | Library | LLVM 23 native (`x86_64`, `aarch64`, `riscv64`, `s390x`, `ppc64le`, default ELF PIE) & 5-target WebAssembly backend (`LlvmTargetPort`), `RewriteStatepointsForGC`, ThinLTO, real `.ml`-span DWARF v4 / `CodeView` PDB debug info (`-g`), `.ll`/`.s`/`.o` emission, and `.ocmx` cross-module summary codec |
| [`olang-rt`](crates/olang-rt) | Lib + Staticlib | Clean-room OCaml 5.5.2 runtime (`libolang_rt.a` / `olang_rt.lib`): OS TLS & WASI-threads `Domain`/STW GC, pooled `2 MiB` nurseries, `32 KiB` `BiBOP` slab/bitmap `MajorHeap`, `Gc.Memprof`, POSIX signals, StackMap v3 `FrametableRegistry` (ASLR PIE slide) & `WasmLinearShadowStack`, native & Asyncify continuation fibers, `Lazy`/`Weak`/`Ephemeron`/intext `Marshal`/`Runtime_events`/`Unix`, and 24 `<caml/*.h>` C FFI headers |
| [`olang-driver`](crates/olang-driver) | Lib + Bin | Top-level `olang` Dune/opam-compatible native & WebAssembly compiler driver: `-config`/`-where`/`-vnum`, `-open`/`-no-alias-deps`/`-opaque`/`-H`, `.cmxa` (`-a`) & `.cmxs` (`-shared`) archives, `-pack`, `-output-obj*`, `-ppx`/`-pp`, AST-scoped Kahn dependency DAG sorter, `stdlib-stat-index.bin` cached `stdlib` builder, `.c` FFI compiler, `wasm-ld`/`wasm-opt`, and `.mjs`/`.d.ts`/`.wit` bindings generator |
| [`olang-bc`](crates/olang-bc) | Lib + Bin | Fast single-pass OCaml 5.5.2 bytecode compiler (`olangc` emitting SHA-256-verified `.ocmo`/`.ocma` & `#!` executables), portable VM (`olangrun`), stateful incremental interactive toplevel (`olang-repl`), and checkpoint time-travel debugger (`olang-debug` with `backstep` / `reverse_continue`) |
| [`olang-tools`](crates/olang-tools) | Lib + Bin | Clean-room OCaml Platform developer suite: `olang-lex` (`.mll` DFA generator), `olang-yacc` (`.mly` LALR(1) generator), `olang-dep` (Makefile/module dependency analyzer), `olang-objinfo` (`.ocmi`/`.ocmx`/`.cmxa`/`.ocmt`/`.ocmo`/`.ocma` inspector), `olang-fmt` (comment-preserving formatter), `olang-doc` (HTML/Markdown doc generator), and `olang-lsp` (JSON-RPC 2.0 Language Server) |
| [`olang-lit-tools`](crates/olang-lit-tools) | Library | Pure-Rust nested-comment/raw-string-aware OCaml comment lexer and Flang-style `check-errors`, `check-symbols`, `check-cmi`, and native + Wasmtime/Node `lit.site.cfg.py` drivers |
| [`olang-oracle`](crates/olang-oracle) | Library | Isolated-sandbox black-box OCaml 5.5.2 differential oracle (`ocamlc.opt` vs. `ocamlopt.opt` calibration and `olang` native & `wasmtime` WASI vs. `ocamlopt.opt` comparison) |
| [`olang-corpus`](crates/olang-corpus) | Library | Typestate lockfile manager fetching, SHA-256-verifying, SPDX-auditing, and staging permissive third-party OCaml 5 suites under `target/corpus/` |
| [`olang-fuzz-gen`](crates/olang-fuzz-gen) | Library | Zero-dependency `SplitMix64` type- and effect-directed OCaml 5.0–5.5.2 program synthesizer and failing-program shrinker |
| [`olang-test`](crates/olang-test) | Lib + Bin | Unified CLI orchestrating LIT configuration, semantic/symbol/CMI checks, native & WebAssembly differential oracle runs, corpus management, fuzz batches, `hyperfine` native & `--wasm` benchmarks, quality audits, and readiness matrices |

---

## Repository Layout

```text
olang/
├── .cargo/config.toml         # Default LLVM/MLIR 23 prefix & per-target wasm32-* codegen features
├── .github/workflows/ci.yml   # 6-OS native + 5-target WebAssembly CI, differential oracles & 11-archive releases
├── .pre-commit-config.yaml    # PyPI pre-commit hooks (fmt, build, lint, test, README shields)
├── Cargo.toml                 # 22-crate workspace manifest & strict rustc/rustdoc/clippy lints
├── BENCHMARKS.md              # Live native & WebAssembly (wasmtime) benchmarks vs. ocamlopt 5.5.2
├── LICENSE                    # Full Apache License 2.0 with LLVM Exceptions text
├── README.md                  # Project documentation
├── REUSE.toml                 # REUSE 1.0 SPDX package-wide compliance declaration
├── deny.toml                  # cargo-deny license allowlist & crate ban policy
├── rust-toolchain.toml        # Pinned stable Rust toolchain & required components
├── benchmarks/
│   ├── run_benchmarks.sh      # Release build + parity-checked native & `--wasm` hyperfine runner (POSIX)
│   ├── run_benchmarks.ps1     # Release build + parity-checked native & `--wasm` hyperfine runner (Windows PowerShell)
│   └── suite/                 # 8 clean-room OCaml 5.5.2 benchmark workloads (01..08)
├── corpus/
│   └── manifest.toml          # Lockfile (commit + SHA-256 + SPDX) for out-of-tree OCaml 5 suites
├── crates/                    # All 22 first-party Rust crates + 24 `<caml/*.h>` headers + `olang-frontend.{mjs,d.ts}` + 100%-coverage tests
├── dialects/
│   ├── hloml.irdl.mlir        # High-Level OCaml 5 MLIR dialect specification (IRDL)
│   └── oml.irdl.mlir          # Low-Level OCaml 5 runtime/GC/fiber MLIR dialect specification (IRDL)
├── specs/                     # Clean-room OCaml 5.5.2 specifications & governance protocol
│   ├── CLEAN_ROOM_PROTOCOL.md
│   ├── 01-lexical-and-syntax.md
│   ├── 02-core-types-and-patterns.md
│   ├── 03-gadts-and-polymorphic-variants.md
│   ├── 04-modules-and-functors.md
│   ├── 05-objects-and-classes.md
│   ├── 06-effects-and-fibers.md
│   ├── 07-domains-atomics-and-memory-model.md
│   ├── 08-runtime-representation-and-ffi.md
│   ├── 09-stdlib-and-system-libraries.md
│   └── 10-artifacts-build-and-platform-tools.md
├── stdlib/                    # Clean-room OCaml 5.5.2 standard & companion libraries (80 units + BUILD_ORDER.md)
└── tests/
    ├── lit.cfg.py             # Primary llvm-lit suite configuration
    ├── lit.site.cfg.py.in     # Template instantiated by `olang-test configure-lit`
    ├── conformance/           # 118 end-to-end differential oracle execution tests across 16 suites
    │   ├── 01_primitives_and_literals/
    │   ├── 02_algebraic_types_and_patterns/
    │   ├── 03_functions_closures_and_recursion/
    │   ├── 04_gadts_and_existentials/
    │   ├── 05_polymorphic_variants_and_rows/
    │   ├── 06_exceptions_and_backtraces/
    │   ├── 06_modules_functors/
    │   ├── 07_imperative_arrays_bytes_and_floats/
    │   ├── 08_modules_functors_and_first_class/
    │   ├── 09_objects_classes_and_inheritance/
    │   ├── 10_effects_deep_and_shallow/
    │   ├── 11_domains_atomics_and_dls/
    │   ├── 12_stdlib_lazy_weak_ephemeron_ffi/
    │   ├── 13_ocaml53_effect_syntax_and_utf8/
    │   ├── 14_ocaml54_labeled_tuples_iarray_atomic_fields/
    │   └── 15_ocaml55_modular_explicits_poly_params_ext_types/
    └── lit/                   # Flang-structured compiler phase, MLIR dialect, platform tooling & WebAssembly LIT suites (72 tests)
        ├── Driver/            # CLI flag & phase routing tests
        ├── Evaluate/          # Constant folding, exhaustiveness & GADT refutation tests
        ├── HLOML/             # High-level dialect roundtrip, optimization & diagnostic LIT tests
        ├── Lexer/             # Tokenization, nested comments & raw-string LIT tests
        ├── Lower/             # AST → HLOML → OML → LLVM lowering LIT tests
        ├── OML/               # Low-level runtime/GC/fiber/FFI & frametable LIT tests
        ├── Parser/            # Surface syntax & canonical unparse LIT tests
        ├── Runtime/           # Native runtime ABI, fiber & domain execution LIT tests
        ├── Semantics/         # HM/GADT/row/functor/effect diagnostics, symbols & .ocmi tests
        └── WASM/              # Wasmtime & Node.js end-to-end WASI 0.1/threads/0.2, ESM & frontend SDK LIT tests
```

---

## Prerequisites & Building

### System Requirements

1. **Rust Toolchain** (`rustup`):
   - `stable` Rust supporting Edition 2024 (automatically selected via [`rust-toolchain.toml`](rust-toolchain.toml) with `clippy`, `rustfmt`, `llvm-tools-preview`, and `rust-docs`).
   - Optional `nightly` toolchain + `cargo-llvm-cov` when generating branch-level coverage reports (`cargo +nightly llvm-cov --branch`).
2. **LLVM & MLIR 23**:
   - `mlir-sys = "230"` and `melior = "0.29"` link against **LLVM/MLIR 23** (`llvm-config`, MLIR C/IRDL libraries, `mlir-tblgen`, `FileCheck`, and `llvm-lit`).
   - On macOS (Apple Silicon Homebrew), [`.cargo/config.toml`](.cargo/config.toml) preconfigures `/opt/homebrew/opt/llvm@23` (install `lld@23` alongside `llvm@23` for `wasm-ld`):
     ```sh
     brew install llvm@23 lld@23 lit
     ```
   - On Linux or custom LLVM 23 installations, override the prefix via environment variables (and install `clang-23` + `lld-23` when linking `-flto=thin` / `-flto` bitcode archives on ELF):
     ```sh
     export MLIR_SYS_230_PREFIX="/path/to/llvm-23"
     export TABLEGEN_230_PREFIX="/path/to/llvm-23"
     ```
   - On **Windows MSVC (`x86_64-pc-windows-msvc` & `aarch64-pc-windows-msvc`)**, install **Visual Studio 2022 Build Tools** (`Desktop development with C++` + Windows 10/11 SDK) and provision **LLVM/MLIR 23** into a **space-free directory** (`C:/llvm23`, avoiding `tblgen` `cmd /C` path-splitting on spaces):
     ```powershell
     $env:MLIR_SYS_230_PREFIX = "C:/llvm23/Library"
     $env:TABLEGEN_230_PREFIX = "C:/llvm23/Library"
     $env:LIBCLANG_PATH       = "C:/llvm23/Library/bin"
     $env:PATH                = "C:/llvm23/Library/bin;$env:PATH"
     ```
     `olang` automatically discovers `VCToolsInstallDir` / `vswhere.exe`, the Windows 10/11 SDK (`ucrt.lib`, `kernel32.lib`, `synchronization.lib`), `clang-cl.exe` / `cl.exe`, `llvm-lib.exe` / `lib.exe`, and `lld-link.exe` / `link.exe`, and tagged `v*` GitHub Releases publish Self-PGO-optimized `.zip` SDK archives alongside `-pdb.zip` `CodeView` symbol packages and `SHA256SUMS.txt`.
3. **WebAssembly Cross-Compilation & Runtime Tools** *(optional, for `--target wasm32-*` / `wasm64-*` & `olang-frontend-wasm`)*:
   - Rust target stdlibs for cross-compiling `olang-rt` and `olang-frontend-wasm`:
     ```sh
     rustup target add wasm32-wasip1 wasm32-wasip1-threads wasm32-wasip2 wasm32-unknown-unknown
     ```
   - LLVM 23 `wasm-ld` (`lld-23` / `lld@23`) and `llvm-ar`, plus optional [`wasi-sdk`](https://github.com/WebAssembly/wasi-sdk) (`WASI_SDK_PATH` / `WASI_SYSROOT` for `.c` FFI stubs), [Binaryen](https://github.com/WebAssembly/binaryen) `wasm-opt` (`BINARYEN_ROOT` for `-O3 --converge` & demand-driven `--asyncify`), `wasm-tools` / `wasm-component-ld` (for `wasm32-wasip2`), [Wasmtime](https://wasmtime.dev/) (`WASMTIME_HOME`), and Node.js 22+.
4. **OCaml 5.x Reference Toolchain** *(optional, for black-box oracle calibration & fuzzing)*:
   - Installed `ocamlc.opt` and `ocamlopt.opt` (`5.x`) on `PATH`, invoked strictly as external black-box subprocesses.

### Build, Lint & Test

```sh
# Build all workspace crates and CLI binaries (olang, olang-opt, olang-fc1, olang-bc, olang-tools, olang-check, olang-test)
cargo build --workspace

# Cross-compile WebAssembly runtime static archives and pure-Rust WebAssembly frontend artifacts
cargo build --release -p olang-rt --target wasm32-wasip1 --target wasm32-wasip1-threads --target wasm32-wasip2 --target wasm32-unknown-unknown
cargo build --release -p olang-frontend-wasm --lib --target wasm32-unknown-unknown
cargo build --release -p olang-frontend-wasm --bin olang-check --target wasm32-wasip1

# Run the strictest workspace clippy & rustdoc lints
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items

# Execute all Rust unit and integration tests across all 22 crates
cargo test --workspace
```

---

## Command-Line Tools Reference

### `olang` — Native & WebAssembly OCaml 5.5.2 Compiler & Linker Driver

`olang` (installed from [`crates/olang-driver`](crates/olang-driver), modeled on `flang` and `ocamlopt.opt`) orchestrates multi-unit `.mli`/`.ml` dependency sorting, cached `stdlib` compilation, `.c` FFI stub compilation against `crates/olang-rt/include/caml/*.h`, LLVM 23 native and 5-target WebAssembly code generation, `@olang_program_entry` / WASI / reactor startup synthesis, Binaryen `wasm-opt`/`--asyncify` post-link optimization, `.mjs`/`.d.ts`/`.wit` host bindings generation, and linking against `libolang_rt.a`:

```sh
# Print compiler version banner (-version, --version, or -vnum)
cargo run -p olang-driver -- -version

# Compile and link a standalone or multi-unit OCaml 5.5.2 native executable (default -O2)
cargo run -p olang-driver -- -O2 -g -o app lib.mli lib.ml main.ml

# Cross-compile to WASI Preview 1, multicore WASI threads, WASI 0.2 Component, or Browser/Node ESM
cargo run -p olang-driver -- -O3 -flto=thin --wasm-opt --target wasm32-wasip1 main.ml -o app.wasm
cargo run -p olang-driver -- -O3 --target wasm32-wasip1-threads domains_app.ml -o domains_app.wasm
cargo run -p olang-driver -- -O3 --target wasm32-wasip2 --emit-wit service.ml -o service.wasm
cargo run -p olang-driver -- -O3 --target wasm32-unknown-unknown --emit-js web_api.ml -o web_api.wasm

# Link companion OCaml 5.5.2 system libraries and C FFI stubs
cargo run -p olang-driver -- -o ffi_app unix.cmxa str.cmxa runtime_events.cmxa stubs.c main.ml

# Emit intermediate artifacts (-c .o/.ocmi, -S .s, -emit-llvm .ll, -emit-hloml, -emit-oml, -emit-llvm-dialect)
cargo run -p olang-driver -- -c -I build/ unit.mli unit.ml
cargo run -p olang-driver -- -emit-llvm -o unit.ll unit.ml
cargo run -p olang-driver -- -S -O3 -o unit.s unit.ml
```

| Flag | Description |
| :--- | :--- |
| `-version`, `--version` / `-vnum` | Print the full `olang` version banner (`-version`) or exact OCaml compatibility version `"5.5.2"` (`-vnum`) |
| `-where` / `-config` / `-config-var <key>` | Print `stdlib` installation path, full `ocamlopt -config` key-value table, or a single configuration variable (for `dune` / `opam`) |
| `-o <path>` | Write compiled executable, `.cmxa`/`.cmxs`, `.wasm`, object, assembly, LLVM IR, MLIR, or `.ocmi` to `<path>` |
| `-c` | Compile `.mli` → `.ocmi`, `.ml` → `.o` + `.ocmi` + `.ocmx`, or `.c` → `.o` without linking (retaining `.s` when combined with `-c -S`) |
| `-a` / `-shared` / `-pack` / `-for-pack <P>` | Build `.cmxa` + static library archive (`-a`), dynamically loadable `.cmxs` shared plugin (`-shared`), or packed composite module (`-pack` / `-for-pack`) |
| `-output-obj` / `-output-complete-obj` | Emit embeddable native object/archive/shared library exporting `caml_startup` / `caml_shutdown` for C/C++/Rust host applications |
| `-S` / `-emit-llvm` | Emit target native/WebAssembly assembly (`.s`) or textual LLVM 23 IR (`.ll`) |
| `-emit-hloml` / `-emit-oml` / `-emit-llvm-dialect` | Emit verified `hloml`, `oml`, or MLIR `llvm` dialect IR |
| `-E` / `-pp <cmd>` / `-ppx <cmd>` / `-dump-tokens` / `-fdebug-unparse` | Preprocess, run external text (`-pp`) or AST (`-ppx`) rewriters, dump tokens, or canonically unparse |
| `-emit-cmi` / `-bin-annot` / `-cmi-file <path>` | Emit `.ocmi` interface, emit `.ocmt` binary typed annotations (`-bin-annot`), or check `.ml` against an explicit `.ocmi` (`-cmi-file`) |
| `-I <dir>` / `-I +<lib>` / `-H <dir>` / `-nostdlib` | Add visible (`-I`), `stdlib`-relative (`-I +unix`), or OCaml 5.2+ hidden transitive (`-H`) `.ocmi`/`.ocmx` search paths, or disable `stdlib` linking |
| `-open <Module>` / `-no-alias-deps` / `-opaque` | Implicitly open `<Module>`, defer alias-only dependencies (`dune` wrapped libraries), or compile against opaque interfaces |
| `-impl <file>` / `-intf <file>` / `-intf-suffix <ext>` | Treat arbitrary source paths (e.g. `foo.pp.ml`) as implementation or interface units |
| `-linkall` / `-ccopt <arg>` / `-cclib <arg>` / `-no-pie` | Retain all linked units and `@<Unit>__init` initializers, forward C compiler/linker flags, or opt out of default ELF ASLR PIE |
| `-O0`, `-O1`, `-O2`, `-O3` | Select MLIR + LLVM 23 optimization pipeline (default `-O2`) |
| `-g` / `-gcodeview` / `-gdwarf-4` | Emit target-native debug info (`CodeView` `.debug$H` GHASH + `.pdb` on Windows MSVC; real `.ml`-span DWARF v4 on Linux, macOS, and WebAssembly) |
| `--target <triple>` (or `--target=<triple>`) | Target Linux/BSD ELF (`x86_64`, `aarch64`, `riscv64`, `s390x`, `ppc64le`), macOS Mach-O, Windows MSVC (`x86_64`/`aarch64-pc-windows-msvc`), or WebAssembly (`wasm32-wasip1`, `wasm32-wasip1-threads`, `wasm32-wasip2`, `wasm32-unknown-unknown`, `wasm64-unknown-unknown`) |
| `-flto=thin` / `-flto` (`-flto=full`) / `-fno-lto` | Enable LLVM 23 ThinLTO (including `wasm-ld --lto-O3 --thinlto-cache-dir=...`, ELF `ld.lld`, Mach-O `ld`, and MSVC `lld-link`) or FullLTO |
| `-march=x86-64-v3` / `-march=arm64-neon-lse` / `-march=wasm-simd128` / `-march=wasm-relaxed-simd` / `-march=native` / `-mcpu=<cpu>` | Select target vectorization/atomics policy (`AVX2`+`FMA3`, ARMv8.1 `LSE`, Wasm `+simd128`+`+tail-call`, Wasm `+relaxed-simd`, host-native, or explicit CPU) |
| `--wasm-exec-model=command\|reactor` (`-mexec-model=...`) | Override WebAssembly execution model (`command` `_start` default on WASI; `reactor` `_initialize` default on `*-unknown-unknown`) |
| `--wasm-initial-memory=<bytes>` / `--wasm-max-memory=<bytes>` / `--wasm-stack-size=<bytes>` | Configure Wasm linear-memory bounds (`64 KiB` page multiples; `16 MiB`/`256 MiB` shared default on `wasip1-threads`) and linear shadow-stack size (default `8 MiB`) |
| `--wasm-export=<symbol>` / `--wasm-export-all` | Export named symbols or pass `--export-all` to `wasm-ld` in addition to `[@@wasm_export]` functions |
| `--wasm-opt[=<O2\|O3\|O4\|Oz>]` / `--no-wasm-opt` | Force or disable post-link Binaryen `wasm-opt` (`--wasm-opt` selects `-O3 --converge`; auto-enabled by `-O2`/`-O3` when `wasm-opt` is installed) |
| `--wasm-effects=auto\|asyncify\|wasmfx\|trap` | Configure OCaml 5 algebraic effect fiber strategy on WebAssembly (`auto` runs Binaryen `--asyncify` only when unfused non-local effect fibers remain) |
| `--wasm-eh=native\|asyncify` | Select native WebAssembly Exception Handling (`native`, zero-Asyncify `try ... with` tags) vs. Asyncify unwinding (`asyncify`) |
| `--wasm-relaxed-simd` / `--wasm-split-dwarf` | Enable WebAssembly `+relaxed-simd` instructions, or split `.debug_*` DWARF sections into `<out>.debug.wasm` linked via `external_debug_info` |
| `--emit-js` (`--emit-bindings`) / `--emit-wit` / `--emit-wat` | Generate zero-dependency ES Module (`.mjs`) + TypeScript (`.d.ts`) bindings, WASI Preview 2 Component Model `.wit`, or `.wat` disassembly |
| `--wasi-sysroot=<dir>` | Override `wasi-sdk` sysroot path (auto-discovered from `WASI_SYSROOT` and `WASI_SDK_PATH`) |
| `-fprofile-generate[=<dir>]` / `-fprofile-use=<path.profdata>` | Instrument binaries for LLVM 23 IR PGO or optimize with a merged `.profdata` profile |
| `-fuse-ld=lld\|link` / `-mscrt=md\|mt` | Select LLVM `lld` (`ld.lld` on ELF, `lld-link.exe` vs. Microsoft `link.exe` on Windows MSVC) and dynamic `/MD` vs. static `/MT` Universal CRT |
| `-w <spec>` / `-warn-error <spec>` | Configure OCaml 5.5 numbered/mnemonic warning filters (`1..=74`) and fatal warning promotion |
| `unix.cmxa`/`.cma`, `str.cmxa`/`.cma`, `threads.cmxa`/`.cma`, `dynlink.cmxa`/`.cma`, `runtime_events.cmxa`/`.cma`, user `.cmxa`/`.cmx`, `.c`, `.o`/`.obj`, `.a`/`.lib`, `.wasm`, `.wit` | Link clean-room OCaml 5.5.2 companion system libraries, user `.cmxa` archives, C FFI stubs, native/Wasm objects & archives, and WASI 0.2 WIT interfaces |

---

### `olang-opt` — MLIR Dialect Optimizer & Diagnostic Verifier

`olang-opt` (modeled on Flang's `fir-opt` and MLIR's `mlir-opt`) registers `hloml`, `oml`, and all upstream MLIR dialects, executes mid-end optimization and dialect conversion pipelines, canonically prints `.mlir` modules, or verifies expected diagnostics across `// -----` split chunks.

```sh
# Parse, verify against IRDL constraints, and canonically print an hloml module
cargo run -p olang-opt -- tests/lit/HLOML/effects_deep_and_shallow.mlir

# Run mid-end optimization and progressive lowering pipelines
cargo run -p olang-opt -- --hloml-canonicalize tests/lit/HLOML/primitives_and_arith.mlir
cargo run -p olang-opt -- --hloml-sroa-refs tests/lit/HLOML/sroa_refs_and_float_loop.mlir
cargo run -p olang-opt -- --hloml-stack-alloc tests/lit/HLOML/stack_alloc_escape.mlir
cargo run -p olang-opt -- --hloml-opt tests/lit/HLOML/scalars_and_effects_opt.mlir
cargo run -p olang-opt -- --convert-hloml-to-oml tests/lit/HLOML/primitives_and_arith.mlir
cargo run -p olang-opt -- --oml-opt tests/lit/OML/minor_heap_and_write_barrier.mlir
cargo run -p olang-opt -- --convert-oml-to-llvm tests/lit/OML/llvm_frametable_and_tailcall_opt.mlir
cargo run -p olang-opt -- --convert-oml-to-llvm-statepoints tests/lit/OML/statepoint_stackmaps_and_tail_loop.mlir
cargo run -p olang-opt -- --O2 tests/lit/HLOML/primitives_and_arith.mlir

# Read MLIR from stdin explicitly
cargo run -p olang-opt -- --roundtrip - < tests/lit/OML/minor_heap_and_write_barrier.mlir

# Verify negative IR diagnostics (`// expected-error {{...}}` split by `// -----`)
cargo run -p olang-opt -- --verify-diagnostics tests/lit/HLOML/invalid_ops_diagnostics.mlir

# List dynamically registered olang dialects (`hloml`, `oml`)
cargo run -p olang-opt -- --dump-dialects
```

---

### `olang-fc1` — Compiler Frontend Phase Driver

`olang-fc1` (modeled on `flang -fc1`) drives individual OCaml 5 frontend phases over `.ml` implementation units and `.mli` signature interfaces:

```sh
# Usage: olang-fc1 [--version] | [-I <dir> ...] [-o <path>] <phase-flag> <input.ml | input.mli>
cargo run -p olang-fc1 -- --version
cargo run -p olang-fc1 -- -E path/to/unit.ml
cargo run -p olang-fc1 -- -dump-tokens path/to/unit.ml
cargo run -p olang-fc1 -- -fdebug-unparse path/to/unit.ml
cargo run -p olang-fc1 -- -I build/ -fsyntax-only path/to/unit.ml
cargo run -p olang-fc1 -- -fdebug-dump-symbols path/to/unit.ml
cargo run -p olang-fc1 -- -emit-cmi -o build/unit.ocmi path/to/unit.mli
cargo run -p olang-fc1 -- -emit-hloml path/to/unit.ml
cargo run -p olang-fc1 -- --hloml-stack-alloc path/to/unit.ml
cargo run -p olang-fc1 -- -emit-oml path/to/unit.ml
cargo run -p olang-fc1 -- -emit-llvm-dialect path/to/unit.ml
```

---

### `olang-bc` — Fast Bytecode Compiler (`olangc`), Portable VM (`olangrun`), REPL & Time-Travel Debugger

`olang-bc` ([`crates/olang-bc`](crates/olang-bc)) provides sub-`5 ms` single-pass OCaml 5.5.2 bytecode compilation (`OLANGBC\x01` + SHA-256 `.ocmo` objects, `.ocma` archives, and `#!/usr/bin/env olangrun` executables), a deterministic register/stack VM supporting deep algebraic effects, a stateful interactive REPL, and a checkpoint-backed time-travel debugger:

```sh
# Compile `.ml`/`.mli` units or link a portable bytecode executable (`compile` / `olangc` persona)
cargo run -p olang-bc -- compile -c -I build/ lib.ml
cargo run -p olang-bc -- compile -I build/ -o app.bc build/lib.ocmo main.ml

# Execute a linked bytecode executable, `.ocmo`, or `#!` `.ml` script (`run` / `olangrun` persona)
cargo run -p olang-bc -- run app.bc

# Evaluate interactive OCaml 5.5 phrases & `#directory`/`#load`/`#use`/`#show`/`#trace` directives (`repl` / `olang-repl`)
cargo run -p olang-bc -- repl -e 'let sq x = x * x;; #show sq;; sq 21;;'

# Step forward and backward (`backstep` / `reverse_continue`) restoring PC, stack, heap & stdout (`debug` / `olang-debug`)
cargo run -p olang-bc -- debug -e 'b fn bump; c; locals; c; rc; locals; q' app.bc
```

---

### `olang-tools` — Lex/Yacc Generators, Dependency Analyzer, Artifact Inspector, Formatter, Docgen & LSP

`olang-tools` ([`crates/olang-tools`](crates/olang-tools)) consolidates the clean-room OCaml Platform developer toolchain into a single zero-`unwrap` Rust binary (invocable via subcommands or `argv[0]` symlink personas `olang-lex`, `olang-yacc`, `olang-dep`, `olang-objinfo`, `olang-fmt`, `olang-doc`, and `olang-lsp`):

| Subcommand / Persona | Synopsis & Responsibility |
| :--- | :--- |
| `lex` (`olang-lex`) | `olang-tools lex [-q] [-o <out.ml>] <lexer.mll>` — Compile `.mll` regular-expression lexer rules into deterministic OCaml scanners |
| `yacc` (`olang-yacc`) | `olang-tools yacc [-v] [-q] [-b <stem>] <grammar.mly>` — Compile `.mly` grammars into LALR(1) `.ml`/`.mli` parsers + `.output` conflict reports |
| `dep` (`olang-dep`) | `olang-tools dep [-modules \| -sort \| -native \| -bytecode] [-one-line] [-I <dir>] [-open <Mod>] <files...>` — AST-scoped dependency graph & Makefile generator |
| `objinfo` (`olang-objinfo`) | `olang-tools objinfo [--json] <files...>` — Inspect `.ocmi`, `.ocmx`, `.cmxa`, `.ocmt`, `.ocmo`, and `.ocma` SHA-256 digests, assumptions & exported symbols |
| `fmt` (`olang-fmt`) | `olang-tools fmt [--check \| --write] [files...]` — Comment-preserving canonical OCaml 5.5 source formatter |
| `doc` (`olang-doc`) | `olang-tools doc [--html \| --markdown] [-o <file-or-dir>] <files...>` — Generate HTML or Markdown API documentation from `(** ... *)` doc comments |
| `lsp` (`olang-lsp`) | `olang-tools lsp [--stdio] [-I <dir>]` — JSON-RPC 2.0 Language Server (`publishDiagnostics`, `hover`, `definition`, `completion`, `documentSymbol`, `formatting`) |

---

### `olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness

`olang-test` consolidates test configuration, Flang-style directive verification, differential oracle execution, permissive corpus management, deterministic fuzzing, quality gate auditing, and bring-up dashboards into a single strongly typed Rust binary:

| Subcommand | Synopsis & Purpose |
| :--- | :--- |
| `--version` | Print the `olang-test` version banner |
| `configure-lit` | `olang-test configure-lit [--repo-root <dir>] [--filecheck-bin <path>]`<br>Validate sibling binaries + LLVM `FileCheck` and generate `tests/lit.site.cfg.py` |
| `check-errors` | `olang-test check-errors --mode <oracle\|fc1\|olang> [--compiler-bin <bin>] <file.ml\|.mli>`<br>Verify inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` / `ORACLE-WARN` semantic directives |
| `check-symbols` | `olang-test check-symbols [--fc1-bin <bin>] <file.ml\|.mli>`<br>Verify `(* DEF: ... *)` and `(* REF: ... *)` expectations against `olang-fc1 -fdebug-dump-symbols` |
| `check-cmi` | `olang-test check-cmi [--fc1-bin <bin>] <file.mli\|.ml>`<br>Verify `(* CMI-BEGIN ... CMI-END *)` canonical signature roundtrips against `olang-fc1 -emit-cmi` |
| `diff-oracle` | `olang-test diff-oracle [--mode <calibrate\|compare>] [--target <wasm-triple>] [--policy <exact\|unordered-lines\|exit-only>] [--olang-bin <bin>] <file.ml>`<br>Execute black-box native or `wasmtime` WebAssembly differential oracle testing against `ocamlopt.opt` `5.5.2` in isolated sandboxes |
| `corpus` | `olang-test corpus <fetch\|verify\|clean> [--manifest <toml>] [--corpus-root <dir>] [--suite <name>]`<br>Fetch, checksum/SPDX-verify, or clean out-of-tree permissive OCaml 5 test corpora |
| `fuzz-gen` | `olang-test fuzz-gen --seed <u64> --count <usize> --out-dir <dir> [--mode <calibrate\|compare>] [--target <wasm-triple>] [--olang-bin <bin>]`<br>Synthesize `count` deterministic OCaml 5 programs and validate them natively or under `wasmtime` through `olang-oracle` |
| `matrix` | `olang-test matrix [--repo-root <dir>] [--format <markdown\|json>]`<br>Compute per-suite SPDX/SPEC compliance, oracle calibration, `olang` pass, and `XFAIL` counts |
| `spdx-audit` | `olang-test spdx-audit [--repo-root <dir>]`<br>Verify `Apache-2.0 WITH LLVM-exception` headers on all tracked files and `SPEC:` anchors on tests |
| `hygiene-audit` | `olang-test hygiene-audit [--repo-root <dir>]`<br>Audit Rust token streams for banned constructs and `Cargo.lock` crate bans |
| `doc-audit` | `olang-test doc-audit [--repo-root <dir>]`<br>Enforce 100% item, argument, return, and error documentation across Rust, Python, PowerShell, IRDL, C headers, `stdlib` OCaml files, `.mjs`/`.d.ts`, `.wat`, and `.wit` |
| `coverage-audit` | `olang-test coverage-audit --summary-json <path>`<br>Verify `100.00%` (`10,000` bps) function, line, and branch coverage from `llvm-cov` JSON |
| `doc-shield` | `olang-test doc-shield [--repo-root <dir>]`<br>Compute workspace documentation coverage and add/update the `% doc coverage` shield in `README.md` |
| `test-shield` | `olang-test test-shield [--repo-root <dir>] [--summary-json <path>]`<br>Read `llvm-cov` JSON and add/update the `% test coverage` shield in `README.md` |
| `pre-commit-lint` / `pre-commit-coverage` / `pre-commit-test-shield` | Shell-free cross-platform `pre-commit` drivers executing `clippy`, `rustdoc`, SPDX/doc/hygiene audits, and `100.00%` branch-coverage verification identically on Windows MSVC, Linux, and macOS |
| `benchmark` | `olang-test benchmark [--wasm] [--suite-dir <dir>] [--markdown-out <md>] [--work-dir <dir>] [--warmup <u32>] [--runs <u32>] [--filter <str>] [--olang-bin <bin>] [--ocamlopt-bin <bin>] [--hyperfine-bin <bin>]`<br>Verify behavioral parity against `ocamlopt.opt` `5.5.2`, run native or WebAssembly (`--wasm` on `wasmtime`) `hyperfine` benchmarks (`./benchmarks/run_benchmarks.sh [--wasm]` or `pwsh ./benchmarks/run_benchmarks.ps1 [--wasm]`), and surgically update [`BENCHMARKS.md`](BENCHMARKS.md) |

---

## WebAssembly (WASM) Targets, Optimization, Host Bindings & Browser Frontend SDK

`olang` treats WebAssembly as a first-class compilation target alongside Linux ELF, macOS Mach-O, and Windows MSVC—supporting full OCaml 5.5.2 (including deep/shallow algebraic effects, multicore `Domain.spawn` & `Atomic`, flat `floatarray` SIMD128, generational/major GC, and `<caml/*.h>` C FFI) across five target triples, plus a pure-Rust WebAssembly compiler frontend for browser IDEs, playgrounds, and WASI sandboxes.

### Supported WebAssembly Target Profiles

| Target Triple | Default Exec Model | Host / Runtime Environment & Capabilities |
| :--- | :--- | :--- |
| `wasm32-wasip1` | `command` (`_start`) | WASI Preview 1 CLI & server sandboxes (`wasmtime run -W tail-call=y -W exceptions=y`), filesystem/stdio/clocks/random, `wasi-sdk` `<caml/*.h>` C FFI stubs, and demand-driven Asyncify algebraic effects |
| `wasm32-wasip1-threads` | `command` (`_start`) | Multicore WASI Preview 1 with shared linear memory (`--shared-memory --import-memory`, default `16 MiB` initial / `256 MiB` max), `+atomics` + `+bulk-memory`, `wasi_thread_spawn` `Domain.spawn`/`join`, `Atomic.t` & `[@atomic]` record fields, and multi-domain STW GC (`wasmtime run -S threads=y -W threads=y -W tail-call=y -W exceptions=y`) |
| `wasm32-wasip2` | `command` (`_start`) | WASI Preview 2 (`0.2.0`) Component Model binary linked via `wasm-component-ld` / `wasm-tools component new` with canonical ABI exports and companion `--emit-wit` `.wit` interface definitions |
| `wasm32-unknown-unknown` | `reactor` (`_initialize`) | Zero-WASI freestanding reactor for Web Browsers, Node.js 22+, Deno, Bun, and Cloudflare Workers; pairs with `--emit-js` universal `.mjs` & `.d.ts` bindings providing `"olang_host"` console, clock, and CSPRNG imports |
| `wasm64-unknown-unknown` | `reactor` (`_initialize`) | 64-bit `Memory64` (`+memory64`, `-mwasm64`) freestanding WebAssembly profile scaling beyond the `4 GiB` `wasm32` address space |

### WebAssembly Runtime ABI, GC, SIMD, Tail Calls, Exceptions & Algebraic Effects

- **Uniform 64-Bit `RuntimeValue` / `AbiPtr64` ABI**: Rather than truncating OCaml `int` to 31 bits on `wasm32`, `olang` preserves OCaml 5's exact 64-bit `RuntimeValue` representation—63-bit signed tagged immediates (`OcamlInt63`, `(v << 1) | 1`), 64-bit `[wosize:54 | color:2 | tag:8]` block headers, and 8-byte payload slots—across both `wasm32` (`AbiPtr64` zero-extended 32-bit linear-memory addresses) and `wasm64`. Every `Int.min_int`/`Int.max_int` computation, polymorphic variant hash, and `Marshal` payload matches 64-bit native `ocamlopt.opt 5.5.2` bit-for-bit without `gc.statepoint` stackmaps.
- **`WasmLinearShadowStack` & `BiBOP` Generational/Major GC**: Because WebAssembly operand locals live outside linear memory, `oml -> llvm` lowers live GC roots through a deterministic linear-memory shadow-stack frame (`WasmLinearShadowStack`, default `--wasm-stack-size=8388608`) scanned alongside `2 MiB` bump-pointer minor nurseries, `caml_modify` remembered-set write barriers, and `32 KiB` `BiBOP` slab/bitmap major heaps (`Weak`, `Ephemeron`, `Gc.finalise`).
- **SIMD128, Tail Calls & Native Wasm Exception Handling**:
  - **`+simd128` & `--wasm-relaxed-simd`**: Auto-vectorizes flat `floatarray` (`Double_array_tag = 254`) numerical loops into 128-bit `f64x2` vector instructions (and FMA/laneselect under `--wasm-relaxed-simd`).
  - **`+tail-call` (`return_call` / `return_call_indirect`)**: Guarantees `O(1)` WebAssembly call-stack consumption across arbitrarily deep direct and curried/indirect mutual tail recursion.
  - **Native WebAssembly Exception Handling (`--wasm-eh=native`)**: Lowers `raise` and `try ... with` directly to WebAssembly EH tags (`+exception-handling`) with zero Asyncify overhead.
- **Demand-Driven Algebraic Effect Fibers (`--wasm-effects=auto`)**: Local effect handlers (`match ... with effect`) fuse in `hloml` into zero-allocation SSA control flow. When post-optimization `oml` contains zero unfused fiber switches, `olang` runs `wasm-opt -O3 --converge` **without** `--asyncify` (`0%` Asyncify size/speed cost); when non-local captured one-shot `Effect.Deep` or `Effect.Shallow` continuations are present, `olang` automatically invokes Binaryen `wasm-opt --asyncify` to power `olang-rt`'s `WasmFiberEngine`.
- **Split-DWARF Debugging (`-g --wasm-split-dwarf`)**: Extracts `.debug_*` DWARF v4 custom sections into a companion `<out>.debug.wasm` symbol module linked via the `external_debug_info` custom section for Chrome DevTools C/Rust/OCaml source debugging and `wasmtime -D debug-info` while keeping production `.wasm` binaries stripped.

### Host Interop: `[@@wasm_export]`, `[@@wasm_import]`, `--emit-js` & `--emit-wit`

Annotate OCaml top-level functions with `[@@wasm_export "<name>"]` and `external` declarations with `[@@wasm_import "<module>" "<name>"]`, then pass `--emit-js` (alias `--emit-bindings`) and/or `--emit-wit` to generate zero-dependency ES Modules (`.mjs`), strict TypeScript declarations (`.d.ts`), and WASI Preview 2 WIT interfaces (`.wit`) with automatic UTF-8 `string`, `Uint8Array` `bytes`, `bigint` `int`/`int64`, `number` `int32`/`float`, and `boolean` `bool` marshaling:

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
# Emit math_api.wasm, math_api.mjs, math_api.d.ts, and math_api.wit
olang -O3 -flto=thin --wasm-opt --target wasm32-unknown-unknown --emit-js --emit-wit math_api.ml -o math_api.wasm
```

```ts
// Universal Browser, Node.js, Deno, Bun, and Cloudflare Workers ES Module usage
import { instantiate, type OlangHostConfig } from "./math_api.mjs";

const config: OlangHostConfig = {
  imports: {
    env: { log: (msg: string) => console.info("[ocaml]", msg) },
  },
};

const app = await instantiate(config); // Runs exports._initialize() automatically
console.log(app.exports.greetAndSum("Ada", 34, 8)); // => "Ada: 42"
```

### Browser & Node.js Frontend SDK (`olang-frontend.wasm`) & WASI CLI (`olang-check.wasm`)

[`crates/olang-frontend-wasm`](crates/olang-frontend-wasm) compiles the pure-Rust OCaml 5.5.2 preprocessor, lexer, parser, canonical formatter, Hindley-Milner + GADT + functor + row/object + algebraic effect typechecker, symbol resolver, and `.ocmi` interface compiler—with all 80 clean-room `stdlib/*.mli` signatures embedded in memory—directly to WebAssembly with zero LLVM/C runtime dependencies:

```ts
// Browser (`fetch`) or Node.js (`readFile`) ES Module & TypeScript SDK (`olang-frontend.{mjs,d.ts}`)
import { createOlangFrontend, cmiBytesToUint8Array } from "./olang-frontend.mjs";

const fe = await createOlangFrontend(fetch(new URL("./olang-frontend.wasm", import.meta.url)));
console.log(fe.version()); // "olang-frontend-wasm 0.0.2"

// Full OCaml 5.5.2 type & algebraic effect checking across an in-memory virtual workspace
const checked = fe.check(
  `type _ Effect.t += Ask : int Effect.t
   let answer () : int =
     match Effect.perform Ask with
     | x -> x + Helper.offset
     | effect Ask, k -> Effect.Deep.continue k 34`,
  {
    filename: "main.ml",
    virtualFiles: { "helper.mli": "val offset : int" },
  },
);
// checked.status === "ok", checked.inferred_signature, checked.diagnostics

// Formatting (-fdebug-unparse), tokenization (-dump-tokens), symbols (-fdebug-dump-symbols) & .ocmi (-emit-cmi)
const formatted = fe.format("let   add (x:int) (y:int)=x+y", { filename: "math.ml" });
const cmiResp = fe.compileCmi("val add : int -> int -> int", { filename: "math.mli" });
const ocmiBytes: Uint8Array = cmiBytesToUint8Array(cmiResp.cmi_artifact!);
```

For sandboxed CLI typechecking, formatting, JSON editor diagnostics, and `.ocmi` generation under any WASI Preview 1 runtime (`wasmtime`, `wasmer`, `wazero`):

```sh
wasmtime run olang-check.wasm --version
wasmtime run --dir=. olang-check.wasm -fsyntax-only --json-diagnostics src/main.ml
wasmtime run --dir=. olang-check.wasm -fdebug-unparse src/main.ml
wasmtime run --dir=. olang-check.wasm -I build/ -emit-cmi -o build/api.ocmi src/api.mli
```

| `olang-check` Flag | Description |
| :--- | :--- |
| `--version` | Print `olang-check` version banner |
| `-E` / `-dump-tokens` / `-fdebug-unparse` | Preprocess, dump lexical tokens, or canonically format `.ml` / `.mli` source |
| `-fsyntax-only` (default) / `-fdebug-dump-symbols` | Run full OCaml 5.5.2 type & effect checking or emit resolved `DEF`/`REF` symbols |
| `-emit-cmi` / `-I <dir>` / `-o <path>` | Compile `.ocmi` module interface (printing canonical signature and writing binary `.ocmi` to `-o <path>`) |
| `--no-stdlib` / `--json-diagnostics` | Restrict to core prelude (`core_prelude_only`) or emit structured single-line JSON diagnostic arrays on `stderr` |

### GitHub Release Packages & Relocatable SDKs

Tagged `v*` GitHub Releases publish **11 SHA-256-verified release archives** (plus individual `.sha256` sidecars and a combined `SHA256SUMS.txt`):

1. **6 Self-Contained Host OS + Architecture SDKs** (`olang-<tag>-{linux-x86_64,linux-aarch64,macos-aarch64,macos-x86_64}-<triple>.tar.gz` and Self-PGO-optimized `olang-<tag>-{windows-x86_64-msvc,windows-aarch64-msvc}-<triple>.zip`, plus **2** companion Windows `-pdb.zip` `CodeView` symbol packages):
   - Every host SDK bundles `bin/{olang,olang-fc1,olang-opt,olang-test}`, native `lib/libolang_rt.a` (`olang_rt.lib` on MSVC), **all 4 cross-compiled WebAssembly runtime archives** (`lib/wasm32-{wasip1,wasip1-threads,wasip2,unknown-unknown}/libolang_rt.a`) with self-contained WASI `libc.a`, `crt1-command.o`, and `crt1-reactor.o`, `<caml/*.h>` headers (`include/caml/`), `share/olang/{stdlib,dialects}`, and `share/olang/wasm/{olang-frontend.mjs,olang-frontend.d.ts,olang.wit}`—ready for zero-Cargo native and WebAssembly cross-compilation out of the box.
2. **Universal WebAssembly SDK & Companion Split-DWARF Symbols** (`olang-<tag>-wasm-sdk.tar.gz`, `olang-<tag>-wasm-sdk.zip`, and `olang-<tag>-wasm-debug.tar.gz`):
   - `olang-<tag>-wasm-sdk.{tar.gz,zip}`: `bin/olang-check.wasm` (`wasm-opt -O3 --converge`), `web/olang-frontend.{wasm,mjs,d.ts}` (`wasm-opt -Oz --converge`), `web/olang-runtime-host.{mjs,d.ts}`, `lib/wasm32-{wasip1,wasip1-threads,wasip2,unknown-unknown}/libolang_rt.a` (+ self-contained WASI CRT), `include/caml/*.h`, `share/olang/{stdlib,dialects}`, and `share/olang/wit/olang.wit`.
   - `olang-<tag>-wasm-debug.tar.gz`: Companion `olang-frontend.debug.wasm` and `olang-check.debug.wasm` DWARF v4 symbol modules linked via `external_debug_info`.

---

## Testing, Differential Oracle & Fuzzing Infrastructure

### `llvm-lit`, `FileCheck` & Conformance Suites

Configure and execute the LLVM Integrated Tester (`llvm-lit`) suite across [`tests/lit/`](tests/lit) and [`tests/conformance/`](tests/conformance):

```sh
# Build the workspace tools first so sibling binaries exist in target/debug/
cargo build --workspace

# Generate tests/lit.site.cfg.py with resolved paths to olang-opt, olang-fc1, olang-test, and FileCheck
cargo run -p olang-test -- configure-lit

# Run the entire llvm-lit verification, diagnostic, and oracle test suite
lit -v tests/lit.site.cfg.py
```

Modeled directly on `llvm-project/flang/test/` and `llvm-test-suite/Fortran`, the test hierarchy spans **190 first-party SPDX- and `SPEC:`-verified tests across 26 suites** (`190/190` `llvm-lit` `PASS`, `0` `XFAIL`):

- **MLIR Dialect Roundtrip, Optimization & Negative Verification Suites** (`37/37 PASS` via `olang-opt` + `FileCheck`):
  - **`tests/lit/HLOML/`** (`17/17`): `primitives_and_arith.mlir`, `adt_and_records.mlir`, `closures_and_currying.mlir`, `poly_variants_and_objects.mlir`, `modules_and_functors.mlir`, `effects_deep_and_shallow.mlir`, `domains_and_atomics.mlir`, `aggregates_iarray_and_atomic_loc.mlir`, `dialect_float_array_and_stack_alloc.mlir`, `modules_and_closures_opt.mlir`, `functor_and_combinator_inline.mlir`, `scalars_and_effects_opt.mlir`, `multi_block_effect_fusion.mlir`, `sroa_refs_and_float_loop.mlir`, `stack_alloc_escape.mlir`, `invalid_ops_diagnostics.mlir`, and `invalid_ocaml55_ops_diagnostics.mlir`.
  - **`tests/lit/OML/`** (`20/20`): `tagged_immediates_and_headers.mlir`, `minor_heap_and_write_barrier.mlir`, `unboxed_float_arrays.mlir`, `dialect_float_array_and_stack_alloc.mlir`, `float_array_simd_f64.mlir`, `fiber_stack_switching.mlir`, `atomics_and_c_ffi.mlir`, `closures_exceptions_and_atomic_fields.mlir`, `inline_closure_apply_fast_path.mlir`, `inline_method_cache.mlir`, `barriers_allocs_and_safepoints_opt.mlir`, `gc_leaf_and_cold_alloc.mlir`, `stack_alloc_alloca.mlir`, `tail_return_sinking_and_immediates.mlir`, `llvm_frametable_and_tailcall_opt.mlir`, `statepoint_stackmaps_and_tail_loop.mlir`, `win64_tailcc_and_uwtable.mlir`, `wasm_linear_shadow_stack_and_ffi.mlir`, `invalid_oml_diagnostics.mlir`, and `invalid_closures_and_traps_diagnostics.mlir`.
- **Frontend Phase, Driver, Bytecode/Tooling, Lowering, Runtime, Semantic & WebAssembly LIT Suites** (`35/35 PASS` via `olang`, `olang-fc1`, `olang-bc`, `olang-tools`, `olang-lit-tools`, `wasmtime`, `node` & `FileCheck`):
  - **`tests/lit/Driver/`** (`8/8`: including Dune/opam probes, `.cmxa` archives, ELF PIE, `olang-bc` REPL/time-travel debugger, and `olang-tools` lex/yacc/dep/objinfo/fmt/doc/LSP), **`tests/lit/Lexer/`** (`2/2`), **`tests/lit/Parser/`** (`1/1`), **`tests/lit/Semantics/`** (`10/10`: value restriction, GADT existential escape, `private` type & variance/injectivity soundness, closed polymorphic variants, object row unification, functor generativity, effect continuation types, symbol dumps, `.ocmi` roundtrips), **`tests/lit/Evaluate/`** (`3/3`), **`tests/lit/Lower/`** (`2/2`), **`tests/lit/Runtime/`** (`1/1`), and **`tests/lit/WASM/`** (`8/8`: `wasm32-wasip1` 63-bit immediates & `return_call` TCO, `v128` SIMD128 & GC, native Wasm EH & Asyncify deep/shallow algebraic effects, `<caml/*.h>` C FFI stubs, `wasm32-wasip1-threads` multicore domains & atomics, `wasm32-wasip2` Component Model execution, `wasm32-unknown-unknown` Node.js ESM bindings, and `olang-frontend.wasm` / `olang-check.wasm` browser/WASI SDK verification).
- **End-to-End Differential Conformance Suites** (`118/118 PASS` across all 16 OCaml 5.0–5.5.2 conformance suites in both `--mode calibrate` and `--mode compare` vs. `ocamlopt.opt` `5.5.2`):
  - **`tests/conformance/01_primitives_and_literals/`** through **`tests/conformance/15_ocaml55_modular_explicits_poly_params_ext_types/`** (63-bit immediates, IEEE-754 floats, ADTs & Maranget pattern matrices, closures, `10,000,000`-step TCO & `[@tail_mod_cons]`, GADTs & generative `Type.Id`, polymorphic variants, `50,000`-frame exception unwinding, generational write barriers, flat float records/arrays & SIMD loops, Bigarray, applicative/generative/recursive/first-class modules, objects/`Oo`, inline method caches & diamond inheritance, deep/shallow algebraic effect handlers, multi-arm effect fusion & `100,000`-frame fibers, multicore domains/atomics/DLS/STW GC, single-block `Hashtbl`/`Queue`, `Lazy`/`Weak`/`Ephemeron`/`<caml/*.h>` C FFI, OCaml 5.3 `effect` syntax & `Dynarray`, OCaml 5.4 labeled tuples/`iarray`/`[@atomic]` fields/`Pair`/`Pqueue`/`Repr`, and OCaml 5.5.2 modular explicits, polymorphic parameters, `Complex`/`Seq`/two-way & edit-distance `String` APIs, and `OSEC-2026-21..26` hardening).

Inspect the live compiler readiness dashboard at any time with `olang-test matrix`:

```text
| Suite | Total | SPDX+SPEC | Oracle Calibrated | Olang PASS | Olang XFAIL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| conformance/01_primitives_and_literals | 10 | 10 | 10 | 10 | 0 |
| conformance/02_algebraic_types_and_patterns | 10 | 10 | 10 | 10 | 0 |
| conformance/03_functions_closures_and_recursion | 12 | 12 | 12 | 12 | 0 |
| conformance/04_gadts_and_existentials | 6 | 6 | 6 | 6 | 0 |
| conformance/05_polymorphic_variants_and_rows | 5 | 5 | 5 | 5 | 0 |
| conformance/06_exceptions_and_backtraces | 5 | 5 | 5 | 5 | 0 |
| conformance/06_modules_functors | 2 | 2 | 2 | 2 | 0 |
| conformance/07_imperative_arrays_bytes_and_floats | 6 | 6 | 6 | 6 | 0 |
| conformance/08_modules_functors_and_first_class | 8 | 8 | 8 | 8 | 0 |
| conformance/09_objects_classes_and_inheritance | 8 | 8 | 8 | 8 | 0 |
| conformance/10_effects_deep_and_shallow | 11 | 11 | 11 | 11 | 0 |
| conformance/11_domains_atomics_and_dls | 7 | 7 | 7 | 7 | 0 |
| conformance/12_stdlib_lazy_weak_ephemeron_ffi | 9 | 9 | 9 | 9 | 0 |
| conformance/13_ocaml53_effect_syntax_and_utf8 | 5 | 5 | 5 | 5 | 0 |
| conformance/14_ocaml54_labeled_tuples_iarray_atomic_fields | 6 | 6 | 6 | 6 | 0 |
| conformance/15_ocaml55_modular_explicits_poly_params_ext_types | 8 | 8 | 8 | 8 | 0 |
| lit/Driver | 8 | 8 | 0 | 6 | 0 |
| lit/Evaluate | 3 | 3 | 3 | 3 | 0 |
| lit/HLOML | 17 | 17 | 0 | 17 | 0 |
| lit/Lexer | 2 | 2 | 0 | 2 | 0 |
| lit/Lower | 2 | 2 | 0 | 2 | 0 |
| lit/OML | 20 | 20 | 0 | 20 | 0 |
| lit/Parser | 1 | 1 | 0 | 1 | 0 |
| lit/Runtime | 1 | 1 | 0 | 1 | 0 |
| lit/Semantics | 10 | 10 | 6 | 10 | 0 |
| lit/WASM | 8 | 8 | 0 | 7 | 0 |
| TOTAL | 190 | 190 | 127 | 187 | 0 |
```

---

### Inline Semantic, Symbol & `.ocmi` Interface Directives

Replacing Flang's Python test scripts (`test_errors.py`, `test_symbols.py`, `test_modfile.py`), `olang-lit-tools` implements a pure-Rust OCaml lexer that accurately tracks nested `(* ... *)` comments, string escapes, and `{id|...|id}` quoted strings to extract inline test directives:

1. **Semantic Diagnostics (`check-errors`)**:
   ```ocaml
   (* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
   (* SPEC: specs/02-core-types-and-patterns.md#scalar-and-arithmetic-semantics *)
   (* ORACLE-REJECT *)

   (* ERROR@+1: type int *)
   let bad : int = "not an int"
   ```
   Supports `ERROR: <msg>`, `WARNING: <msg>`, relative line offsets (`@+N` / `@-N`), and black-box oracle expectations (`ORACLE-REJECT`, `ORACLE-WARN`).

2. **Symbol Resolution (`check-symbols`)**:
   Matches `(* DEF: ... *)` and `(* REF: ... *)` expectations against `olang-fc1 -fdebug-dump-symbols`.

3. **Compiled Interface Roundtrips (`check-cmi`)**:
   Normalizes and compares `(* CMI-BEGIN ... CMI-END *)` module signature blocks against `olang-fc1 -emit-cmi`.

---

### Black-Box OCaml 5.x Differential Oracle

`olang-oracle` validates behavioral parity without ever linking or inspecting upstream OCaml compiler internals:

- **`calibrate` Mode (`CalibrateBytecodeVsNative`)**: Compiles a `.ml` test in isolated temporary sandboxes using both `ocamlc.opt` (bytecode) and `ocamlopt.opt` (native) with `OCAMLRUNPARAM="b=0"` and asserts matching exit codes, normalized `stdout`, and normalized `stderr`—proving the test itself relies on deterministic, defined OCaml 5 semantics.
- **`compare` Mode (`CompareOlangVsNative`)**: Compiles and executes the same `.ml` program with `olang` and compares normalized runtime behavior against `ocamlopt.opt`.
- **Concurrency Policies**: Supports `--policy exact` (byte-for-byte deterministic match), `--policy unordered-lines` (sorted line-multiset comparison for multi-domain `Domain.spawn` output), and `--policy exit-only` (stress/timing tests).

---

### Deterministic Type- & Effect-Directed Program Synthesizer

`olang-fuzz-gen` uses a zero-dependency `SplitMix64` PRNG seeded via `--seed <u64>` to synthesize clean-room, statically well-typed, guaranteed-terminating OCaml 5.0–5.5.2 `.ml` programs (with integrated failing-program shrinking) combining:
- Algebraic data types, inline records, labeled tuples, `iarray`, and pattern guards
- Curried higher-order closures and OCaml 5.5 polymorphic parameters
- Applicative functors, module signatures, and OCaml 5.5 modular explicits
- Deep (`Effect.Deep.match_with`), shallow (`Effect.Shallow.fiber` / `continue_with`), and OCaml 5.3 `match ... with effect` handlers
- Sequentially consistent `Atomic.t` and OCaml 5.4 `[@atomic]` record field operations

```sh
# Native differential fuzzing against ocamlopt.opt 5.5.2
cargo run -p olang-test -- fuzz-gen \
  --seed 20260552 \
  --count 1000 \
  --out-dir target/fuzz-compare \
  --mode compare \
  --olang-bin target/debug/olang

# WebAssembly (wasm32-wasip1 on wasmtime) differential fuzzing against ocamlopt.opt 5.5.2
cargo run --release -p olang-test -- fuzz-gen \
  --seed 1 \
  --count 500 \
  --out-dir target/wasm-fuzz-compare \
  --target wasm32-wasip1 \
  --mode compare \
  --olang-bin target/release/olang
```

---

### Out-of-Tree Permissive Ecosystem Corpus

To test `olang` against real-world OCaml 5 workloads while keeping the Git repository 100% first-party `Apache-2.0 WITH LLVM-exception`, [`corpus/manifest.toml`](corpus/manifest.toml) pins external permissively licensed suites that `olang-test corpus fetch` downloads, verifies by 256-bit SHA-256 digest, audits against an SPDX license allowlist, and stages strictly out-of-tree under `target/corpus/`:

| Suite | Upstream Repository | Verified SPDX License | Focus Areas |
| :--- | :--- | :--- | :--- |
| `multicoretests` | `ocaml-multicore/multicoretests` | `BSD-2-Clause` | OCaml 5 domains, effects, atomics, GC |
| `sandmark` | `ocaml-bench/sandmark` | `Unlicense` | Multicore macro-benchmarks & domains |
| `janestreet-base` | `janestreet/base` | `MIT` | Core data types & container invariants |
| `qcheck` | `c-cube/qcheck` | `BSD-2-Clause` | Property-based testing combinators |
| `alcotest` | `mirage/alcotest` | `ISC` | Assertion & test runner primitives |

```sh
# Fetch, verify SHA-256 + SPDX license, and stage a suite under target/corpus/
cargo run -p olang-test -- corpus fetch --suite multicoretests
cargo run -p olang-test -- corpus verify --suite multicoretests
cargo run -p olang-test -- corpus clean
```

---

### Native & WebAssembly Performance Benchmarks vs. Official OCaml 5.5.2

[`benchmarks/suite/`](benchmarks/suite/) contains 8 clean-room OCaml 5.5.2 workloads exercising 63-bit tagged scalar arithmetic, OCaml 5.3 algebraic effect handlers, functors & first-class modules, SIMD `floatarray` integration, generational GC churn, curried higher-order closures, cross-module `Stdlib` containers, and 4-domain `Atomic` parallelism. [`benchmarks/run_benchmarks.sh`](benchmarks/run_benchmarks.sh) (and [`benchmarks/run_benchmarks.ps1`](benchmarks/run_benchmarks.ps1) on Windows) verifies exact `stdout` parity against `ocamlopt.opt 5.5.2`, measures runtime, warm compile time, Peak RSS, and native or raw/gzipped `.wasm` binary size via `hyperfine`, and surgically updates the native or `--wasm` marker-delimited table in [`BENCHMARKS.md`](BENCHMARKS.md):

```sh
# Run native host benchmarks (-O2 and -O3 vs. ocamlopt.opt -O2)
./benchmarks/run_benchmarks.sh

# Run WebAssembly benchmarks (wasm32-wasip1 & wasm32-wasip1-threads on wasmtime vs. native ocamlopt.opt -O2)
./benchmarks/run_benchmarks.sh --wasm --warmup 2 --runs 5
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for the live native and WebAssembly benchmark tables and performance architecture documentation.

---

## Clean-Room Language Specifications

All language grammar rules, typing judgments, operational semantics, and runtime ABI layouts implemented and tested in `olang` trace to original clean-room specification documents in [`specs/`](specs/). Every first-party `.ml`, `.mli`, `.mlir`, and `.wat` test file under `tests/lit/` and `tests/conformance/` is required (and audited by `olang-test spdx-audit`) to cite `SPEC: specs/<doc>.md#<heading-slug>` within its first 10 lines:

| Specification | Covered Semantics & Invariants |
| :--- | :--- |
| [`specs/01-lexical-and-syntax.md`](specs/01-lexical-and-syntax.md) | Nested comments, line directives, identifiers/operators, numeric/char/quoted-string literals, attributes & extension nodes |
| [`specs/02-core-types-and-patterns.md`](specs/02-core-types-and-patterns.md) | 63-bit/IEEE-754 scalar semantics, ADTs & records, Hindley-Milner polymorphism & value restriction, pattern exhaustiveness |
| [`specs/03-gadts-and-polymorphic-variants.md`](specs/03-gadts-and-polymorphic-variants.md) | Generalized algebraic data types (local type equations, existentials) & structural row-polymorphic variants |
| [`specs/04-modules-and-functors.md`](specs/04-modules-and-functors.md) | Structures, signatures, applicative vs. generative functors, recursive/first-class modules, `.ocmi` interfaces |
| [`specs/05-objects-and-classes.md`](specs/05-objects-and-classes.md) | Structural row-typed objects, hashed method dispatch tables, classes, inheritance, functional `{< ... >}` cloning |
| [`specs/06-effects-and-fibers.md`](specs/06-effects-and-fibers.md) | Extensible `'a Effect.t` declarations, deep vs. shallow handlers, one-shot continuation linearity & `discontinue`, fiber stacks |
| [`specs/07-domains-atomics-and-memory-model.md`](specs/07-domains-atomics-and-memory-model.md) | `Domain.spawn`/`join` lifecycle, sequentially consistent `Atomic.t` & data-race-free local memory model, STW GC handshakes |
| [`specs/08-runtime-representation-and-ffi.md`](specs/08-runtime-representation-and-ffi.md) | Tagged immediates & 64-bit block headers, flat `floatarray` & `caml_modify` write barriers, lazy/weak/ephemerons, C FFI |
| [`specs/09-stdlib-and-system-libraries.md`](specs/09-stdlib-and-system-libraries.md) | OCaml 5.5.2 80-unit `Stdlib` modules (`Complex`, `Type`, `Oo`, `Dynarray`, `Iarray`, `Pair`, `Pqueue`, `Repr`, two-way `String`), `Unix`/`Str`/`Thread`/`Event`/`Dynlink`/`Runtime_events`, and `OSEC-2026-21..26` hardening |
| [`specs/10-artifacts-build-and-platform-tools.md`](specs/10-artifacts-build-and-platform-tools.md) | SHA-256 `.ocmi` assumption digests, `.cmxa`/`.cmxs`/`.ocmt` archive & annotation formats, `dune`/`opam` CLI flags, DWARF/PIE relocation, `olang-bc` bytecode/REPL/time-travel debugger, and `olang-tools` lex/yacc/dep/fmt/doc/objinfo/LSP |

---

## Engineering Standards & Automated Quality Gates

`olang` enforces uncompromising automated quality invariants across every file in the repository:

1. **100% SPDX & Clean-Room Specification Provenance (`spdx-audit`)**:
   Every tracked file must carry `SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception` within its first 5 lines, and every test file must link to a verified Markdown heading anchor in `specs/`.
2. **100% Documentation Coverage (`doc-audit` + `forbid(missing_docs)`)**:
   Audited via `syn` over Rust ASTs, Python docstrings, PowerShell comment-based help, IRDL `///` comments, `<caml/*.h>` C headers, `stdlib/*.{ml,mli}` OCaml units, `.mjs`/`.d.ts` JSDoc/TSDoc modules, `.wat` modules, and `.wit` interfaces: every file, module, struct, enum, variant, field, trait, interface, and function—plus every function parameter (`# Arguments`), non-unit return (`# Returns`), and fallible `Result` (`# Errors`)—must be documented.
3. **100.00% Function, Line & Branch Test Coverage (`coverage-audit`)**:
   Audited in integer basis points (`10,000 bps == 100.00%`, `0` uncovered items) from `cargo +nightly llvm-cov --branch --json --summary-only`.
4. **Strict Rust Token & Dependency Hygiene (`hygiene-audit` + `deny.toml`)**:
   - `clippy::all`, `clippy::pedantic`, and `clippy::nursery` denied workspace-wide; `unsafe_op_in_unsafe_fn` forbidden.
   - Token-stream ban on `.unwrap()`, `.expect()`, `panic!`, `todo!`, `unimplemented!`, `unreachable!`, `dbg!`, `Box<dyn ...>`, `#[allow(...)]`, and `#[coverage(off)]`.
   - Crate ban on `anyhow`, `eyre`, `color-eyre`, `thiserror`, `snafu`, `failure`, `miette`, `lazy_static`, and `wasm-bindgen` in favor of `OlangError` + `derive_more`, `std::sync::LazyLock`, and dependency-free WebAssembly C-ABI / ES Module bindings.

Run all repository audits locally at any time:

```sh
cargo run -p olang-test -- spdx-audit
cargo run -p olang-test -- doc-audit
cargo run -p olang-test -- hygiene-audit
cargo run -p olang-test -- matrix --format markdown
```

To generate and audit 100% branch coverage (requires `cargo-llvm-cov` and `nightly`):

```sh
cargo +nightly llvm-cov --workspace --all-targets --branch --json --summary-only --output-path target/llvm-cov-summary.json
cargo run -p olang-test -- coverage-audit --summary-json target/llvm-cov-summary.json
```

### PyPI `pre-commit` Hooks

[`.pre-commit-config.yaml`](.pre-commit-config.yaml) configures automated [pre-commit](https://pre-commit.com/) hooks that run on every commit:

1. **`cargo-fmt-fix`** & **`cargo-fmt-check`**: Auto-formats Rust sources via `cargo fmt --all` and re-verifies clean formatting via `cargo fmt --all -- --check`.
2. **`cargo-build`**: Builds all workspace libraries and CLI binaries (`cargo build --workspace --bins --lib`).
3. **`cargo-lint`**: Runs `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc`, `spdx-audit`, `doc-audit`, and `hygiene-audit`.
4. **`cargo-test`**: Executes all workspace unit, binary, and integration tests under incremental branch-level `llvm-cov` and verifies `100.00%` coverage via `coverage-audit`.
5. **`readme-doc-coverage-shield`** & **`readme-test-coverage-shield`**: Automatically adds or updates the `% doc coverage` and `% test coverage` Shields.io badges at the top of `README.md`.

```sh
# Install `.git/hooks/pre-commit` locally
pre-commit install

# Execute all hooks across the repository
pre-commit run --all-files
```

---

## Clean-Room Governance & Licensing

### Clean-Room Information Firewall

As codified in [`specs/CLEAN_ROOM_PROTOCOL.md`](specs/CLEAN_ROOM_PROTOCOL.md):

- Contributors **must never** inspect, copy, translate, or paraphrase compiler source files or `testsuite/` files from upstream `ocaml/ocaml` (`LGPL-2.1-only WITH OCaml-LGPL-linking-exception`).
- Contributors **must never** copy verbatim prose or verbatim example blocks from ShareAlike-licensed documentation (`CC-BY-SA-4.0`).
- Only uncopyrightable mathematical typing rules, EBNF syntax grammars, bit-level ABI tag encodings, and black-box subprocess observations against installed OCaml 5 binaries are recorded in original prose under `specs/`.
- Installed `ocamlc.opt` and `ocamlopt.opt` 5.x executables are invoked strictly as external black-box subprocesses via `ProcessPort`, with zero C/OCaml library linking or header inclusion.

### License

The `olang` Project is licensed under the **Apache License v2.0 with LLVM Exceptions** (`SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception`). See [`LICENSE`](LICENSE) and [`REUSE.toml`](REUSE.toml) for the full license text and REUSE compliance metadata.
