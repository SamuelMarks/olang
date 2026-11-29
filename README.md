<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# `olang` — Clean-Room OCaml 5.x Frontend for LLVM & MLIR

![doc coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen)
![test coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen)
[![CI & Release](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml)

**`olang`** is a clean-room **OCaml 5.x** compiler frontend, multi-level MLIR dialect suite, and differential verification harness written in **Rust** atop **LLVM / MLIR 23** (`melior` + `mlir-sys`). Modeled directly on the architecture and testing discipline of **[LLVM Flang](https://flang.llvm.org/)** (`flang -fc1`, `HLFIR` → `FIR`, `fir-opt`, `llvm-lit`, and `FileCheck`), `olang` brings OCaml 5—including **algebraic effect handlers**, **multicore domains**, **GADTs**, **row-polymorphic variants and objects**, **applicative/generative functors**, and **generational GC / C FFI semantics**—into the LLVM ecosystem under the **`Apache-2.0 WITH LLVM-exception`** license.

| Property | Details |
| :--- | :--- |
| **Source Language** | OCaml 5.x (`.ml` implementations & `.mli` module interfaces) |
| **Implementation Language** | Rust (Edition 2024, strict typestate & hexagonal port architecture) |
| **Compiler Backend** | LLVM 23 & MLIR 23 (`melior` `0.29`, `mlir-sys` `230`, dynamic IRDL dialects) |
| **MLIR Dialects** | `hloml` (High-Level OCaml 5, cf. Flang `HLFIR`) & `oml` (Low-Level Runtime/GC/Fiber ABI, cf. Flang `FIR`) |
| **Verification Stack** | `llvm-lit` + `FileCheck`, pure-Rust semantic drivers, black-box OCaml 5.x differential oracle, deterministic fuzzer |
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
   - [`olang-opt` — MLIR Dialect Optimizer & Diagnostic Verifier](#olang-opt--mlir-dialect-optimizer--diagnostic-verifier)
   - [`olang-fc1` — Compiler Frontend Phase Driver](#olang-fc1--compiler-frontend-phase-driver)
   - [`olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness](#olang-test--unified-lit-oracle-corpus-fuzzer--audit-harness)
8. [Testing, Differential Oracle & Fuzzing Infrastructure](#testing-differential-oracle--fuzzing-infrastructure)
   - [`llvm-lit`, `FileCheck` & Conformance Suites](#llvm-lit-filecheck--conformance-suites)
   - [Inline Semantic, Symbol & `.ocmi` Interface Directives](#inline-semantic-symbol--ocmi-interface-directives)
   - [Black-Box OCaml 5.x Differential Oracle](#black-box-ocaml-5x-differential-oracle)
   - [Deterministic Type- & Effect-Directed Program Synthesizer](#deterministic-type---effect-directed-program-synthesizer)
   - [Out-of-Tree Permissive Ecosystem Corpus](#out-of-tree-permissive-ecosystem-corpus)
9. [Clean-Room Language Specifications](#clean-room-language-specifications)
10. [Engineering Standards & Automated Quality Gates](#engineering-standards--automated-quality-gates)
11. [Clean-Room Governance & Licensing](#clean-room-governance--licensing)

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
2. **Hexagonal Ports & Deterministic Testability**: Filesystem access (`FsPort`), subprocess execution (`ProcessPort`), HTTP archive retrieval (`HttpArchivePort`), and MLIR context management (`MlirBackendPort`) are abstracted behind explicit traits, enabling deterministic in-memory simulation alongside real OS integration tests.
3. **Single Unified Error Type**: All 12 workspace crates return `OlangResult<T> = Result<T, OlangError>`, backed by one exhaustive, structured error enum (`olang-error`) derived via `derive_more`—with zero dynamic error boxing (`anyhow`, `eyre`, `Box<dyn Error>`) and zero panics/unwraps.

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
  │ MLIR llvm Dialect │──► LLVM 23 IR ──► Native Object / Executable
  └───────────────────┘                          │
                                                 ▼
                                    ┌─────────────────────────┐
                                    │   olang-oracle (Diff)   │
                                    │ vs. ocamlc / ocamlopt 5 │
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

> **Current Bring-Up Status**: The IRDL dialect specifications (`hloml` and `oml`), typestate `melior`/MLIR 23 engine (`olang-mlir`), optimizer and diagnostic verifier (`olang-opt`), `llvm-lit` + `FileCheck` dialect test suites, pure-Rust semantic/symbol/CMI test drivers (`olang-lit-tools`), black-box OCaml 5 differential oracle (`olang-oracle`), permissive corpus manager (`olang-corpus`), deterministic OCaml 5 program synthesizer (`olang-fuzz-gen`), and workspace quality auditors (`olang-quality`) are **complete and operational**. Frontend lowering stages in `olang-fc1` validate inputs/flags and return structured `OlangError::PhaseNotImplemented` diagnostics ready for incremental `XFAIL` burn-down tracked via `olang-test matrix`.

---

## Multi-Level MLIR Dialects (`hloml` & `oml`)

Both `hloml` and `oml` are defined declaratively using MLIR's **IRDL (Intermediate Representation Definition Language)** under [`dialects/`](dialects/) and embedded at compile time into `olang-mlir`, which dynamically loads and registers them into LLVM/MLIR 23 via `mlirLoadIRDLDialects`.

### `hloml` — High-Level OCaml 5 Dialect

Defined in [`dialects/hloml.irdl.mlir`](dialects/hloml.irdl.mlir) and inspired by LLVM Flang's `HLFIR`, `hloml` preserves OCaml 5's source-level type distinctions and operational semantics without premature bit-twiddling.

#### `hloml` Type System (26 Types)

| Category | `hloml` Types |
| :--- | :--- |
| **Scalars & Buffers** | `!hloml.unit`, `!hloml.bool`, `!hloml.char`, `!hloml.int` (63-bit), `!hloml.int32`, `!hloml.int64`, `!hloml.nativeint`, `!hloml.float`, `!hloml.string`, `!hloml.bytes` |
| **Algebraic & Aggregate** | `!hloml.tuple`, `!hloml.record`, `!hloml.adt` (variants & GADTs), `!hloml.poly_var`, `!hloml.array`, `!hloml.float_array` |
| **Higher-Order & Modular** | `!hloml.closure`, `!hloml.module` (structures & functors), `!hloml.object`, `!hloml.lazy` |
| **OCaml 5 Effects & Multicore** | `!hloml.effect`, `!hloml.cont_deep`, `!hloml.cont_shallow`, `!hloml.domain`, `!hloml.atomic`, `!hloml.dls_key` |

#### `hloml` Operations Summary

- **Constants & Arithmetic**: `hloml.const_unit`, `hloml.const_bool`, `hloml.const_int`, `hloml.const_float`, `hloml.const_string`, `hloml.int_add`, `hloml.int_sub`, `hloml.int_mul`, `hloml.int_div`, `hloml.int_rem`, `hloml.float_add`, `hloml.float_mul`, `hloml.cmp`
- **Data Types & Mutation**: `hloml.construct_adt`, `hloml.construct_record`, `hloml.project_field`, `hloml.mutate_field`, `hloml.read_tag`, `hloml.poly_var_make`, `hloml.poly_var_hash`
- **Closures, Modules & Objects**: `hloml.make_closure`, `hloml.make_rec_closures`, `hloml.apply`, `hloml.pack_module`, `hloml.unpack_module`, `hloml.apply_functor`, `hloml.make_object`, `hloml.method_lookup`, `hloml.send_method`, `hloml.clone_object`
- **Exceptions & Laziness**: `hloml.make_exn`, `hloml.raise`, `hloml.make_lazy`, `hloml.force_lazy`
- **Algebraic Effect Handlers**: `hloml.effect_new`, `hloml.perform`, `hloml.match_with_deep`, `hloml.fiber_shallow`, `hloml.continue_deep`, `hloml.discontinue_deep`, `hloml.continue_with_shallow`
- **Multicore Domains & Atomics**: `hloml.domain_spawn`, `hloml.domain_join`, `hloml.atomic_make`, `hloml.atomic_get`, `hloml.atomic_set`, `hloml.atomic_exchange`, `hloml.atomic_cas`, `hloml.atomic_fetch_add`, `hloml.dls_get`, `hloml.dls_set`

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

#### `oml` Operations Summary

- **Tagging & Header Introspection**: `oml.tag_int`, `oml.untag_int`, `oml.is_immediate`, `oml.is_block`, `oml.make_header`, `oml.header_tag`, `oml.header_wosize`
- **Heap Allocation & Float Unboxing**: `oml.alloc_small` (minor-heap bump against `young_ptr`), `oml.alloc_shr` (major heap), `oml.alloc_double_array` (`Double_array_tag = 254`), `oml.box_float` (`Double_tag = 253`), `oml.unbox_float`
- **Memory Access, Write Barriers & Safepoints**: `oml.load_field`, `oml.store_init` (barrier-free young initialization), `oml.caml_modify` (generational remembered-set write barrier), `oml.poll_safepoint` (minor GC & inter-domain STW interrupt check)
- **Continuation Fiber Stack Switching**: `oml.alloc_fiber`, `oml.runstack`, `oml.perform_switch`, `oml.resume_fiber`, `oml.discontinue_fiber`, `oml.reperform_unhandled`
- **Multicore Atomics & C FFI**: `oml.atomic_load_acq`, `oml.atomic_store_rel`, `oml.atomic_cas_seqcst`, `oml.atomic_faa_seqcst`, `oml.c_call_noalloc` (`[@@noalloc]` direct call), `oml.c_call_gc` (GC root-framed `caml_c_call`)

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

`olang` is organized as a 12-crate Cargo workspace (`resolver = "3"`, Rust Edition 2024):

| Crate | Kind | Role in the Compiler & Harness |
| :--- | :--- | :--- |
| [`olang-error`](crates/olang-error) | Library | Workspace-wide `OlangError` enum & `OlangResult<T>` derived via `derive_more` (`Display`, `Error`, `From`) |
| [`olang-types`](crates/olang-types) | Library | Validated domain newtypes: source/MLIR/sandbox paths, spans, OCaml 5 ABI primitives (`OcamlInt63`, `GcHeaderWord`, `BlockTag`, `PolyVariantTagHash`), compiler modes, and SHA-256/SPDX provenance types |
| [`olang-ports`](crates/olang-ports) | Library | Hexagonal boundary traits (`FsPort`, `ProcessPort`, `HttpArchivePort`) with production OS adapters (`StdFs`, `OSProcessRunner`, `CurlProcessFetcher`) and deterministic test doubles |
| [`olang-quality`](crates/olang-quality) | Library | Automated workspace auditors for SPDX headers & `SPEC:` anchors (`spdx`), 100% Rust/Python/IRDL documentation (`doc_audit`), token-stream & `Cargo.lock` hygiene (`hygiene`), and 100% branch coverage (`coverage_audit`) |
| [`olang-mlir`](crates/olang-mlir) | Library | Typestate `melior` + LLVM/MLIR 23 engine (`Unregistered` → `DialectsRegistered`) embedding `hloml.irdl.mlir` and `oml.irdl.mlir` |
| [`olang-opt`](crates/olang-opt) | Lib + Bin | MLIR dialect roundtrip printer, verifier, and `// -----` split-file `// expected-error` diagnostic checker (cf. Flang `fir-opt`) |
| [`olang-fc1`](crates/olang-fc1) | Lib + Bin | Compiler frontend phase driver accepting `.ml`/`.mli` inputs and phase flags `-E` through `-emit-llvm-dialect` (cf. `flang -fc1`) |
| [`olang-lit-tools`](crates/olang-lit-tools) | Library | Pure-Rust nested-comment/raw-string-aware OCaml comment lexer and Flang-style `check-errors`, `check-symbols`, `check-cmi`, and `lit.site.cfg.py` drivers |
| [`olang-oracle`](crates/olang-oracle) | Library | Isolated-sandbox black-box OCaml 5.x differential oracle (`ocamlc.opt` vs. `ocamlopt.opt` calibration and `olang` vs. `ocamlopt.opt` comparison) |
| [`olang-corpus`](crates/olang-corpus) | Library | Typestate lockfile manager fetching, SHA-256-verifying, SPDX-auditing, and staging permissive third-party OCaml 5 suites under `target/corpus/` |
| [`olang-fuzz-gen`](crates/olang-fuzz-gen) | Library | Zero-dependency `SplitMix64` type- and effect-directed OCaml 5 program synthesizer generating terminating ADTs, closures, functors, effects, and atomics |
| [`olang-test`](crates/olang-test) | Lib + Bin | Unified CLI orchestrating LIT configuration, semantic/symbol/CMI checks, differential oracle runs, corpus management, fuzz batches, quality audits, and bring-up readiness matrices |

---

## Repository Layout

```text
olang/
├── .cargo/config.toml         # Default LLVM/MLIR 23 prefix configuration
├── .pre-commit-config.yaml    # PyPI pre-commit hooks (fmt, build, lint, test, README shields)
├── Cargo.toml                 # 12-crate workspace manifest & strict rustc/rustdoc/clippy lints
├── LICENSE                    # Full Apache License 2.0 with LLVM Exceptions text
├── README.md                  # Project documentation
├── REUSE.toml                 # REUSE 1.0 SPDX package-wide compliance declaration
├── TODO_PLAN.md               # Master clean-room engineering & bring-up roadmap
├── deny.toml                  # cargo-deny license allowlist & crate ban policy
├── rust-toolchain.toml        # Pinned stable Rust toolchain & required components
├── corpus/
│   └── manifest.toml          # Lockfile (commit + SHA-256 + SPDX) for out-of-tree OCaml 5 suites
├── crates/                    # All 12 first-party Rust crates + 100%-coverage test suites
├── dialects/
│   ├── hloml.irdl.mlir        # High-Level OCaml 5 MLIR dialect specification (IRDL)
│   └── oml.irdl.mlir          # Low-Level OCaml 5 runtime/GC/fiber MLIR dialect specification (IRDL)
├── specs/                     # Clean-room OCaml 5.x specifications & governance protocol
│   ├── CLEAN_ROOM_PROTOCOL.md
│   ├── 01-lexical-and-syntax.md
│   ├── 02-core-types-and-patterns.md
│   ├── 03-gadts-and-polymorphic-variants.md
│   ├── 04-modules-and-functors.md
│   ├── 05-objects-and-classes.md
│   ├── 06-effects-and-fibers.md
│   ├── 07-domains-atomics-and-memory-model.md
│   └── 08-runtime-representation-and-ffi.md
└── tests/
    ├── lit.cfg.py             # Primary llvm-lit suite configuration
    ├── lit.site.cfg.py.in     # Template instantiated by `olang-test configure-lit`
    ├── conformance/           # End-to-end differential oracle execution suites (cf. llvm-test-suite)
    │   ├── 01_primitives_and_literals/
    │   ├── 02_algebraic_types_and_patterns/
    │   └── 03_functions_closures_and_recursion/
    └── lit/                   # Flang-structured compiler phase & MLIR dialect LIT suites
        ├── Driver/            # CLI flag & phase routing tests
        ├── Evaluate/          # Constant folding & static evaluation tests
        ├── HLOML/             # High-level dialect roundtrip & negative diagnostic LIT tests
        ├── Lexer/             # Tokenization, nested comments & raw-string LIT tests
        ├── Lower/             # AST → HLOML → OML → LLVM lowering LIT tests
        ├── OML/               # Low-level runtime/GC/fiber/FFI LIT tests
        ├── Parser/            # Surface syntax & canonical unparse LIT tests
        ├── Runtime/           # Runtime ABI & fiber execution LIT tests
        └── Semantics/         # HM/GADT/row/functor/effect diagnostics, symbols & .ocmi tests
```

---

## Prerequisites & Building

### System Requirements

1. **Rust Toolchain** (`rustup`):
   - `stable` Rust supporting Edition 2024 (automatically selected via [`rust-toolchain.toml`](rust-toolchain.toml) with `clippy`, `rustfmt`, `llvm-tools-preview`, and `rust-docs`).
   - Optional `nightly` toolchain + `cargo-llvm-cov` when generating branch-level coverage reports (`cargo +nightly llvm-cov --branch`).
2. **LLVM & MLIR 23**:
   - `mlir-sys = "230"` and `melior = "0.29"` link against **LLVM/MLIR 23** (`llvm-config`, MLIR C/IRDL libraries, `mlir-tblgen`, `FileCheck`, and `llvm-lit`).
   - On macOS (Apple Silicon Homebrew), [`.cargo/config.toml`](.cargo/config.toml) preconfigures `/opt/homebrew/opt/llvm@23`:
     ```sh
     brew install llvm@23 lit
     ```
   - On Linux or custom LLVM 23 installations, override the prefix via environment variables:
     ```sh
     export MLIR_SYS_230_PREFIX="/path/to/llvm-23"
     export TABLEGEN_230_PREFIX="/path/to/llvm-23"
     ```
3. **OCaml 5.x Reference Toolchain** *(optional, for black-box oracle calibration & fuzzing)*:
   - Installed `ocamlc.opt` and `ocamlopt.opt` (`5.x`) on `PATH`, invoked strictly as external black-box subprocesses.

### Build, Lint & Test

```sh
# Build all workspace crates and CLI binaries (olang-opt, olang-fc1, olang-test)
cargo build --workspace

# Run the strictest workspace clippy & rustdoc lints
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --workspace --no-deps

# Execute all Rust unit and integration tests across all 12 crates
cargo test --workspace
```

---

## Command-Line Tools Reference

### `olang-opt` — MLIR Dialect Optimizer & Diagnostic Verifier

`olang-opt` (modeled on Flang's `fir-opt` and MLIR's `mlir-opt`) registers `hloml`, `oml`, and all upstream MLIR dialects, then parses, verifies, and canonically prints `.mlir` modules—or verifies expected diagnostics across `// -----` split chunks.

```sh
# Parse, verify against IRDL constraints, and canonically print an hloml module
cargo run -p olang-opt -- tests/lit/HLOML/effects_deep_and_shallow.mlir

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
# Usage: olang-fc1 <phase-flag> <input.ml | input.mli>
cargo run -p olang-fc1 -- -E path/to/unit.ml
cargo run -p olang-fc1 -- -dump-tokens path/to/unit.ml
cargo run -p olang-fc1 -- -fdebug-unparse path/to/unit.ml
cargo run -p olang-fc1 -- -fsyntax-only path/to/unit.ml
cargo run -p olang-fc1 -- -fdebug-dump-symbols path/to/unit.ml
cargo run -p olang-fc1 -- -emit-cmi path/to/unit.mli
cargo run -p olang-fc1 -- -emit-hloml path/to/unit.ml
cargo run -p olang-fc1 -- -emit-oml path/to/unit.ml
cargo run -p olang-fc1 -- -emit-llvm-dialect path/to/unit.ml
```

---

### `olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness

`olang-test` consolidates test configuration, Flang-style directive verification, differential oracle execution, permissive corpus management, deterministic fuzzing, quality gate auditing, and bring-up dashboards into a single strongly typed Rust binary:

| Subcommand | Synopsis & Purpose |
| :--- | :--- |
| `--version` | Print the `olang-test` version banner |
| `configure-lit` | `olang-test configure-lit [--repo-root <dir>] [--filecheck-bin <path>]`<br>Validate sibling binaries + LLVM `FileCheck` and generate `tests/lit.site.cfg.py` |
| `check-errors` | `olang-test check-errors --mode <oracle\|fc1> [--compiler-bin <bin>] <file.ml\|.mli>`<br>Verify inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` / `ORACLE-WARN` semantic directives |
| `check-symbols` | `olang-test check-symbols [--fc1-bin <bin>] <file.ml\|.mli>`<br>Verify `(* DEF: ... *)` and `(* REF: ... *)` expectations against `olang-fc1 -fdebug-dump-symbols` |
| `check-cmi` | `olang-test check-cmi [--fc1-bin <bin>] <file.mli\|.ml>`<br>Verify `(* CMI-BEGIN ... CMI-END *)` canonical signature roundtrips against `olang-fc1 -emit-cmi` |
| `diff-oracle` | `olang-test diff-oracle [--mode <calibrate\|compare>] [--policy <exact\|unordered-lines\|exit-only>] [--olang-bin <bin>] <file.ml>`<br>Execute black-box differential oracle testing in isolated sandboxes |
| `corpus` | `olang-test corpus <fetch\|verify\|clean> [--manifest <toml>] [--corpus-root <dir>] [--suite <name>]`<br>Fetch, checksum/SPDX-verify, or clean out-of-tree permissive OCaml 5 test corpora |
| `fuzz-gen` | `olang-test fuzz-gen --seed <u64> --count <usize> --out-dir <dir> [--mode <calibrate\|compare>] [--olang-bin <bin>]`<br>Synthesize `count` deterministic OCaml 5 programs and validate them through `olang-oracle` |
| `matrix` | `olang-test matrix [--repo-root <dir>] [--format <markdown\|json>]`<br>Compute per-suite SPDX/SPEC compliance, oracle calibration, `olang` pass, and `XFAIL` counts |
| `spdx-audit` | `olang-test spdx-audit [--repo-root <dir>]`<br>Verify `Apache-2.0 WITH LLVM-exception` headers on all tracked files and `SPEC:` anchors on tests |
| `hygiene-audit` | `olang-test hygiene-audit [--repo-root <dir>]`<br>Audit Rust token streams for banned constructs and `Cargo.lock` crate bans |
| `doc-audit` | `olang-test doc-audit [--repo-root <dir>]`<br>Enforce 100% item, argument, return, and error documentation across Rust, Python, and IRDL files |
| `coverage-audit` | `olang-test coverage-audit --summary-json <path>`<br>Verify `100.00%` (`10,000` bps) function, line, and branch coverage from `llvm-cov` JSON |
| `doc-shield` | `olang-test doc-shield [--repo-root <dir>]`<br>Compute workspace documentation coverage and add/update the `% doc coverage` shield in `README.md` |
| `test-shield` | `olang-test test-shield [--repo-root <dir>] [--summary-json <path>]`<br>Read `llvm-cov` JSON and add/update the `% test coverage` shield in `README.md` |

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

Modeled directly on `llvm-project/flang/test/` and `llvm-test-suite/Fortran`, the test hierarchy spans 122 first-party SPDX- and `SPEC:`-verified tests across 21 suites:

- **MLIR Dialect Roundtrip & Negative Verification Suites** (`14/14 PASS` via `olang-opt` + `FileCheck`):
  - **`tests/lit/HLOML/`**: `primitives_and_arith.mlir`, `adt_and_records.mlir`, `closures_and_currying.mlir`, `poly_variants_and_objects.mlir`, `modules_and_functors.mlir`, `effects_deep_and_shallow.mlir`, `domains_and_atomics.mlir`, and `invalid_ops_diagnostics.mlir`.
  - **`tests/lit/OML/`**: `tagged_immediates_and_headers.mlir`, `minor_heap_and_write_barrier.mlir`, `unboxed_float_arrays.mlir`, `fiber_stack_switching.mlir`, `atomics_and_c_ffi.mlir`, and `invalid_oml_diagnostics.mlir`.
- **Frontend Phase & Semantic LIT Suites** (calibrated against `ocamlc.opt` / `ocamlopt.opt` and staged with `XFAIL` markers for incremental `olang-fc1` bring-up):
  - **`tests/lit/Driver/`**, **`tests/lit/Lexer/`**, **`tests/lit/Parser/`**, **`tests/lit/Semantics/`** (value restriction, GADT existential escape, closed polymorphic variants, object row unification, functor generativity, effect continuation types, symbol dumps, `.ocmi` roundtrips), **`tests/lit/Evaluate/`**, **`tests/lit/Lower/`**, and **`tests/lit/Runtime/`**.
- **End-to-End Differential Conformance Suites** (`90/90` across all 12 OCaml 5.x domains calibrated against `ocamlc.opt` vs. `ocamlopt.opt` via `olang-test diff-oracle`):
  - **`tests/conformance/01_primitives_and_literals/`** through **`tests/conformance/12_stdlib_lazy_weak_ephemeron_ffi/`** (63-bit immediates, IEEE-754 floats, ADTs & Maranget pattern matrices, closures/TCO, GADTs, polymorphic variants, exceptions, generational write barriers, flat float arrays & Bigarray, applicative/generative/recursive/first-class modules, objects & diamond inheritance, deep/shallow algebraic effect handlers & fibers, multicore domains/atomics/DLS, and `Lazy`/`Weak`/`Ephemeron`/C FFI).

Inspect the live compiler bring-up readiness dashboard at any time with `olang-test matrix`:

```text
| Suite | Total | SPDX+SPEC | Oracle Calibrated | Olang PASS | Olang XFAIL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| conformance/01_primitives_and_literals | 10 | 10 | 10 | 0 | 0 |
| conformance/02_algebraic_types_and_patterns | 10 | 10 | 10 | 0 | 0 |
| conformance/03_functions_closures_and_recursion | 10 | 10 | 10 | 0 | 0 |
| conformance/04_gadts_and_existentials | 6 | 6 | 6 | 0 | 0 |
| conformance/05_polymorphic_variants_and_rows | 5 | 5 | 5 | 0 | 0 |
| conformance/06_exceptions_and_backtraces | 5 | 5 | 5 | 0 | 0 |
| conformance/07_imperative_arrays_bytes_and_floats | 5 | 5 | 5 | 0 | 0 |
| conformance/08_modules_functors_and_first_class | 8 | 8 | 8 | 0 | 0 |
| conformance/09_objects_classes_and_inheritance | 7 | 7 | 7 | 0 | 0 |
| conformance/10_effects_deep_and_shallow | 10 | 10 | 10 | 0 | 0 |
| conformance/11_domains_atomics_and_dls | 6 | 6 | 6 | 0 | 0 |
| conformance/12_stdlib_lazy_weak_ephemeron_ffi | 8 | 8 | 8 | 0 | 0 |
| lit/Driver | 1 | 1 | 0 | 0 | 1 |
| lit/Evaluate | 3 | 3 | 3 | 0 | 0 |
| lit/HLOML | 8 | 8 | 0 | 8 | 0 |
| lit/Lexer | 2 | 2 | 0 | 0 | 2 |
| lit/Lower | 1 | 1 | 0 | 0 | 1 |
| lit/OML | 6 | 6 | 0 | 6 | 0 |
| lit/Parser | 1 | 1 | 0 | 0 | 1 |
| lit/Runtime | 1 | 1 | 0 | 0 | 1 |
| lit/Semantics | 9 | 9 | 6 | 0 | 3 |
| TOTAL | 122 | 122 | 99 | 14 | 9 |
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

`olang-fuzz-gen` uses a zero-dependency `SplitMix64` PRNG seeded via `--seed <u64>` to synthesize clean-room, statically well-typed, guaranteed-terminating OCaml 5 `.ml` programs combining:
- Algebraic data types, inline records, and pattern guards
- Curried higher-order closures
- Applicative functors and module signatures
- Deep (`Effect.Deep.match_with`) and shallow (`Effect.Shallow.fiber` / `continue_with`) algebraic effect handlers
- Sequentially consistent `Atomic.t` operations

```sh
cargo run -p olang-test -- fuzz-gen --seed 42 --count 25 --out-dir target/fuzz-out --mode calibrate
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

## Clean-Room Language Specifications

All language grammar rules, typing judgments, operational semantics, and runtime ABI layouts implemented and tested in `olang` trace to original clean-room specification documents in [`specs/`](specs/). Every first-party `.ml`, `.mli`, and `.mlir` test file under `tests/lit/` and `tests/conformance/` is required (and audited by `olang-test spdx-audit`) to cite `SPEC: specs/<doc>.md#<heading-slug>` within its first 10 lines:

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

---

## Engineering Standards & Automated Quality Gates

`olang` enforces uncompromising automated quality invariants across every file in the repository:

1. **100% SPDX & Clean-Room Specification Provenance (`spdx-audit`)**:
   Every tracked file must carry `SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception` within its first 5 lines, and every test file must link to a verified Markdown heading anchor in `specs/`.
2. **100% Documentation Coverage (`doc-audit` + `forbid(missing_docs)`)**:
   Audited via `syn` over Rust ASTs, Python docstrings, and IRDL `///` comments: every file, module, struct, enum, variant, field, trait, and function—plus every function parameter (`# Arguments`), non-unit return (`# Returns`), and fallible `Result` (`# Errors`)—must be documented.
3. **100.00% Function, Line & Branch Test Coverage (`coverage-audit`)**:
   Audited in integer basis points (`10,000 bps == 100.00%`, `0` uncovered items) from `cargo +nightly llvm-cov --branch --json --summary-only`.
4. **Strict Rust Token & Dependency Hygiene (`hygiene-audit` + `deny.toml`)**:
   - `clippy::all`, `clippy::pedantic`, and `clippy::nursery` denied workspace-wide; `unsafe_op_in_unsafe_fn` forbidden.
   - Token-stream ban on `.unwrap()`, `.expect()`, `panic!`, `todo!`, `unimplemented!`, `unreachable!`, `dbg!`, `#[allow(...)]`, and `#[coverage(off)]`.
   - Crate ban on `anyhow`, `eyre`, `color-eyre`, `thiserror`, `snafu`, `failure`, `miette`, and `lazy_static` in favor of `OlangError` + `derive_more` and `std::sync::LazyLock`.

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
2. **`cargo-build`**: Builds all workspace crates, CLI binaries, and test targets (`cargo build --workspace --all-targets`).
3. **`cargo-lint`**: Runs `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc`, `spdx-audit`, `doc-audit`, and `hygiene-audit`.
4. **`cargo-test`**: Executes `cargo test --workspace`, exports branch-level `llvm-cov` metrics, and verifies `100.00%` coverage via `coverage-audit`.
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
