<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# `olang` — Clean-Room OCaml 5.x Frontend for LLVM & MLIR

![doc coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen)
![test coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen)
[![CI & Release](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/olang/actions/workflows/ci.yml)

**`olang`** is a clean-room **OCaml 5.5.2** compiler, multi-level MLIR optimizer, LLVM 23 native code generator, multicore/fiber runtime (`olang-rt`), standard library (`stdlib/`), and differential verification harness written in **Rust** atop **LLVM / MLIR 23** (`melior` + `mlir-sys`). Modeled directly on the architecture and testing discipline of **[LLVM Flang](https://flang.llvm.org/)** (`flang`, `flang -fc1`, `HLFIR` → `FIR`, `fir-opt`, `flang-rt`, `llvm-lit`, and `FileCheck`), `olang` brings OCaml 5.0–5.5.2—including **deep/shallow algebraic effect handlers & `effect` match arms**, **multicore domains & interior `[@atomic]` record fields**, **labeled tuples & `iarray`**, **polymorphic parameters & modular explicits**, **GADTs**, **row-polymorphic variants and objects**, **applicative/generative functors**, and **generational/major GC & `<caml/*.h>` C FFI**—into the LLVM ecosystem under the **`Apache-2.0 WITH LLVM-exception`** license.

| Property | Details |
| :--- | :--- |
| **Source Language** | OCaml 5.5.2 (`.ml` implementations, `.mli` interfaces, `.c` FFI stubs, 71-unit clean-room `stdlib/`) |
| **Implementation Language** | Rust (Edition 2024, 19-crate workspace, strict typestate & hexagonal port architecture) |
| **Compiler Backend** | LLVM 23 & MLIR 23 (`melior` `0.29`, `mlir-sys` `230`, dynamic IRDL dialects, `gc.statepoint` stackmaps, native `.o`/executable codegen) |
| **MLIR Dialects** | `hloml` (High-Level OCaml 5, cf. Flang `HLFIR`) & `oml` (Low-Level Runtime/GC/Fiber ABI, cf. Flang `FIR`) |
| **Runtime & Stdlib** | `olang-rt` (`libolang_rt.a` / `olang_rt.lib`, OS TLS/`FlsAlloc` domains, pooled `2 MiB` nurseries, `BiBOP` slab/bitmap major GC, `aarch64`/`x86_64`/Win64 `NT_TIB` fibers, `<caml/*.h>`) + clean-room `stdlib/` |
| **Verification Stack** | `175/175` `llvm-lit` + `FileCheck` + semantic drivers, black-box `ocamlopt.opt` `5.5.2` differential oracle, 1,000-seed fuzzer |
| **Benchmarks** | [`BENCHMARKS.md`](BENCHMARKS.md) — 8-workload `hyperfine` suite vs. `ocamlopt.opt` `5.5.2` (`0.34x` `-O3` / `0.35x` `-O2` runtime, `0.45x` warm compile) |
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
   - [`olang` — Native OCaml 5.5.2 Compiler & Linker Driver](#olang--native-ocaml-552-compiler--linker-driver)
   - [`olang-opt` — MLIR Dialect Optimizer & Diagnostic Verifier](#olang-opt--mlir-dialect-optimizer--diagnostic-verifier)
   - [`olang-fc1` — Compiler Frontend Phase Driver](#olang-fc1--compiler-frontend-phase-driver)
   - [`olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness](#olang-test--unified-lit-oracle-corpus-fuzzer--audit-harness)
8. [Testing, Differential Oracle & Fuzzing Infrastructure](#testing-differential-oracle--fuzzing-infrastructure)
   - [`llvm-lit`, `FileCheck` & Conformance Suites](#llvm-lit-filecheck--conformance-suites)
   - [Inline Semantic, Symbol & `.ocmi` Interface Directives](#inline-semantic-symbol--ocmi-interface-directives)
   - [Black-Box OCaml 5.x Differential Oracle](#black-box-ocaml-5x-differential-oracle)
   - [Deterministic Type- & Effect-Directed Program Synthesizer](#deterministic-type---effect-directed-program-synthesizer)
   - [Out-of-Tree Permissive Ecosystem Corpus](#out-of-tree-permissive-ecosystem-corpus)
   - [Native Performance Benchmarks vs. Official OCaml 5.5.2](#native-performance-benchmarks-vs-official-ocaml-552)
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
2. **Hexagonal Ports & Deterministic Testability**: Filesystem access (`FsPort`), subprocess execution (`ProcessPort`), HTTP archive retrieval (`HttpArchivePort`), MLIR context management (`MlirBackendPort`), LLVM 23 target code generation (`LlvmTargetPort`), and runtime arena/thread/fiber primitives (`OsMemoryPort`, `OsSyncPort`, `FiberArchPort`) are abstracted behind explicit traits, enabling deterministic in-memory simulation alongside real OS integration tests.
3. **Single Unified Error Type**: All 19 workspace crates return `OlangResult<T> = Result<T, OlangError>`, backed by one exhaustive, structured error enum (`olang-error`) derived via `derive_more`—with zero dynamic error boxing (`anyhow`, `eyre`, `Box<dyn Error>`) and zero panics/unwraps.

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

> **Release-Readiness Status**: All 19 workspace crates, the `hloml` and `oml` IRDL dialects and multi-level optimization passes (`olang-lower-hloml`, `olang-lower-oml`, `olang-opt`), the LLVM 23 native code generator (`olang-codegen`), the multicore/GC/fiber/`<caml/*.h>` runtime (`olang-rt`), the 71-unit clean-room standard library (`stdlib/`), the top-level native compiler & linker driver (`olang`), and the full differential verification stack (`olang-test`, `olang-oracle`, `olang-fuzz-gen`, `olang-corpus`) are **complete and verified at `175/175` (`100%`) `Olang PASS` and `0` `Olang XFAIL`** against `ocamlopt.opt` `5.5.2`.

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

`olang` is organized as a 19-crate Cargo workspace (`resolver = "3"`, Rust Edition 2024):

| Crate | Kind | Role in the Compiler, Runtime & Harness |
| :--- | :--- | :--- |
| [`olang-error`](crates/olang-error) | Library | Workspace-wide `OlangError` enum & `OlangResult<T>` derived via `derive_more` (`Display`, `Error`, `From`) |
| [`olang-types`](crates/olang-types) | Library | Validated domain newtypes: source/MLIR/sandbox paths, spans, OCaml 5 ABI primitives (`OcamlInt63`, `GcHeaderWord`, `BlockTag`, `PolyVariantTagHash`), compiler modes, and SHA-256/SPDX provenance types |
| [`olang-ports`](crates/olang-ports) | Library | Hexagonal boundary traits (`FsPort`, `ProcessPort`, `HttpArchivePort`) with production OS adapters (`StdFs`, `OSProcessRunner`, `CurlProcessFetcher`) and deterministic test doubles |
| [`olang-quality`](crates/olang-quality) | Library | Automated workspace auditors for SPDX headers & `SPEC:` anchors (`spdx`), 100% Rust/Python/IRDL/C/`stdlib` documentation (`doc_audit`), token-stream & `Cargo.lock` hygiene (`hygiene`), and 100% branch coverage (`coverage_audit`) |
| [`olang-mlir`](crates/olang-mlir) | Library | Typestate `melior` + LLVM/MLIR 23 engine (`Unregistered` → `DialectsRegistered`), `PersistentMlirSession`, C-API `LlvmDialectBuilder`, and builders embedding `hloml.irdl.mlir` and `oml.irdl.mlir` |
| [`olang-opt`](crates/olang-opt) | Lib + Bin | MLIR dialect pass runner (`--hloml-canonicalize`, `--hloml-sroa-refs`, `--hloml-stack-alloc`, `--hloml-opt`, `--convert-hloml-to-oml`, `--oml-opt`, `--convert-oml-to-llvm`, `--convert-oml-to-llvm-statepoints`, `--O2`), roundtrip verifier, and `// -----` diagnostic checker (cf. Flang `fir-opt`) |
| [`olang-fc1`](crates/olang-fc1) | Lib + Bin | Compiler frontend phase driver accepting `.ml`/`.mli` inputs, `-I <dir>`, `-o <path>`, `--version`, `--hloml-stack-alloc`, and phase flags `-E` through `-emit-llvm-dialect` (cf. `flang -fc1`) |
| [`olang-syntax`](crates/olang-syntax) | Library | Clean-room OCaml 5.5.2 `#line` preprocessor (`-E`), UTF-8 lexer (`-dump-tokens`), arena AST, recursive-descent/Pratt parser, and canonical pretty-printer (`-fdebug-unparse`) |
| [`olang-sema`](crates/olang-sema) | Library | OCaml 5.5.2 lexical/symbol resolver, Hindley-Milner/GADT/row/object/functor/5.5 modular-explicit typechecker, Maranget exhaustiveness analyzer, and `.ocmi` interface codec |
| [`olang-lower-hloml`](crates/olang-lower-hloml) | Library | Typed AST to `hloml` MLIR lowerer (`-emit-hloml`): Maranget pattern-matrix compiler, closure/`~lbl`/`?opt`/`let rec` lifting, `.ocmx`-guided direct calls, and module/functor/object/`[@@unboxed]` lowering |
| [`olang-lower-oml`](crates/olang-lower-oml) | Library | Mid-end `hloml` optimizations (`ref`/tuple SROA, effect fusion, functor/closure specialization, stack promotion), `hloml -> oml` lowering, `oml` barrier/alloc/safepoint/`floatarray` passes, and `oml -> llvm` `gc.statepoint` (`.llvm_stackmaps`) conversion |
| [`olang-codegen`](crates/olang-codegen) | Library | LLVM 23 native target backend (`LlvmTargetPort`), `RewriteStatepointsForGC`, ThinLTO, DWARF v4 debug info (`-g`), `.ll`/`.s`/`.o` emission, and `.ocmx` cross-module summary codec |
| [`olang-rt`](crates/olang-rt) | Lib + Staticlib | Clean-room OCaml 5.5.2 runtime (`libolang_rt.a` / `olang_rt.lib`): OS TLS `Domain`/STW GC, pooled `2 MiB` nurseries, `32 KiB` `BiBOP` slab/bitmap `MajorHeap`, StackMap v3 `FrametableRegistry` with ELF `.eh_frame` & Windows `.pdata` virtual unwinders, pooled `aarch64`/`x86_64` continuation fibers, `Lazy`/`Weak`/`Ephemeron`/`Marshal`/`Runtime_events`, and `<caml/*.h>` C FFI |
| [`olang-driver`](crates/olang-driver) | Lib + Bin | Top-level `olang` native compiler driver: Kahn multi-unit dependency DAG sorter, `stdlib-stat-index.bin` cached `stdlib` archive builder, `.c` FFI stub compiler, `@olang_program_entry` synthesis, and dead-stripped native linker |
| [`olang-lit-tools`](crates/olang-lit-tools) | Library | Pure-Rust nested-comment/raw-string-aware OCaml comment lexer and Flang-style `check-errors`, `check-symbols`, `check-cmi`, and `lit.site.cfg.py` drivers |
| [`olang-oracle`](crates/olang-oracle) | Library | Isolated-sandbox black-box OCaml 5.5.2 differential oracle (`ocamlc.opt` vs. `ocamlopt.opt` calibration and `olang` vs. `ocamlopt.opt` comparison) |
| [`olang-corpus`](crates/olang-corpus) | Library | Typestate lockfile manager fetching, SHA-256-verifying, SPDX-auditing, and staging permissive third-party OCaml 5 suites under `target/corpus/` |
| [`olang-fuzz-gen`](crates/olang-fuzz-gen) | Library | Zero-dependency `SplitMix64` type- and effect-directed OCaml 5.0–5.5.2 program synthesizer and failing-program shrinker |
| [`olang-test`](crates/olang-test) | Lib + Bin | Unified CLI orchestrating LIT configuration, semantic/symbol/CMI checks, differential oracle runs, corpus management, fuzz batches, `hyperfine` benchmarks, quality audits, and readiness matrices |

---

## Repository Layout

```text
olang/
├── .cargo/config.toml         # Default LLVM/MLIR 23 prefix configuration
├── .github/workflows/ci.yml   # Multi-OS pre-commit, cargo-deny, LIT & release workflow
├── .pre-commit-config.yaml    # PyPI pre-commit hooks (fmt, build, lint, test, README shields)
├── Cargo.toml                 # 19-crate workspace manifest & strict rustc/rustdoc/clippy lints
├── BENCHMARKS.md              # Live olang vs. ocamlopt 5.5.2 benchmarks & performance architecture
├── LICENSE                    # Full Apache License 2.0 with LLVM Exceptions text
├── README.md                  # Project documentation
├── REUSE.toml                 # REUSE 1.0 SPDX package-wide compliance declaration
├── deny.toml                  # cargo-deny license allowlist & crate ban policy
├── rust-toolchain.toml        # Pinned stable Rust toolchain & required components
├── benchmarks/
│   ├── run_benchmarks.sh      # Release build + parity-checked hyperfine benchmark runner (POSIX)
│   ├── run_benchmarks.ps1     # Release build + parity-checked hyperfine benchmark runner (Windows PowerShell)
│   └── suite/                 # 8 clean-room OCaml 5.5.2 benchmark workloads (01..08)
├── corpus/
│   └── manifest.toml          # Lockfile (commit + SHA-256 + SPDX) for out-of-tree OCaml 5 suites
├── crates/                    # All 19 first-party Rust crates + `<caml/*.h>` headers + 100%-coverage tests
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
│   └── 09-stdlib-and-system-libraries.md
├── stdlib/                    # Clean-room OCaml 5.5.2 standard & companion libraries (71 units + BUILD_ORDER.md)
└── tests/
    ├── lit.cfg.py             # Primary llvm-lit suite configuration
    ├── lit.site.cfg.py.in     # Template instantiated by `olang-test configure-lit`
    ├── conformance/           # 117 end-to-end differential oracle execution tests across 16 suites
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
    └── lit/                   # Flang-structured compiler phase & MLIR dialect LIT suites (58 tests)
        ├── Driver/            # CLI flag & phase routing tests
        ├── Evaluate/          # Constant folding, exhaustiveness & GADT refutation tests
        ├── HLOML/             # High-level dialect roundtrip, optimization & diagnostic LIT tests
        ├── Lexer/             # Tokenization, nested comments & raw-string LIT tests
        ├── Lower/             # AST → HLOML → OML → LLVM lowering LIT tests
        ├── OML/               # Low-level runtime/GC/fiber/FFI & frametable LIT tests
        ├── Parser/            # Surface syntax & canonical unparse LIT tests
        ├── Runtime/           # Native runtime ABI, fiber & domain execution LIT tests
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
3. **OCaml 5.x Reference Toolchain** *(optional, for black-box oracle calibration & fuzzing)*:
   - Installed `ocamlc.opt` and `ocamlopt.opt` (`5.x`) on `PATH`, invoked strictly as external black-box subprocesses.

### Build, Lint & Test

```sh
# Build all workspace crates and CLI binaries (olang, olang-opt, olang-fc1, olang-test)
cargo build --workspace

# Run the strictest workspace clippy & rustdoc lints
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items

# Execute all Rust unit and integration tests across all 19 crates
cargo test --workspace
```

---

## Command-Line Tools Reference

### `olang` — Native OCaml 5.5.2 Compiler & Linker Driver

`olang` (installed from [`crates/olang-driver`](crates/olang-driver), modeled on `flang` and `ocamlopt.opt`) orchestrates multi-unit `.mli`/`.ml` dependency sorting, cached `stdlib` compilation, `.c` FFI stub compilation against `crates/olang-rt/include/caml/*.h`, LLVM 23 native code generation, `@olang_program_entry` synthesis, and linking against `libolang_rt.a`:

```sh
# Print compiler version banner (-version, --version, or -vnum)
cargo run -p olang-driver -- -version

# Compile and link a standalone or multi-unit OCaml 5.5.2 native executable (default -O2)
cargo run -p olang-driver -- -O2 -g -o app lib.mli lib.ml main.ml

# Link companion OCaml 5.5.2 system libraries and C FFI stubs
cargo run -p olang-driver -- -o ffi_app unix.cmxa str.cmxa runtime_events.cmxa stubs.c main.ml

# Emit intermediate artifacts (-c .o/.ocmi, -S .s, -emit-llvm .ll, -emit-hloml, -emit-oml, -emit-llvm-dialect)
cargo run -p olang-driver -- -c -I build/ unit.mli unit.ml
cargo run -p olang-driver -- -emit-llvm -o unit.ll unit.ml
cargo run -p olang-driver -- -S -O3 -o unit.s unit.ml
```

| Flag | Description |
| :--- | :--- |
| `-version`, `--version`, `-vnum` | Print the `olang` version string |
| `-o <path>` | Write compiled executable, object, assembly, LLVM IR, MLIR, or `.ocmi` to `<path>` |
| `-c` | Compile `.mli` → `.ocmi`, `.ml` → `.o` + `.ocmi` + `.ocmx`, or `.c` → `.o` without linking |
| `-S` / `-emit-llvm` | Emit target native assembly (`.s`) or textual LLVM 23 IR (`.ll`) |
| `-emit-hloml` / `-emit-oml` / `-emit-llvm-dialect` | Emit verified `hloml`, `oml`, or MLIR `llvm` dialect IR |
| `-E` / `-pp <cmd>` / `-dump-tokens` / `-fdebug-unparse` | Preprocess, run an external source filter, dump tokens, or canonically unparse |
| `-emit-cmi` / `-I <dir>` / `-nostdlib` | Emit `.ocmi` interface, add `.ocmi`/`.ocmx` search path, or disable automatic `stdlib` linking |
| `-O0`, `-O1`, `-O2`, `-O3` | Select MLIR + LLVM 23 optimization pipeline (default `-O2`) |
| `-g` / `-gcodeview` / `-gdwarf-4` | Emit target-native debug info (`CodeView` `.debug$H` GHASH + `.pdb` on Windows MSVC; DWARF v4 on Linux/macOS) |
| `--target <triple>` | Cross-compile or explicitly target `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, Linux ELF, or macOS Mach-O |
| `-flto=thin` / `-flto` (`-flto=full`) / `-fno-lto` | Enable LLVM 23 ThinLTO (with bitcode `libolang_stdlib_*.a` / `olang_stdlib_*.lib` via `clang`+`llvm-ar`+`lld` on ELF, Mach-O `ld`, and `lld-link` `/opt:lldltocache` on MSVC) or FullLTO |
| `-march=x86-64-v3` / `-march=arm64-neon-lse` / `-march=native` / `-mcpu=<cpu>` | Enable 256-bit `AVX2`+`FMA3`+`BMI2`, ARMv8.1 `LSE` atomics, host-native CPU features, or an explicit target CPU |
| `-fprofile-generate[=<dir>]` / `-fprofile-use=<path.profdata>` | Instrument binaries for LLVM 23 IR PGO or optimize with a merged `.profdata` profile |
| `-fuse-ld=lld\|link` / `-mscrt=md\|mt` | Select LLVM `lld` (`ld.lld` on ELF, `lld-link.exe` vs. Microsoft `link.exe` on Windows MSVC) and dynamic `/MD` vs. static `/MT` Universal CRT |
| `-w <spec>` / `-warn-error <spec>` | Configure OCaml warning filters and fatal warning promotion |
| `unix.cmxa`/`.cma`, `str.cmxa`/`.cma`, `threads.cmxa`/`.cma`, `runtime_events.cmxa`/`.cma`, `.c`, `.o`/`.obj`, `.a`/`.lib` | Link clean-room OCaml 5.5.2 companion system libraries, C FFI stubs (`cc`/`clang-cl`/`cl`), native objects, and static archives |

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

### `olang-test` — Unified LIT, Oracle, Corpus, Fuzzer & Audit Harness

`olang-test` consolidates test configuration, Flang-style directive verification, differential oracle execution, permissive corpus management, deterministic fuzzing, quality gate auditing, and bring-up dashboards into a single strongly typed Rust binary:

| Subcommand | Synopsis & Purpose |
| :--- | :--- |
| `--version` | Print the `olang-test` version banner |
| `configure-lit` | `olang-test configure-lit [--repo-root <dir>] [--filecheck-bin <path>]`<br>Validate sibling binaries + LLVM `FileCheck` and generate `tests/lit.site.cfg.py` |
| `check-errors` | `olang-test check-errors --mode <oracle\|fc1\|olang> [--compiler-bin <bin>] <file.ml\|.mli>`<br>Verify inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` / `ORACLE-WARN` semantic directives |
| `check-symbols` | `olang-test check-symbols [--fc1-bin <bin>] <file.ml\|.mli>`<br>Verify `(* DEF: ... *)` and `(* REF: ... *)` expectations against `olang-fc1 -fdebug-dump-symbols` |
| `check-cmi` | `olang-test check-cmi [--fc1-bin <bin>] <file.mli\|.ml>`<br>Verify `(* CMI-BEGIN ... CMI-END *)` canonical signature roundtrips against `olang-fc1 -emit-cmi` |
| `diff-oracle` | `olang-test diff-oracle [--mode <calibrate\|compare>] [--policy <exact\|unordered-lines\|exit-only>] [--olang-bin <bin>] <file.ml>`<br>Execute black-box differential oracle testing in isolated sandboxes |
| `corpus` | `olang-test corpus <fetch\|verify\|clean> [--manifest <toml>] [--corpus-root <dir>] [--suite <name>]`<br>Fetch, checksum/SPDX-verify, or clean out-of-tree permissive OCaml 5 test corpora |
| `fuzz-gen` | `olang-test fuzz-gen --seed <u64> --count <usize> --out-dir <dir> [--mode <calibrate\|compare>] [--olang-bin <bin>]`<br>Synthesize `count` deterministic OCaml 5 programs and validate them through `olang-oracle` |
| `matrix` | `olang-test matrix [--repo-root <dir>] [--format <markdown\|json>]`<br>Compute per-suite SPDX/SPEC compliance, oracle calibration, `olang` pass, and `XFAIL` counts |
| `spdx-audit` | `olang-test spdx-audit [--repo-root <dir>]`<br>Verify `Apache-2.0 WITH LLVM-exception` headers on all tracked files and `SPEC:` anchors on tests |
| `hygiene-audit` | `olang-test hygiene-audit [--repo-root <dir>]`<br>Audit Rust token streams for banned constructs and `Cargo.lock` crate bans |
| `doc-audit` | `olang-test doc-audit [--repo-root <dir>]`<br>Enforce 100% item, argument, return, and error documentation across Rust, Python, IRDL, C headers, and `stdlib` OCaml files |
| `coverage-audit` | `olang-test coverage-audit --summary-json <path>`<br>Verify `100.00%` (`10,000` bps) function, line, and branch coverage from `llvm-cov` JSON |
| `doc-shield` | `olang-test doc-shield [--repo-root <dir>]`<br>Compute workspace documentation coverage and add/update the `% doc coverage` shield in `README.md` |
| `test-shield` | `olang-test test-shield [--repo-root <dir>] [--summary-json <path>]`<br>Read `llvm-cov` JSON and add/update the `% test coverage` shield in `README.md` |
| `pre-commit-lint` / `pre-commit-coverage` / `pre-commit-test-shield` | Shell-free cross-platform `pre-commit` drivers executing `clippy`, `rustdoc`, SPDX/doc/hygiene audits, and `100.00%` branch-coverage verification identically on Windows MSVC, Linux, and macOS |
| `benchmark` | `olang-test benchmark [--suite-dir <dir>] [--markdown-out <md>] [--work-dir <dir>] [--warmup <u32>] [--runs <u32>] [--filter <str>] [--olang-bin <bin>] [--ocamlopt-bin <bin>] [--hyperfine-bin <bin>]`<br>Verify behavioral parity against `ocamlopt.opt` `5.5.2`, run `hyperfine` benchmarks (`./benchmarks/run_benchmarks.sh` or `pwsh ./benchmarks/run_benchmarks.ps1`), and surgically update the comparison table in [`BENCHMARKS.md`](BENCHMARKS.md) |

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

Modeled directly on `llvm-project/flang/test/` and `llvm-test-suite/Fortran`, the test hierarchy spans **175 first-party SPDX- and `SPEC:`-verified tests across 25 suites** (`175/175` `Olang PASS`, `0` `Olang XFAIL`):

- **MLIR Dialect Roundtrip, Optimization & Negative Verification Suites** (`36/36 PASS` via `olang-opt` + `FileCheck`):
  - **`tests/lit/HLOML/`** (`17/17`): `primitives_and_arith.mlir`, `adt_and_records.mlir`, `closures_and_currying.mlir`, `poly_variants_and_objects.mlir`, `modules_and_functors.mlir`, `effects_deep_and_shallow.mlir`, `domains_and_atomics.mlir`, `aggregates_iarray_and_atomic_loc.mlir`, `dialect_float_array_and_stack_alloc.mlir`, `modules_and_closures_opt.mlir`, `functor_and_combinator_inline.mlir`, `scalars_and_effects_opt.mlir`, `multi_block_effect_fusion.mlir`, `sroa_refs_and_float_loop.mlir`, `stack_alloc_escape.mlir`, `invalid_ops_diagnostics.mlir`, and `invalid_ocaml55_ops_diagnostics.mlir`.
  - **`tests/lit/OML/`** (`19/19`): `tagged_immediates_and_headers.mlir`, `minor_heap_and_write_barrier.mlir`, `unboxed_float_arrays.mlir`, `dialect_float_array_and_stack_alloc.mlir`, `float_array_simd_f64.mlir`, `fiber_stack_switching.mlir`, `atomics_and_c_ffi.mlir`, `closures_exceptions_and_atomic_fields.mlir`, `inline_closure_apply_fast_path.mlir`, `inline_method_cache.mlir`, `barriers_allocs_and_safepoints_opt.mlir`, `gc_leaf_and_cold_alloc.mlir`, `stack_alloc_alloca.mlir`, `tail_return_sinking_and_immediates.mlir`, `llvm_frametable_and_tailcall_opt.mlir`, `statepoint_stackmaps_and_tail_loop.mlir`, `win64_tailcc_and_uwtable.mlir`, `invalid_oml_diagnostics.mlir`, and `invalid_closures_and_traps_diagnostics.mlir`.
- **Frontend Phase, Lowering, Runtime & Semantic LIT Suites** (`22/22 PASS` via `olang`, `olang-fc1`, `olang-lit-tools` & `FileCheck`):
  - **`tests/lit/Driver/`** (`4/4`), **`tests/lit/Lexer/`** (`2/2`), **`tests/lit/Parser/`** (`1/1`), **`tests/lit/Semantics/`** (`9/9`: value restriction, GADT existential escape, closed polymorphic variants, object row unification, functor generativity, effect continuation types, symbol dumps, `.ocmi` roundtrips), **`tests/lit/Evaluate/`** (`3/3`), **`tests/lit/Lower/`** (`2/2`), and **`tests/lit/Runtime/`** (`1/1`).
- **End-to-End Differential Conformance Suites** (`117/117 PASS` across all 16 OCaml 5.0–5.5.2 conformance suites in both `--mode calibrate` and `--mode compare` vs. `ocamlopt.opt` `5.5.2`):
  - **`tests/conformance/01_primitives_and_literals/`** through **`tests/conformance/15_ocaml55_modular_explicits_poly_params_ext_types/`** (63-bit immediates, IEEE-754 floats, ADTs & Maranget pattern matrices, closures & `10,000,000`-step TCO, GADTs, polymorphic variants, `50,000`-frame exception unwinding, generational write barriers, flat float arrays & SIMD loops, Bigarray, applicative/generative/recursive/first-class modules, objects, inline method caches & diamond inheritance, deep/shallow algebraic effect handlers, multi-arm effect fusion & `100,000`-frame fibers, multicore domains/atomics/DLS/STW GC, single-block `Hashtbl`/`Queue`, `Lazy`/`Weak`/`Ephemeron`/`<caml/*.h>` C FFI, OCaml 5.3 `effect` syntax & `Dynarray`, OCaml 5.4 labeled tuples/`iarray`/`[@atomic]` fields/`Pair`/`Pqueue`/`Repr`, and OCaml 5.5.2 modular explicits, polymorphic parameters, two-way `String` search, and `OSEC-2026-21..26` hardening).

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
| conformance/15_ocaml55_modular_explicits_poly_params_ext_types | 7 | 7 | 7 | 7 | 0 |
| lit/Driver | 4 | 4 | 0 | 4 | 0 |
| lit/Evaluate | 3 | 3 | 3 | 3 | 0 |
| lit/HLOML | 17 | 17 | 0 | 17 | 0 |
| lit/Lexer | 2 | 2 | 0 | 2 | 0 |
| lit/Lower | 2 | 2 | 0 | 2 | 0 |
| lit/OML | 19 | 19 | 0 | 19 | 0 |
| lit/Parser | 1 | 1 | 0 | 1 | 0 |
| lit/Runtime | 1 | 1 | 0 | 1 | 0 |
| lit/Semantics | 9 | 9 | 6 | 9 | 0 |
| TOTAL | 175 | 175 | 126 | 175 | 0 |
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
cargo run -p olang-test -- fuzz-gen \
  --seed 20260552 \
  --count 1000 \
  --out-dir target/fuzz-compare \
  --mode compare \
  --olang-bin target/debug/olang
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

### Native Performance Benchmarks vs. Official OCaml 5.5.2

[`benchmarks/suite/`](benchmarks/suite/) contains 8 clean-room OCaml 5.5.2 workloads exercising 63-bit tagged scalar arithmetic, OCaml 5.3 algebraic effect handlers, functors & first-class modules, SIMD `floatarray` integration, generational GC churn, curried higher-order closures, cross-module `Stdlib` containers, and 4-domain `Atomic` parallelism. [`benchmarks/run_benchmarks.sh`](benchmarks/run_benchmarks.sh) verifies exact `stdout` parity against `ocamlopt.opt 5.5.2`, measures runtime, warm compile time, Peak RSS, and binary size via `hyperfine`, and surgically updates [`BENCHMARKS.md`](BENCHMARKS.md):

```sh
./benchmarks/run_benchmarks.sh
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for the live benchmark table and performance architecture documentation.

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
| [`specs/09-stdlib-and-system-libraries.md`](specs/09-stdlib-and-system-libraries.md) | OCaml 5.5.2 `Stdlib` modules (`Dynarray`, `Iarray`, `Pair`, `Pqueue`, `Repr`, two-way `String`), `Unix`/`Str`/`Runtime_events`, and `OSEC-2026-21..26` hardening |

---

## Engineering Standards & Automated Quality Gates

`olang` enforces uncompromising automated quality invariants across every file in the repository:

1. **100% SPDX & Clean-Room Specification Provenance (`spdx-audit`)**:
   Every tracked file must carry `SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception` within its first 5 lines, and every test file must link to a verified Markdown heading anchor in `specs/`.
2. **100% Documentation Coverage (`doc-audit` + `forbid(missing_docs)`)**:
   Audited via `syn` over Rust ASTs, Python docstrings, IRDL `///` comments, `<caml/*.h>` C headers, and `stdlib/*.{ml,mli}` OCaml units: every file, module, struct, enum, variant, field, trait, and function—plus every function parameter (`# Arguments`), non-unit return (`# Returns`), and fallible `Result` (`# Errors`)—must be documented.
3. **100.00% Function, Line & Branch Test Coverage (`coverage-audit`)**:
   Audited in integer basis points (`10,000 bps == 100.00%`, `0` uncovered items) from `cargo +nightly llvm-cov --branch --json --summary-only`.
4. **Strict Rust Token & Dependency Hygiene (`hygiene-audit` + `deny.toml`)**:
   - `clippy::all`, `clippy::pedantic`, and `clippy::nursery` denied workspace-wide; `unsafe_op_in_unsafe_fn` forbidden.
   - Token-stream ban on `.unwrap()`, `.expect()`, `panic!`, `todo!`, `unimplemented!`, `unreachable!`, `dbg!`, `Box<dyn ...>`, `#[allow(...)]`, and `#[coverage(off)]`.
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
