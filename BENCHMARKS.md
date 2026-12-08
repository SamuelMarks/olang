<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# `olang` vs. Official OCaml 5.5.2 — Benchmarks & Performance Architecture

This document presents reproducible compile-time, run-time, resident memory (Peak RSS), and binary-size benchmarks comparing **`olang` `0.0.2`** (`-O2` and `-O3`, built atop **MLIR 23** and **LLVM 23**) against the **official OCaml `5.5.2` native compiler (`ocamlopt.opt -O2`)**.

Across the 8 clean-room workloads in [`benchmarks/suite/`](benchmarks/suite/), `olang` outperforms `ocamlopt.opt 5.5.2` on **8 of 8 workloads in both execution time (`0.35x` total at `-O2`, `0.34x` at `-O3`) and warm compile + link latency (`0.45x` at `-O2`, `0.47x` at `-O3`)**, while maintaining lower or equal Peak RSS (`4.8 MiB` max vs. `4.9 MiB`) and parity in average linked executable size (`647 KiB` vs. `640 KiB`).

---

## Reproducing & Updating the Benchmark Table

Re-running the benchmark suite requires `ocamlopt.opt` (`5.5.2` / `5.x`) and [`hyperfine`](https://github.com/sharkdp/hyperfine) (`>= 1.18`, `2.0+` recommended for kernel Peak RSS telemetry) on `PATH`:

```sh
# Build release-optimized `olang`, `libolang_rt.a`, and `olang-test`, verify exact stdout
# parity against `ocamlopt.opt`, measure compile/run metrics, and update ONLY the table below:
./benchmarks/run_benchmarks.sh

# Customize warmup/sample counts or run a single workload substring:
./benchmarks/run_benchmarks.sh --warmup 3 --runs 10
./benchmarks/run_benchmarks.sh --warmup 1 --runs 5 --filter 01_int63
```

> [!NOTE]
> **Surgical Table Updates**: [`benchmarks/run_benchmarks.sh`](benchmarks/run_benchmarks.sh) invokes `olang-test benchmark` ([`crates/olang-test/src/benchmark.rs`](crates/olang-test/src/benchmark.rs)), which replaces **only** the Markdown lines bounded by standalone `<!-- BENCHMARK_TABLE_START -->` and `<!-- BENCHMARK_TABLE_END -->` markers in [Benchmark Results](#benchmark-results-olang-002-vs-official-ocamlopt-552) below. All surrounding headings, methodology notes, architectural sections, and changelog entries remain byte-for-byte intact.

### Measurement Methodology

1. **Release-Profile Compiler & Runtime**: Both `olang` (`olang-driver`) and the static runtime archive (`libolang_rt.a` from `olang-rt`) are compiled with `cargo build --release --locked` before any timing begins.
2. **Differential Behavioral Gate**: Inside an isolated per-benchmark directory (`target/benchmarks-work/<stem>/`), every `.ml` source is compiled and executed under `ocamlopt.opt -O2`, `olang -O2`, and `olang -O3` with `OCAMLRUNPARAM=b=0`. Any non-zero exit code or byte-level `stdout` divergence aborts the benchmark run immediately.
3. **Warm `stdlib` Cache Isolation**: Executing the behavioral parity check warms `olang`'s content-addressed per-unit-mask standard library archive (`libolang_stdlib_<mask>.a` and `.ocmi` / `.ocmx` summaries in `olang-stdlib-cache`), matching `ocamlopt.opt`'s prebuilt `stdlib.cmxa` baseline.
4. **Metrics Reported**:
   - **Run**: Native executable wall-clock `median ± σ` in milliseconds, plus relative ratio `olang / ocamlopt` (`< 1.00x` = **`olang` is faster**; `> 1.00x` = `olang` is slower).
   - **Compile Warm**: Steady-state single-unit compile + link wall-clock median (`ocamlopt -O2` / `olang -O2` / `olang -O3`).
   - **Peak RSS**: Median kernel maximum resident set size during execution (`MiB`).
   - **Binary Size**: Linked Mach-O/ELF native executable size (`KiB`).
5. **Reference Host Environment**: Apple Silicon (`arm64-apple-darwin`, macOS), LLVM/MLIR `23`, Rust `1.100+` (`release`), `hyperfine 2.0.0`, and Homebrew official `ocamlopt.opt 5.5.2` (`flambda: false`, `flat_float_array: true`, `with_frame_pointers: false`).

---

## Benchmark Results (`olang 0.0.2` vs. Official `ocamlopt 5.5.2`)

<!-- BENCHMARK_TABLE_START -->

| Benchmark | `ocamlopt 5.5.2` Run | `olang -O2` Run (vs `ocamlopt`) | `olang -O3` Run (vs `ocamlopt`) | Compile Warm (`ocamlopt` / `-O2` / `-O3`) | Peak RSS (`ocamlopt` / `-O2` / `-O3`) | Binary Size (`ocamlopt` / `-O2` / `-O3`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_int63_scalar_collatz_crc` | 214.65 ms ± 4.76 ms | 56.32 ms ± 2.92 ms (**0.26x**) | 52.74 ms ± 4.99 ms (**0.25x**) | 190.11 ms / 71.46 ms / 73.04 ms | 2.1 MiB / 2.1 MiB / 2.1 MiB | 376 KiB / 586 KiB / 586 KiB |
| `02_effect_linear_state_reader` | 24.54 ms ± 2.24 ms | 6.07 ms ± 1.48 ms (**0.25x**) | 5.56 ms ± 0.85 ms (**0.23x**) | 272.32 ms / 110.10 ms / 110.42 ms | 4.6 MiB / 2.1 MiB / 2.1 MiB | 1061 KiB / 586 KiB / 586 KiB |
| `03_functor_monoid_specialization` | 19.63 ms ± 1.88 ms | 8.34 ms ± 0.97 ms (**0.42x**) | 11.52 ms ± 1.39 ms (**0.59x**) | 210.28 ms / 125.88 ms / 133.40 ms | 2.1 MiB / 2.1 MiB / 2.1 MiB | 377 KiB / 586 KiB / 586 KiB |
| `04_float_nbody_simd` | 11.66 ms ± 3.92 ms | 6.24 ms ± 2.09 ms (**0.53x**) | 6.44 ms ± 1.31 ms (**0.55x**) | 217.12 ms / 113.53 ms / 129.31 ms | 2.3 MiB / 2.1 MiB / 2.1 MiB | 528 KiB / 586 KiB / 586 KiB |
| `05_adt_binary_tree_gc` | 12.43 ms ± 1.30 ms | 9.75 ms ± 0.92 ms (**0.78x**) | 11.86 ms ± 0.88 ms (**0.95x**) | 200.49 ms / 80.75 ms / 83.26 ms | 4.9 MiB / 4.8 MiB / 4.8 MiB | 376 KiB / 586 KiB / 586 KiB |
| `06_higher_order_closures` | 9.70 ms ± 0.94 ms | 7.35 ms ± 0.93 ms (**0.76x**) | 6.67 ms ± 1.38 ms (**0.69x**) | 206.58 ms / 107.73 ms / 110.37 ms | 2.2 MiB / 2.1 MiB / 2.1 MiB | 528 KiB / 586 KiB / 586 KiB |
| `07_stdlib_hashtbl_map` | 12.11 ms ± 2.14 ms | 7.75 ms ± 1.83 ms (**0.64x**) | 7.41 ms ± 2.60 ms (**0.61x**) | 269.94 ms / 104.28 ms / 102.59 ms | 3.6 MiB / 3.0 MiB / 3.0 MiB | 1259 KiB / 861 KiB / 861 KiB |
| `08_multicore_domains_atomics` | 10.58 ms ± 1.90 ms | 8.26 ms ± 1.09 ms (**0.78x**) | 5.91 ms ± 1.14 ms (**0.56x**) | 207.47 ms / 90.05 ms / 92.24 ms | 3.7 MiB / 2.8 MiB / 2.8 MiB | 611 KiB / 798 KiB / 798 KiB |
| **TOTAL / MAX-RSS / AVG-SIZE** | **315.31 ms** | **110.06 ms (0.35x)** | **108.10 ms (0.34x)** | **1774.30 ms / 803.77 ms / 834.63 ms** | **4.9 MiB / 4.8 MiB / 4.8 MiB** | **640 KiB / 647 KiB / 647 KiB** |

<!-- BENCHMARK_TABLE_END -->

### Suite Workload Guide

| Workload | Primary Compiler / Runtime Subsystem Exercised |
| :--- | :--- |
| [`01_int63_scalar_collatz_crc`](benchmarks/suite/bench_01_int63_scalar_collatz_crc.ml) | `40,000,000`-step `[@tailcall]` 63-bit tagged-integer linear combination (16 algebraic terms per step, zero heap allocation) |
| [`02_effect_linear_state_reader`](benchmarks/suite/bench_02_effect_linear_state_reader.ml) | `1,500,000` iterations of OCaml 5.3 `match ... with effect` handler installation + mutable accumulator `ref` updates |
| [`03_functor_monoid_specialization`](benchmarks/suite/bench_03_functor_monoid_specialization.ml) | `500,000` iterations of parameterized `MakeAccumulator` functor calls + unpacked first-class `(module RING)` dispatch |
| [`04_float_nbody_simd`](benchmarks/suite/bench_04_float_nbody_simd.ml) | `2,500` timesteps of 32-body coupled-oscillator integration (`2,560,000` inner `float ref` + `float array` updates) |
| [`05_adt_binary_tree_gc`](benchmarks/suite/bench_05_adt_binary_tree_gc.ml) | Persistent depth-13 binary tree + `180` ephemeral depth-11 trees stressing minor bump allocation, Cheney promotion, and major sweep |
| [`06_higher_order_closures`](benchmarks/suite/bench_06_higher_order_closures.ml) | `250,000` indirect applications over a 16-entry array of partially applied curried `compose` closures |
| [`07_stdlib_hashtbl_map`](benchmarks/suite/bench_07_stdlib_hashtbl_map.ml) | `20,000` cross-module `Stdlib` `Hashtbl.find_opt`/`replace`, `Queue.add`/`take`, and `List.init`/`fold_left` operations |
| [`08_multicore_domains_atomics`](benchmarks/suite/bench_08_multicore_domains_atomics.ml) | 4 parallel `Domain.spawn` OS threads performing local tuple allocations and contended `Atomic.fetch_and_add` RMWs |

---

## Performance Architecture

`olang` `0.0.2` pairs **100% semantic conformance** (`175/175` LIT & differential oracle parity + `500/500` differential native fuzz seeds against `ocamlopt.opt 5.5.2`), **100% documentation coverage**, and **100.00% branch test coverage** with a two-tier MLIR (`hloml` → `oml`) + LLVM 23 backend and a contention-isolated multicore/fiber runtime (`olang-rt`):

```mermaid
flowchart LR
  SRC["OCaml 5.5.2 Source + .ocmi / .ocmx"] --> HLOML["hloml MLIR\n(Effect Fusion, ref/Tuple SROA,\nStack Alloc, Functor & Closure Spec)"]
  HLOML --> OML["oml MLIR\n(Static floatarray Bounds Hoisting,\nImmediate Parity, Bump Coalescing,\ngc-leaf SCCs & Inline Hash/Eq)"]
  OML --> LLVM["LLVM 23 (Single MlirContext)\n(LlvmDialectBuilder, gc.statepoint,\n.llvm_stackmaps, NEON/AVX2 SIMD)"]
  LLVM --> RT["olang-rt + Dead-Stripped Stdlib\n(OS TLS Domain, 2 MiB Pooled Nursery,\nBiBOP Slab/Bitmap Major GC, Fiber Pool)"]
```

### 1. Hardware-Register GC Stackmaps (`gc.statepoint` + `.llvm_stackmaps`) & `gc-leaf-function` SCCs

**Where**: [`crates/olang-lower-oml/src/oml_to_llvm.rs`](crates/olang-lower-oml/src/oml_to_llvm.rs), [`crates/olang-lower-oml/src/oml_passes.rs`](crates/olang-lower-oml/src/oml_passes.rs), [`crates/olang-codegen/src/llvm_backend.rs`](crates/olang-codegen/src/llvm_backend.rs), [`crates/olang-rt/src/frametable.rs`](crates/olang-rt/src/frametable.rs), and [`crates/olang-rt/src/eh_frame.rs`](crates/olang-rt/src/eh_frame.rs).

- `GcRootLoweringMode::StatepointStackmaps` lowers heap-traced `!oml.value` pointers as `ptr addrspace(1)` under LLVM's `gc "statepoint-example"` strategy while keeping provably tagged `ImmediateInt63` values in `i64` integer registers via fixed-point `ValueRepKind` parity dataflow.
- LLVM 23's `RewriteStatepointsForGC` pass keeps live OCaml pointers in hardware callee/caller-saved registers across calls and allocations with zero volatile stack traffic, emitting compact StackMap v3 descriptors decoded lazily on collection by `StackMapSectionParser` into a flat sorted `FrametableRegistry` and walked across active and suspended fiber frames via native Darwin/SysV frame stepping, pure-Rust ELF `.eh_frame_hdr`/`.eh_frame` DWARF unwinding, and Windows `.pdata` `RtlVirtualUnwind`.
- `prune_leaf_safepoints` + `compute_gc_leaf_set` mark non-allocating acyclic and structural-recursion SCCs (`checksum_tree` in `05_adt_binary_tree_gc`) and constant-bounded call-free loops (`04_float_nbody_simd`) as `"gc-leaf-function"`, `FramePointerMode::None` is active at `-O2`/`-O3` when `-g` is omitted, and GC slow paths (`@olang_rt_call_gc`) carry LLVM `cold` + branch-weight metadata.
- **Benchmark profile**: `01_int63_scalar_collatz_crc` executes in **`56.32 ms` (`0.26x`) at `-O2` and `52.74 ms` (`0.25x`) at `-O3`** (~`4x` faster than `ocamlopt 5.5.2`), collapsing all 16 tagged linear combinations into a register-only loop, while `05_adt_binary_tree_gc` runs in **`9.75 ms` (`0.78x`) at `-O2` and `11.86 ms` (`0.95x`) at `-O3`**.

### 2. Multi-Block Algebraic Effect Handler Fusion (`hloml-fuse-local-effects`) & Pooled Fiber Stacks

**Where**: [`crates/olang-lower-oml/src/hloml_passes.rs`](crates/olang-lower-oml/src/hloml_passes.rs), [`crates/olang-lower-hloml/src/lib.rs`](crates/olang-lower-hloml/src/lib.rs), and [`crates/olang-rt/src/ffi/fiber_engine.rs`](crates/olang-rt/src/ffi/fiber_engine.rs).

- Standard-library and standalone programs lower OCaml 5.3 `match ... with effect` and `Effect.Deep.*` directly to `hloml.match_with_deep`, `hloml.perform`, and `hloml.continue_deep`; post-optimization driver analysis (`classify_oml_effect_usage`) omits `@Effect__init` when effects fuse away.
- `fuse_local_effects` operates across multi-block `cf.cond_br` pattern-matching `effc` regions where matched arms are one-shot tail-resumptive and unmatched default arms forward cleanly—compiling local algebraic effect handlers into pure SSA register jumps with zero fiber allocations, zero continuation blocks, and zero stack switches.
- For general non-local or captured continuations that require runtime fibers, `DomainFiberEngine` recycles compact guard-paged stack segments through a per-domain `FiberStackPool` upon `olang_rt_runstack` completion.
- **Benchmark profile**: `02_effect_linear_state_reader` executes in **`6.07 ms` (`0.25x`) at `-O2` and `5.56 ms` (`0.23x`) at `-O3`** (`> 4x` faster than `ocamlopt 5.5.2`) at **`2.1 MiB` Peak RSS** (`2.2x` lower RSS than `ocamlopt`'s `4.6 MiB`) and **`586 KiB`** binary size (vs. `1061 KiB`).

### 3. Local `ref` SROA (`hloml-sroa-refs`), Static `floatarray` Specialization & LLVM 23 SIMD

**Where**: [`crates/olang-lower-oml/src/sroa_refs.rs`](crates/olang-lower-oml/src/sroa_refs.rs), [`crates/olang-lower-hloml/src/lib.rs`](crates/olang-lower-hloml/src/lib.rs), and [`crates/olang-lower-oml/src/oml_passes.rs`](crates/olang-lower-oml/src/oml_passes.rs).

- `hloml-sroa-refs` (`sroa_local_refs`) promotes non-escaping 1-field mutable `ref` cells across multi-block CFGs into SSA block parameters ahead of `unbox_scalars_and_fold`, keeping `!hloml.float` and `!hloml.int` loop accumulators in unboxed `f64` / `i64` registers with zero `oml.box_float` heap allocations and zero `@caml_modify` barriers.
- `olang-sema` and `olang-lower-hloml` propagate static `ArrayStorageKind::UniformFloat64` (`float array` / `floatarray`) to dedicated `hloml.float_array_{alloc,get,set,len}` and unboxed `f64` `oml` operations with inline `Array.init` specialization.
- `elide_provable_float_array_bounds` proves `0 <= idx < const_len` across canonical `for` loops to omit `@caml_array_bound_error` branches and attaches disjoint LLVM `!alias.scope` / `!noalias` metadata so LLVM 23's `LoopVectorize` and `SLPVectorizer` emit packed `<2 x double>` ARM64 NEON / x86-64 AVX2 FMA instructions.
- **Benchmark profile**: `04_float_nbody_simd` executes in **`6.24 ms` (`0.53x`) at `-O2` and `6.44 ms` (`0.55x`) at `-O3`** at **`2.1 MiB` Peak RSS**, executing zero heap float allocations across all `2,560,000` inner oscillator updates.

### 4. Functor Specialization, Partial-Combinator Devirtualization & Inline Closure Dispatch

**Where**: [`crates/olang-lower-oml/src/hloml_passes.rs`](crates/olang-lower-oml/src/hloml_passes.rs), [`crates/olang-lower-oml/src/oml_to_llvm.rs`](crates/olang-lower-oml/src/oml_to_llvm.rs), and [`crates/olang-rt/src/ffi/runtime_ops.rs`](crates/olang-rt/src/ffi/runtime_ops.rs).

- `specialize_modules`, `devirtualize_closures`, `inline_single_call_private_helpers`, and `devirtualize_homogeneous_closure_arrays` specialize `apply_functor`, fold `pack_module` → `unpack_module` first-class module dictionaries, specialize partially applied curried combinators (`compose`), devirtualize non-escaping homogeneous closure arrays (`Array.init`, `Array.make`, `[| ... |]`) into direct register calls, and promote zero-capture closures to read-only static globals (`@__olang_static_clos_*`).
- `emit_apply_closure_llvm` emits an inline `closinfo` exact-arity fast path (`1..=4` arguments) dispatching `%code_ptr(%ds, %clos, %args...)` directly in registers without entering the runtime, while generic curried/over-applied paths use stack-allocated `InlineArgBuffer<16>` (`olang_rt_apply1..4`) with zero heap buffer allocations and `sink_tail_returns` enables `musttail` across branching CFGs.
- **Benchmark profile**: `03_functor_monoid_specialization` runs in **`8.34 ms` (`0.42x`) at `-O2` and `11.52 ms` (`0.59x`) at `-O3`**, and `06_higher_order_closures` runs in **`7.35 ms` (`0.76x`) at `-O2` and `6.67 ms` (`0.69x`) at `-O3`**.

### 5. `.ocmx` Cross-Module Direct Calls, Single-Block `Hashtbl`/`Queue` & Inline Immediate Hashing

**Where**: [`crates/olang-codegen/src/ocmx.rs`](crates/olang-codegen/src/ocmx.rs), [`stdlib/hashtbl.ml`](stdlib/hashtbl.ml), [`stdlib/queue.ml`](stdlib/queue.ml), [`crates/olang-lower-hloml/src/lib.rs`](crates/olang-lower-hloml/src/lib.rs), and [`crates/olang-lower-oml/src/hloml_to_oml.rs`](crates/olang-lower-oml/src/hloml_to_oml.rs).

- `OcmxSummary` exports direct uncurried `@<Unit>__<fn>(%ds, ...)` symbols, default-argument arities, purity flags, and cost-bounded `InlinableHlomlSnippet` bodies across `stdlib` and separate-compilation `-c` units, bypassing dynamic slot wrappers.
- `stdlib/hashtbl.ml` and `stdlib/queue.ml` use single-block OCaml 5 inline-record cells (`Cons { key; data; mutable next }` and `Cons { content; mutable next }`) with zero-allocation in-place bucket-resize relinking and decoupled runtime helpers (`olang_rt_make_vect`, `olang_rt_hashtbl_ctl`) that avoid pulling unreferenced `Array`/`List`/`Seq` units into linked executables.
- `olang-lower-hloml` and `hloml_to_oml` inline `Queue.{create,add,push,take,pop,length}`, `List.{init,fold_left}`, `Array.{init,fold_left}`, first-bucket `Hashtbl.find_opt` probes, tagged-immediate structural `=`/`<>`, and Murmur3-32 `caml_hash` mixing directly in registers.
- **Benchmark profile**: `07_stdlib_hashtbl_map` executes in **`7.75 ms` (`0.64x`) at `-O2` and `7.41 ms` (`0.61x`) at `-O3`** at **`3.0 MiB` Peak RSS** (vs. `3.6 MiB` on `ocamlopt`) and **`861 KiB`** binary size (vs. `1259 KiB` on `ocamlopt`).

### 6. Zero-Cost OS TLS, Pooled `2 MiB` Nurseries, `BiBOP` Slab/Bitmap Major GC & Stack Allocation

**Where**: [`crates/olang-rt/src/ffi/mod.rs`](crates/olang-rt/src/ffi/mod.rs), [`crates/olang-rt/src/gc_slab.rs`](crates/olang-rt/src/gc_slab.rs), [`crates/olang-rt/src/gc_major.rs`](crates/olang-rt/src/gc_major.rs), [`crates/olang-rt/src/gc_minor.rs`](crates/olang-rt/src/gc_minor.rs), and [`crates/olang-lower-oml/src/hloml_passes.rs`](crates/olang-lower-oml/src/hloml_passes.rs).

- `ensure_thread_domain_ctx_ptr()` reads `*mut ThreadDomainContext` via a non-locking OS TLS load (`pthread_getspecific` / Win32 TEB), while `GlobalFfiRuntime` partitions `named_values`, `channels`, `global_roots`, `frametables`, and `minor_arena_pool` into independent lock-ranked subsystems.
- Each domain reserves a demand-paged `2 MiB` (`262,144`-word, `OCAMLRUNPARAM=s=...`-configurable) `mmap` nursery (`0 KiB` initial physical RSS for untouched pages) recycled across `Domain.spawn` lifecycles via `RetiredMinorArenaPool` without blocking parent threads.
- `MajorHeap` uses per-domain size-segregated `32 KiB` `BiBOP` slabs (`PoolSizeClass` `1..=128` words, `DomainMajorSlabCache`) with inline 2-bit-per-slot mark bitmaps (`O(1)` address-masked marking and `u64::trailing_zeros` word-parallel sweeping) for lock-free minor Cheney promotions, paired with module-private 2-word lock-free inline OO method caches.
- `hloml-stack-alloc` (`hloml.stack_construct_tuple`, `hloml.stack_construct_adt` → `oml.alloc_stack_block`) and tuple SROA lower non-escaping tuples, options, and local blocks to 8-byte-aligned native stack `alloca`s or registers.
- **Benchmark profile**: Suite `MAX-RSS` stays within **`4.8 MiB`** across all 8 workloads (vs. `4.9 MiB` on `ocamlopt`), and `08_multicore_domains_atomics` executes in **`8.26 ms` (`0.78x`) at `-O2` and `5.91 ms` (`0.56x`) at `-O3`** at **`2.8 MiB` Peak RSS** (vs. `3.7 MiB` on `ocamlopt`).

### 7. Persistent `MlirContext`, In-Memory `LlvmDialectBuilder`, Stat-Indexed `stdlib` Cache & Dead-Stripped Linking

**Where**: [`crates/olang-mlir`](crates/olang-mlir), [`crates/olang-codegen/src/llvm_backend.rs`](crates/olang-codegen/src/llvm_backend.rs), [`crates/olang-driver/src/stdlib_cache.rs`](crates/olang-driver/src/stdlib_cache.rs), and [`crates/olang-driver/src/lib.rs`](crates/olang-driver/src/lib.rs).

- `PersistentMlirSession` registers only `func`, `cf`, `arith`, and `llvm` once per driver invocation and lowers `oml` directly in-memory through typed `melior` C-API builders (`LlvmDialectBuilder`) without textual MLIR serialization or re-parsing.
- `@olang_program_entry` (`main`) is synthesized directly via LLVM 23's C API (`emit_startup_entry_object`), `stdlib-stat-index.bin` validates all 71 `stdlib` sources via `(byte_len, mtime_secs, mtime_nanos)` metadata `stat` checks, and `olang-driver` invokes Mach-O `ld` directly on Darwin with `-dead_strip -x -S -exported_symbol _main` (`-Wl,--gc-sections -Wl,-s` on ELF, plus `-flto=thin` ThinLTO support).
- **Benchmark profile**: Warm compile + link across the 8-workload suite completes in **`803.77 ms` (`0.45x`) at `-O2` and `834.63 ms` (`0.47x`) at `-O3`** vs. `1774.30 ms` on `ocamlopt.opt 5.5.2` (faster on 8 of 8 workloads), with **`647 KiB`** average linked binary size (vs. `640 KiB` on `ocamlopt`).

---

## Notes & History

### Performance Changelog

Summary of how `olang` performance progressed from `0.0.1` to `0.0.2` across optimization milestones on the 8-workload OCaml `5.5.2` suite (`arm64-apple-darwin`, LLVM/MLIR 23, `hyperfine 2.0.0`):

| Milestone | Suite Run (`-O2` / `-O3`) | vs. `ocamlopt 5.5.2` (`-O3`) | Warm Compile (`-O2` / `-O3`) | Max Peak RSS | Avg Binary Size |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Initial benchmark baseline (`af82908`) | `1863.66 ms` / `1828.00 ms` | `5.87x` (`1/8` faster) | `1587.21 ms` / `1585.63 ms` | `83.5 MiB` | `3165 KiB` |
| Statepoint GC, BiBOP slabs, in-memory LLVM & SIMD (`89ca5b6`) | `222.11 ms` / `210.71 ms` | `0.61x` (`2/8` faster) | `1190.63 ms` / `1208.81 ms` | `10.3 MiB` | `1602 KiB` |
| Closure devirt, inline `Stdlib` intrinsics, arena pool & dead-strip (`205c9a7`) | **`110.06 ms` / `108.10 ms`** | **`0.34x` (`8/8` faster)** | **`803.77 ms` / `834.63 ms`** | **`4.8 MiB`** | **`647 KiB`** |

Key engineering changes behind these improvements (`1828.00 ms` → `108.10 ms` total runtime, `83.5 MiB` → `4.8 MiB` Peak RSS, `1585.63 ms` → `803.77 ms` warm compile, `3165 KiB` → `647 KiB` average binary size):

- **LLVM 23 `gc.statepoint` Stackmaps & `gc-leaf-function` Analysis**: Replaced volatile `%gc_frame` shadow-stack `alloca` root spills and forced frame pointers with `ptr addrspace(1)` statepoint relocation (`StackMap` v3 `FrametableRegistry`), `ImmediateInt63` register parity tracking, `FramePointerMode::None`, and safepoint-free `gc-leaf-function` SCCs (`01` improved `166.01 ms` → `52.74 ms`; `05` improved `227.69 ms` → `9.75 ms` at `-O2`).
- **Multi-Block Algebraic Effect Fusion & Fiber Stack Pooling**: Enabled direct `hloml` effect intrinsics when `Stdlib` is linked, extended `fuse_local_effects` across multi-block pattern-matched `effc` dispatchers, omitted unused `@Effect__init` startup calls, and replaced `128 MiB` virtual fiber mappings with pooled guard-paged stack segments (`02` improved `111.49 ms` / `26.1 MiB` → `5.56 ms` / `2.1 MiB`).
- **Multi-Block `ref` SROA, Static `floatarray` Lowering & NEON/AVX2 SIMD**: Promoted non-escaping mutable `ref` cells to unboxed `f64`/`i64` SSA block parameters (`hloml-sroa-refs`), specialized static `UniformFloat64` arrays without dynamic `Double_array_tag` checks, hoisted provable `for`-loop bounds checks, and emitted disjoint LLVM `!alias.scope` / `!noalias` metadata for `<2 x double>` FMA vectorization (`04` improved `806.59 ms` → `6.24 ms`).
- **Functor/Combinator Specialization, Homogeneous Closure-Array Devirtualization & Inline Dispatch**: Specialized functors, first-class modules, curried combinators, and homogeneous closure arrays into direct calls; emitted `@__olang_static_clos_*` globals for zero-capture closures; added inline `closinfo` exact-arity dispatch (`1..=4` args) and stack-buffered `InlineArgBuffer<16>` slow paths instead of `Vec` heap allocations; and sank branching tail returns to `musttail` (`03` improved `294.22 ms` → `8.34 ms`; `06` improved `97.29 ms` → `6.67 ms`).
- **`.ocmx` Cross-Module Inlining, Single-Block `Stdlib` Containers & Inline Hashing**: Wired `.ocmx` direct `@<Unit>__<fn>` symbols and cross-module `hloml` snippet inlining, refactored `Hashtbl` and `Queue` to single-block inline-record cells decoupled from `Array`/`List`/`Seq`, and inlined `Queue`/`List`/`Array` hot operations plus immediate Murmur3-32 `caml_hash` mixing (`07` improved `103.63 ms` / `26.8 MiB` → `7.41 ms` / `3.0 MiB`).
- **OS TLS Domain State, Pooled `2 MiB` Nurseries, `BiBOP` Major Heap & Stack Allocation**: Replaced mutex-locked `ThreadId` domain lookups and `BTreeMap` major-heap tracking with single-load OS TLS, fine-grained lock-ranked runtime registries, demand-paged `2 MiB` minor arenas recycled via `RetiredMinorArenaPool`, per-domain `32 KiB` `BiBOP` bitmap slabs, and `hloml-stack-alloc` native `alloca` promotion (`05` Peak RSS improved `83.5 MiB` → `4.8 MiB`; `08` improved `21.08 ms` → `5.91 ms`).
- **Single-Context In-Memory MLIR/LLVM Lowering, Stat-Indexed `stdlib` Cache & Dead-Stripped Linking**: Replaced dual per-unit `MlirContext` registration and textual MLIR round-trips with `PersistentMlirSession` + C-API `LlvmDialectBuilder`, `< 1 ms` C-API `@olang_program_entry` object emission, `(size, mtime)` `stdlib-stat-index.bin` validation, and direct `-dead_strip -x -S -exported_symbol _main` Mach-O linking (warm compile improved `1585.63 ms` → `803.77 ms`; average binary size improved `3165 KiB` → `647 KiB`).
