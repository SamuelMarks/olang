<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->

# `olang` vs. Official OCaml 5.5.2 — Benchmarks & Performance Architecture

This document presents reproducible compile-time, run-time, resident memory (Peak RSS), and binary-size benchmarks comparing **`olang` `0.0.2`** (native `-O2`/`-O3` and WebAssembly `wasm32-wasip1` / `wasm32-wasip1-threads` on `wasmtime`, built atop **MLIR 23** and **LLVM 23**) against the **official OCaml `5.5.2` native compiler (`ocamlopt.opt -O2`)**.

Across the 8-workload `v0.0.2` reference baseline measured below (with [`benchmarks/suite/`](benchmarks/suite/) now expanded to 9 clean-room workloads `01`–`09`):
- **Native (`arm64-apple-darwin`)**: `olang` outperforms `ocamlopt.opt 5.5.2` on **8 of 8 workloads in both execution time (`0.35x` total at `-O2`, `0.34x` at `-O3`) and warm compile + link latency (`0.45x` at `-O2`, `0.47x` at `-O3`)**, while maintaining lower or equal Peak RSS (`4.8 MiB` max vs. `4.9 MiB`) and parity in average linked executable size (`647 KiB` vs. `640 KiB`).
- **WebAssembly (`wasm32-wasip1` & `wasm32-wasip1-threads` on `wasmtime`)**: `olang` completes the 8-workload suite in **`204.41 ms` (`0.50x`) at `-O2` and `197.99 ms` (`0.48x`) at `-O3 -flto=thin --wasm-opt=O3`** vs. `410.69 ms` on native `ocamlopt.opt 5.5.2` (**over `2x` faster than native `ocamlopt`** even with `wasmtime` startup and Cranelift JIT compilation included inside every timed sample), with **`364 KiB` average `.wasm` binary size** (vs. `640 KiB` native `ocamlopt`; `127.3 KiB` raw / `45.2 KiB` gzipped minimal freestanding `hello.wasm`).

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

# Cross-compile all 9 workloads in `benchmarks/suite/` to WebAssembly (`wasm32-wasip1` / `wasm32-wasip1-threads`),
# execute under `wasmtime` vs. native `ocamlopt.opt 5.5.2`, and update the WASM table:
./benchmarks/run_benchmarks.sh --wasm --warmup 2 --runs 5
```

> [!NOTE]
> **Surgical Table Updates**: [`benchmarks/run_benchmarks.sh`](benchmarks/run_benchmarks.sh) (and [`benchmarks/run_benchmarks.ps1`](benchmarks/run_benchmarks.ps1)) invokes `olang-test benchmark` ([`crates/olang-test/src/benchmark.rs`](crates/olang-test/src/benchmark.rs)), which replaces **only** the Markdown lines bounded by standalone `<!-- BENCHMARK_TABLE_START -->` / `<!-- BENCHMARK_TABLE_END -->` markers (or `<!-- WASM_BENCHMARK_TABLE_START -->` / `<!-- WASM_BENCHMARK_TABLE_END -->` under `--wasm`) below. All surrounding headings, methodology notes, architectural sections, and changelog entries remain byte-for-byte intact.

### Measurement Methodology

1. **Release-Profile Compiler & Runtime**: Both `olang` (`olang-driver`) and the static runtime archive (`libolang_rt.a` from `olang-rt`) are compiled with `cargo build --release --locked` before any timing begins.
2. **Differential Behavioral Gate**: Inside an isolated per-benchmark directory (`target/benchmarks-work/<stem>/`), every `.ml` source is compiled and executed under `ocamlopt.opt -O2`, `olang -O2`, and `olang -O3` with `OCAMLRUNPARAM=b=0`. Any non-zero exit code or byte-level `stdout` divergence aborts the benchmark run immediately.
3. **Warm `stdlib` Cache Isolation**: Executing the behavioral parity check warms `olang`'s content-addressed per-unit-mask standard library archive (`libolang_stdlib_<mask>.a` and demand-loaded binary `.cmi`/`.ocmi` v2 & `.cmx`/`.ocmx` summaries in `olang-stdlib-cache`), matching `ocamlopt.opt`'s prebuilt `stdlib.cmxa` baseline.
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
| [`01_int63_scalar_collatz_crc`](benchmarks/suite/bench_01_int63_scalar_collatz_crc.ml) | `400,000` outer `[@tailcall]` rounds of bounded 63-bit Collatz trajectories + two-byte IEEE 802.3 CRC-32 (`0xedb8_8320`) polynomial bit mixing with zero heap allocation (`v0.0.2` baseline table: `40,000,000`-step 16-term 63-bit tagged linear combination) |
| [`02_effect_linear_state_reader`](benchmarks/suite/bench_02_effect_linear_state_reader.ml) | `25,000` OCaml 5.3 deep `Ask_bias`/`Add_state` + non-tail-resumptive `Scale_non_tail` iterations and `1,500` cooperative `Yield_fiber`/`Fork_fiber` scheduler rounds across 5 fibers (`v0.0.2` baseline table: `1,500,000` local tail-resumptive `match ... with effect` iterations) |
| [`03_functor_monoid_specialization`](benchmarks/suite/bench_03_functor_monoid_specialization.ml) | `500,000` iterations of parameterized `MakeAccumulator` functor calls + unpacked first-class `(module RING)` dispatch |
| [`04_float_nbody_simd`](benchmarks/suite/bench_04_float_nbody_simd.ml) | `2,500` timesteps of 32-body coupled-oscillator integration (`2,560,000` inner `float ref` + `float array` updates) |
| [`05_adt_binary_tree_gc`](benchmarks/suite/bench_05_adt_binary_tree_gc.ml) | Persistent depth-13 binary tree + `180` ephemeral depth-11 trees stressing minor bump allocation, Cheney promotion, and major mark/sweep |
| [`06_higher_order_closures`](benchmarks/suite/bench_06_higher_order_closures.ml) | `250,000` indirect applications over a 16-entry array of partially applied curried `compose` closures |
| [`07_stdlib_hashtbl_map`](benchmarks/suite/bench_07_stdlib_hashtbl_map.ml) | `20,000` cross-module `Stdlib` `Hashtbl.find_opt`/`replace`, `Queue.add`/`take`, and `List.init`/`fold_left` operations |
| [`08_multicore_domains_atomics`](benchmarks/suite/bench_08_multicore_domains_atomics.ml) | 4 parallel `Domain.spawn` OS threads performing local tuple allocations and contended `Atomic.fetch_and_add` RMWs |
| [`09_non_tail_fiber_numerical_modules`](benchmarks/suite/bench_09_non_tail_fiber_numerical_modules.ml) | `120` calibration rounds combining a parameterized `MakeCalibrator` functor (composite Simpson quadrature + bracketed secant/bisection root solver) with a depth-5 non-tail-resumptive binary `Effect.Deep.continue` fiber tree *(added post-`v0.0.2` baseline)* |

---

## WebAssembly Benchmark Results (`olang 0.0.2` `wasm32-wasip1` / `wasip1-threads` on Wasmtime vs. Native `ocamlopt 5.5.2`)

The table below compares **`olang` `0.0.2` cross-compiled to WebAssembly** (`wasm32-wasip1` for `01`..`07` and `wasm32-wasip1-threads` for `08_multicore_domains_atomics`, at `-O2` and `-O3 -flto=thin --wasm-opt=O3`) and executed under **`wasmtime`** (`-W tail-call=y -W exceptions=y`, plus `-S threads=y -W threads=y` on `08`) directly against **native host `ocamlopt.opt 5.5.2 -O2`** (including `wasmtime` startup + Cranelift JIT compilation inside each timed `hyperfine` sample):

<!-- WASM_BENCHMARK_TABLE_START -->

| Benchmark | `ocamlopt 5.5.2` Native Run | `olang wasm32 -O2` `wasmtime` Run | `olang wasm32 -O3` `wasmtime` Run | Compile Warm (`ocamlopt` / `wasm -O2` / `wasm -O3`) | Peak RSS (`ocamlopt` / `wasm -O2` / `wasm -O3`) | Binary Size (`ocamlopt` / `.wasm -O2` / `.wasm -O3`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_int63_scalar_collatz_crc` | 266.69 ms ± 9.90 ms | 39.52 ms ± 1.41 ms (**0.15x**) | 37.48 ms ± 2.89 ms (**0.14x**) | 684.72 ms / 822.14 ms / 2500.76 ms | 2.1 MiB / 19.3 MiB / 19.2 MiB | 376 KiB / 336 KiB / 330 KiB |
| `02_effect_linear_state_reader` | 62.33 ms ± 18.18 ms | 23.56 ms ± 7.46 ms (**0.38x**) | 19.60 ms ± 1.49 ms (**0.31x**) | 755.98 ms / 939.50 ms / 1675.11 ms | 4.7 MiB / 19.2 MiB / 19.2 MiB | 1061 KiB / 336 KiB / 330 KiB |
| `03_functor_monoid_specialization` | 27.14 ms ± 9.06 ms | 22.90 ms ± 2.45 ms (**0.84x**) | 24.10 ms ± 10.10 ms (**0.89x**) | 760.94 ms / 1130.76 ms / 3321.18 ms | 2.1 MiB / 19.2 MiB / 19.2 MiB | 377 KiB / 336 KiB / 330 KiB |
| `04_float_nbody_simd` | 14.19 ms ± 13.67 ms | 22.82 ms ± 4.28 ms (**1.61x**) | 24.92 ms ± 3.47 ms (**1.76x**) | 531.13 ms / 946.26 ms / 1945.41 ms | 2.3 MiB / 19.3 MiB / 19.3 MiB | 528 KiB / 337 KiB / 332 KiB |
| `05_adt_binary_tree_gc` | 10.46 ms ± 1.32 ms | 22.50 ms ± 1.25 ms (**2.15x**) | 22.35 ms ± 0.70 ms (**2.14x**) | 472.42 ms / 557.34 ms / 1129.19 ms | 4.9 MiB / 21.3 MiB / 21.3 MiB | 376 KiB / 337 KiB / 331 KiB |
| `06_higher_order_closures` | 7.90 ms ± 1.46 ms | 26.97 ms ± 2.17 ms (**3.41x**) | 24.26 ms ± 2.03 ms (**3.07x**) | 497.75 ms / 561.53 ms / 1186.77 ms | 2.2 MiB / 19.3 MiB / 19.3 MiB | 528 KiB / 339 KiB / 333 KiB |
| `07_stdlib_hashtbl_map` | 14.73 ms ± 1.32 ms | 28.72 ms ± 4.47 ms (**1.95x**) | 28.73 ms ± 3.21 ms (**1.95x**) | 629.09 ms / 748.34 ms / 2209.51 ms | 3.6 MiB / 20.3 MiB / 20.3 MiB | 1259 KiB / 364 KiB / 357 KiB |
| `08_multicore_domains_atomics` | 7.25 ms ± 0.23 ms | 17.42 ms ± 0.84 ms (**2.40x**) | 16.54 ms ± 0.18 ms (**2.28x**) | 502.14 ms / 4058.84 ms / 4599.44 ms | 3.6 MiB / 26.0 MiB / 25.8 MiB | 611 KiB / 586 KiB / 569 KiB |
| **TOTAL / MAX-RSS / AVG-SIZE** | **410.69 ms** | **204.41 ms (0.50x)** | **197.99 ms (0.48x)** | **4834.17 ms / 9764.70 ms / 18567.38 ms** | **4.9 MiB / 26.0 MiB / 25.8 MiB** | **640 KiB / 371 KiB / 364 KiB** |

<!-- WASM_BENCHMARK_TABLE_END -->

### WebAssembly Execution & Lowering Architecture

- **Uniform 64-Bit OCaml Value ABI on `wasm32` (`i64`)**: `olang` preserves full 63-bit OCaml `int` precision (`Int.min_int` / `Int.max_int`) across 32-bit linear memory by passing all OCaml values as `i64` WebAssembly locals (`LSB = 1` immediate, `LSB = 0` zero-extended 32-bit heap address) and tracing boxed heap pointers through an explicit linear-memory shadow stack (`GcRootLoweringMode::WasmLinearShadowStack`) rather than `gc.statepoint`.
- **Hardware-Mapped Wasm Proposals (`tail-call`, `simd128`, `exception-handling`, `threads`)**: `[@tailcall]` lowers to WebAssembly `return_call` / `return_call_indirect`, static `floatarray` kernels lower to `v128` `f64x2` SIMD128 instructions, `raise` / `try ... with` unwind zero-cost via native WebAssembly Exception Handling tags (`--wasm-eh=native`), and `08_multicore_domains_atomics` spawns parallel WASI threads over shared linear memory using `i64.atomic.rmw` and `memory.atomic.{wait32,notify}`.
- **SCC-Scoped Demand-Driven `Asyncify` (`--wasm-effects=auto`)**: Post-optimization `classify_oml_effect_usage` inspects lowered `oml` before linking; when algebraic effects are absent or fuse completely via `hloml-fuse-local-effects` (as in the `v0.0.2` tail-resumptive `02` baseline), `olang` links lightweight no-op fiber stubs and runs `wasm-opt -O3` **without** `--asyncify`. When a workload captures non-local continuations (such as the cooperative fiber scheduler in expanded `02` or the binary fiber tree in `09`), `olang` scopes Binaryen `Asyncify` (`asyncify-onlylist`) strictly to effect-capturing call-graph SCCs while desugaring `return_call` across instrumented boundaries so pure recursive functions retain WebAssembly tail-call optimization.

---

## Performance Architecture

`olang` pairs **100% semantic conformance** (`199/199` `llvm-lit` & differential oracle tests across `28` suites, `38/38` multi-module external corpus builds across `multicoretests`, `sandmark`, `janestreet-base`, `qcheck`, and `alcotest`, plus `1,000+` contiguous 4-way differential fuzz seeds verified across `ocamlopt.opt 5.5.2`, `olang` native, `olang --target wasm32-wasip1` on `wasmtime`, and `olang-bc`), **100% documentation coverage** (`457/457` files), and **100.00% function/line/branch test coverage** (`10,000` bps) with a two-tier MLIR (`hloml` → `oml`) + LLVM 23 backend and a contention-isolated multicore/fiber runtime (`olang-rt`):

```mermaid
flowchart LR
  SRC["OCaml 5.5.2 Source + .cmi/.ocmi & .cmx/.ocmx"] --> HLOML["hloml MLIR\n(Effect Fusion, ref/Tuple SROA, Stack Alloc,\nUnboxed Workers, Maranget Switch & TMC)"]
  HLOML --> OML["oml MLIR\n(Static floatarray Bounds Hoisting,\nImmediate Parity, Bump Coalescing,\ngc-leaf SCCs & Inline Hash/Eq)"]
  OML --> LLVM["LLVM 23 (Single MlirContext)\n(gc.statepoint & WasmLinearShadowStack,\nNEON/AVX2/SIMD128 & Wasm return_call)"]
  LLVM --> RT["olang-rt + Dead-Stripped Stdlib\n(OS TLS & WASI Threads, Parallel Minor GC,\nConcurrent SATB BiBOP GC & 2 KiB Fibers)"]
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
- For general non-local or captured continuations that require runtime fibers, `DomainFiberEngine` allocates compact `2 KiB` dynamically grown stack segments recycled through a per-domain `FiberStackPool` upon `olang_rt_runstack` completion, refreshes `%domain` TLS/register state across cross-domain fiber migrations and leak-free `%reperform` forwards, and recovers from deep recursion via `sigaltstack` / Win32 VEH `Stack_overflow` unwinding across `x86_64`, `aarch64`, `riscv64`, `s390x`, and `ppc64le`.
- **Benchmark profile**: `02_effect_linear_state_reader` executes in **`6.07 ms` (`0.25x`) at `-O2` and `5.56 ms` (`0.23x`) at `-O3`** (`> 4x` faster than `ocamlopt 5.5.2`) at **`2.1 MiB` Peak RSS** (`2.2x` lower RSS than `ocamlopt`'s `4.6 MiB`) and **`586 KiB`** binary size (vs. `1061 KiB`).

### 3. Local `ref` SROA (`hloml-sroa-refs`), Static `floatarray` Specialization & LLVM 23 SIMD

**Where**: [`crates/olang-lower-oml/src/sroa_refs.rs`](crates/olang-lower-oml/src/sroa_refs.rs), [`crates/olang-lower-hloml/src/lib.rs`](crates/olang-lower-hloml/src/lib.rs), and [`crates/olang-lower-oml/src/oml_passes.rs`](crates/olang-lower-oml/src/oml_passes.rs).

- `hloml-sroa-refs` (`sroa_local_refs`) promotes non-escaping 1-field mutable `ref` cells across multi-block CFGs into SSA block parameters ahead of `unbox_scalars_and_fold`, keeping `!hloml.float` and `!hloml.int` loop accumulators in unboxed `f64` / `i64` registers with zero `oml.box_float` heap allocations and zero `@caml_modify` barriers.
- `olang-sema` and `olang-lower-hloml` propagate static `ArrayStorageKind::UniformFloat64` (`float array` / `floatarray`) to dedicated `hloml.float_array_{alloc,get,set,len}` and unboxed `f64` `oml` operations with inline `Array.init` specialization.
- `elide_provable_float_array_bounds` proves `0 <= idx < const_len` across canonical `for` loops to omit `@caml_array_bound_error` branches and attaches disjoint LLVM `!alias.scope` / `!noalias` metadata so LLVM 23's `LoopVectorize` and `SLPVectorizer` emit packed `<2 x double>` ARM64 NEON / x86-64 AVX2 FMA instructions.
- **Benchmark profile**: `04_float_nbody_simd` executes in **`6.24 ms` (`0.53x`) at `-O2` and `6.44 ms` (`0.55x`) at `-O3`** at **`2.1 MiB` Peak RSS**, executing zero heap float allocations across all `2,560,000` inner oscillator updates.

### 4. Functor Specialization, Unboxed Scalar Worker/Wrappers, Maranget Switch DAGs & Inline Closure Dispatch

**Where**: [`crates/olang-lower-oml/src/hloml_passes.rs`](crates/olang-lower-oml/src/hloml_passes.rs), [`crates/olang-lower-hloml/src/pattern_compile.rs`](crates/olang-lower-hloml/src/pattern_compile.rs), [`crates/olang-lower-hloml/src/tmc_lower.rs`](crates/olang-lower-hloml/src/tmc_lower.rs), [`crates/olang-lower-oml/src/oml_to_llvm.rs`](crates/olang-lower-oml/src/oml_to_llvm.rs), and [`crates/olang-rt/src/ffi/runtime_ops.rs`](crates/olang-rt/src/ffi/runtime_ops.rs).

- `specialize_modules`, `devirtualize_closures`, `inline_single_call_private_helpers`, and `devirtualize_homogeneous_closure_arrays` specialize `apply_functor`, fold `pack_module` → `unpack_module` first-class module dictionaries, specialize partially applied curried combinators (`compose`), emit unboxed scalar worker/wrapper pairs and `[@@unboxed]` single-field projections, compile pattern matrices into Maranget `llvm.switch` decision DAGs, apply mutual/nested destination-passing `[@tail_mod_cons]`, share per-class vtables, devirtualize non-escaping homogeneous closure arrays (`Array.init`, `Array.make`, `[| ... |]`) into direct register calls, and promote zero-capture closures to read-only static globals (`@__olang_static_clos_*`).
- `emit_apply_closure_llvm` emits an inline `closinfo` exact-arity fast path (`1..=4` arguments) dispatching `%code_ptr(%ds, %clos, %args...)` directly in registers without entering the runtime, while generic curried/over-applied paths use stack-allocated `InlineArgBuffer<16>` (`olang_rt_apply1..4`) with zero heap buffer allocations and `sink_tail_returns` enables `musttail` across branching CFGs.
- **Benchmark profile**: `03_functor_monoid_specialization` runs in **`8.34 ms` (`0.42x`) at `-O2` and `11.52 ms` (`0.59x`) at `-O3`**, and `06_higher_order_closures` runs in **`7.35 ms` (`0.76x`) at `-O2` and `6.67 ms` (`0.69x`) at `-O3`**.

### 5. `.ocmx` Cross-Module Direct Calls, Single-Block `Hashtbl`/`Queue` & Inline Immediate Hashing

**Where**: [`crates/olang-codegen/src/ocmx.rs`](crates/olang-codegen/src/ocmx.rs), [`stdlib/hashtbl.ml`](stdlib/hashtbl.ml), [`stdlib/queue.ml`](stdlib/queue.ml), [`crates/olang-lower-hloml/src/lib.rs`](crates/olang-lower-hloml/src/lib.rs), and [`crates/olang-lower-oml/src/hloml_to_oml.rs`](crates/olang-lower-oml/src/hloml_to_oml.rs).

- `O(1)` demand-loaded binary `.cmi`/`.ocmi` v2 interface graphs and `OcmxSummary` (`.cmx`/`.ocmx`) export direct uncurried `@<Unit>__<fn>(%ds, ...)` symbols, unboxed scalar worker signatures, default-argument arities, purity flags, and cost-bounded `InlinableHlomlSnippet` bodies across `stdlib` and separate-compilation `-c` units, bypassing dynamic slot wrappers.
- `stdlib/hashtbl.ml` and `stdlib/queue.ml` use single-block OCaml 5 inline-record cells (`Cons { key; data; mutable next }` and `Cons { content; mutable next }`) with zero-allocation in-place bucket-resize relinking and decoupled runtime helpers (`olang_rt_make_vect`, `olang_rt_hashtbl_ctl`) that avoid pulling unreferenced `Array`/`List`/`Seq` units into linked executables.
- `olang-lower-hloml` and `hloml_to_oml` inline `Queue.{create,add,push,take,pop,length}`, `List.{init,fold_left}`, `Array.{init,fold_left}`, first-bucket `Hashtbl.find_opt` probes, tagged-immediate structural `=`/`<>`, and Murmur3-32 `caml_hash` mixing directly in registers.
- **Benchmark profile**: `07_stdlib_hashtbl_map` executes in **`7.75 ms` (`0.64x`) at `-O2` and `7.41 ms` (`0.61x`) at `-O3`** at **`3.0 MiB` Peak RSS** (vs. `3.6 MiB` on `ocamlopt`) and **`861 KiB`** binary size (vs. `1259 KiB` on `ocamlopt`).

### 6. Zero-Cost OS TLS, Parallel STW `2 MiB` Nurseries, Concurrent SATB `BiBOP` Major GC & Stack Allocation

**Where**: [`crates/olang-rt/src/ffi/mod.rs`](crates/olang-rt/src/ffi/mod.rs), [`crates/olang-rt/src/gc_slab.rs`](crates/olang-rt/src/gc_slab.rs), [`crates/olang-rt/src/gc_major.rs`](crates/olang-rt/src/gc_major.rs), [`crates/olang-rt/src/gc_minor.rs`](crates/olang-rt/src/gc_minor.rs), and [`crates/olang-lower-oml/src/hloml_passes.rs`](crates/olang-lower-oml/src/hloml_passes.rs).

- `ensure_thread_domain_ctx_ptr()` reads `*mut ThreadDomainContext` via a non-locking OS TLS load (`pthread_getspecific` / Win32 TEB), while `GlobalFfiRuntime` partitions `named_values`, `channels`, `global_roots`, `frametables`, and `minor_arena_pool` into independent lock-ranked subsystems.
- Each domain reserves a demand-paged `2 MiB` (`262,144`-word, `OCAMLRUNPARAM=s=...`-configurable) `mmap` nursery (`0 KiB` initial physical RSS for untouched pages) collected via parallel STW minor GC and recycled across `Domain.spawn` lifecycles via `RetiredMinorArenaPool` without blocking parent threads.
- `MajorHeap` uses per-domain size-segregated `32 KiB` `BiBOP` slabs (`PoolSizeClass` `1..=128` words, `DomainMajorSlabCache`) with inline 2-bit-per-slot mark bitmaps (`O(1)` address-masked marking and `u64::trailing_zeros` word-parallel sweeping), concurrent mutator-paced Yuasa SATB major mark/sweep slices with live promotion shading, evacuating BiBOP `Gc.compact`, deferred-safepoint `Gc.Memprof`, OCaml 5.4/5.5 `Gc.ramp_up` and `Gc.Tweak` controls, and module-private 2-word lock-free inline OO method caches.
- `hloml-stack-alloc` (`hloml.stack_construct_tuple`, `hloml.stack_construct_adt` → `oml.alloc_stack_block`) and tuple SROA lower non-escaping tuples, options, and local blocks to 8-byte-aligned native stack `alloca`s or registers.
- **Benchmark profile**: Suite `MAX-RSS` stays within **`4.8 MiB`** across all 8 workloads (vs. `4.9 MiB` on `ocamlopt`), and `08_multicore_domains_atomics` executes in **`8.26 ms` (`0.78x`) at `-O2` and `5.91 ms` (`0.56x`) at `-O3`** at **`2.8 MiB` Peak RSS** (vs. `3.7 MiB` on `ocamlopt`).

### 7. Persistent `MlirContext`, In-Memory `LlvmDialectBuilder`, Stat-Indexed `stdlib` Cache & Dead-Stripped Linking

**Where**: [`crates/olang-mlir`](crates/olang-mlir), [`crates/olang-codegen/src/llvm_backend.rs`](crates/olang-codegen/src/llvm_backend.rs), [`crates/olang-driver/src/stdlib_cache.rs`](crates/olang-driver/src/stdlib_cache.rs), and [`crates/olang-driver/src/lib.rs`](crates/olang-driver/src/lib.rs).

- `PersistentMlirSession` registers only `func`, `cf`, `arith`, and `llvm` once per driver invocation and lowers `oml` directly in-memory through typed `melior` C-API builders (`LlvmDialectBuilder`) without textual MLIR serialization or re-parsing.
- `@olang_program_entry` (`main`) is synthesized directly via LLVM 23's C API (`emit_startup_entry_object`), multi-unit builds compile topological Kahn dependency waves in parallel across CPU cores, `stdlib-stat-index.bin` validates all 80 `stdlib` units (`160` `.ml`/`.mli` sources) via `(byte_len, mtime_secs, mtime_nanos)` metadata `stat` checks, and `olang-driver` invokes Mach-O `ld` directly on Darwin with `-dead_strip -x -S -exported_symbol _main` (`-Wl,--gc-sections -Wl,-s` with default PIE on ELF, plus `-flto=thin` ThinLTO and span-exact `-g` DWARF / linker-registered PC backtrace tables).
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
| WebAssembly (`wasm32-wasip1`/`threads` on `wasmtime`, `002664f`) | **`204.41 ms` / `197.99 ms`** | **`0.48x` vs. native `ocamlopt`** | **`9764.70 ms` / `18567.38 ms`** | **`25.8 MiB` (`wasmtime`)** | **`364 KiB` (`.wasm`)** |

Key engineering changes behind these improvements (`1828.00 ms` → `108.10 ms` total runtime, `83.5 MiB` → `4.8 MiB` Peak RSS, `1585.63 ms` → `803.77 ms` warm compile, `3165 KiB` → `647 KiB` average binary size):

- **LLVM 23 `gc.statepoint` Stackmaps & `gc-leaf-function` Analysis**: Replaced volatile `%gc_frame` shadow-stack `alloca` root spills and forced frame pointers with `ptr addrspace(1)` statepoint relocation (`StackMap` v3 `FrametableRegistry`), `ImmediateInt63` register parity tracking, `FramePointerMode::None`, and safepoint-free `gc-leaf-function` SCCs (`01` improved `166.01 ms` → `52.74 ms`; `05` improved `227.69 ms` → `9.75 ms` at `-O2`).
- **Multi-Block Algebraic Effect Fusion & Fiber Stack Pooling**: Enabled direct `hloml` effect intrinsics when `Stdlib` is linked, extended `fuse_local_effects` across multi-block pattern-matched `effc` dispatchers, omitted unused `@Effect__init` startup calls, and replaced `128 MiB` virtual fiber mappings with pooled guard-paged stack segments (`02` improved `111.49 ms` / `26.1 MiB` → `5.56 ms` / `2.1 MiB`).
- **Multi-Block `ref` SROA, Static `floatarray` Lowering & NEON/AVX2 SIMD**: Promoted non-escaping mutable `ref` cells to unboxed `f64`/`i64` SSA block parameters (`hloml-sroa-refs`), specialized static `UniformFloat64` arrays without dynamic `Double_array_tag` checks, hoisted provable `for`-loop bounds checks, and emitted disjoint LLVM `!alias.scope` / `!noalias` metadata for `<2 x double>` FMA vectorization (`04` improved `806.59 ms` → `6.24 ms`).
- **Functor/Combinator Specialization, Homogeneous Closure-Array Devirtualization & Inline Dispatch**: Specialized functors, first-class modules, curried combinators, and homogeneous closure arrays into direct calls; emitted `@__olang_static_clos_*` globals for zero-capture closures; added inline `closinfo` exact-arity dispatch (`1..=4` args) and stack-buffered `InlineArgBuffer<16>` slow paths instead of `Vec` heap allocations; and sank branching tail returns to `musttail` (`03` improved `294.22 ms` → `8.34 ms`; `06` improved `97.29 ms` → `6.67 ms`).
- **`.ocmx` Cross-Module Inlining, Single-Block `Stdlib` Containers & Inline Hashing**: Wired `.ocmx` direct `@<Unit>__<fn>` symbols and cross-module `hloml` snippet inlining, refactored `Hashtbl` and `Queue` to single-block inline-record cells decoupled from `Array`/`List`/`Seq`, and inlined `Queue`/`List`/`Array` hot operations plus immediate Murmur3-32 `caml_hash` mixing (`07` improved `103.63 ms` / `26.8 MiB` → `7.41 ms` / `3.0 MiB`).
- **OS TLS Domain State, Pooled `2 MiB` Nurseries, `BiBOP` Major Heap & Stack Allocation**: Replaced mutex-locked `ThreadId` domain lookups and `BTreeMap` major-heap tracking with single-load OS TLS, fine-grained lock-ranked runtime registries, demand-paged `2 MiB` minor arenas recycled via `RetiredMinorArenaPool`, per-domain `32 KiB` `BiBOP` bitmap slabs, and `hloml-stack-alloc` native `alloca` promotion (`05` Peak RSS improved `83.5 MiB` → `4.8 MiB`; `08` improved `21.08 ms` → `5.91 ms`).
- **Single-Context In-Memory MLIR/LLVM Lowering, Stat-Indexed `stdlib` Cache & Dead-Stripped Linking**: Replaced dual per-unit `MlirContext` registration and textual MLIR round-trips with `PersistentMlirSession` + C-API `LlvmDialectBuilder`, `< 1 ms` C-API `@olang_program_entry` object emission, `(size, mtime)` `stdlib-stat-index.bin` validation, and direct `-dead_strip -x -S -exported_symbol _main` Mach-O linking (warm compile improved `1585.63 ms` → `803.77 ms`; average binary size improved `3165 KiB` → `647 KiB`).
- **WebAssembly 64-Bit Value ABI, `return_call`, SIMD128, Demand-Driven `Asyncify` & Leaf Dead-Stripping**: Preserved 63-bit `OcamlInt63` in hardware Wasm `i64` registers with `WasmLinearShadowStack` exact GC rooting, lowered tail calls to `return_call` / `return_call_indirect` and `floatarray` loops to `v128` SIMD128, gated Binaryen `--asyncify` and `@__olang_wasm_drive_child_fiber` strictly on unfused non-local effects, and elided unused executable-leaf `hloml.pack_module` allocations (`197.99 ms` / `0.48x` 8-workload `wasmtime` total vs. `410.69 ms` native `ocamlopt`; `364 KiB` average `.wasm` and `127.3 KiB` raw / `45.2 KiB` gzipped freestanding `hello.wasm`).
