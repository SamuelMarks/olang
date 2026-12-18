<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 08 — Runtime Value Representation, GC & C FFI

## Tagged Immediates and Heap Headers

1. Every uniform OCaml runtime value occupies one 64-bit word: if bit `0 == 1`, it encodes a 63-bit signed integer or nullary constructor `(n << 1) | 1`; if bit `0 == 0`, it is a word-aligned pointer to field `0` of a heap block.
2. Immediately preceding field `0` (`ptr[-1]`) sits a 64-bit header word packing `[wosize : 54 | color : 2 | tag : 8]`.
3. Tags `0..=245` denote GC-scanned structured blocks; tags `>= 251` (`No_scan_tag`) contain raw bytes not traversed as pointers (`String_tag = 252`, `Double_tag = 253`, `Double_array_tag = 254`, `Custom_tag = 255`).

## Flat Float Arrays and Generational Write Barriers

1. Arrays whose dynamic elements are `float` use `Double_array_tag = 254` storing unboxed 64-bit IEEE-754 doubles contiguously; polymorphic `Array.get` and `Array.set` inspect the block tag at runtime to box/unbox floats transparently.
2. Initializing stores into newly allocated minor-heap blocks require no barrier; mutating an existing block field (`caml_modify`) records major-to-minor pointers in the remembered set so minor GC updates roots accurately.

## Lazy Weak Ephemerons and Finalisers

1. `Lazy.t` blocks begin with `Lazy_tag = 246`; forcing transitions the block to `Forward_tag = 250` (short-circuited by GC to the target value), raising `Lazy.Undefined` on single-domain re-entrant forcing and `CamlinternalLazy.RacyLazy` on concurrent unsynchronized forcing.
2. `Weak` arrays clear pointers when targets become unreachable across major GC; `Ephemeron.K1`/`K2`/`Kn` retain their data slot iff all key slots remain reachable.
3. `Gc.finalise` and `Gc.finalise_last` enqueue finalization callbacks when target heap blocks become unreachable.

## C Foreign Function Interface

1. `external` declarations call C functions using uniform `value` arguments by default (passing `> 5` arguments via an `argv`/`argn` wrapper in bytecode while passing native arguments directly).
2. `[@@noalloc]` promises the C callee performs zero OCaml heap allocations and raises no exceptions, permitting direct register calls without frame-descriptor root registration.
3. `[@unboxed]` passes raw `double`, `int32_t`, `int64_t`, or `intnat` registers without heap boxing; `[@untagged]` passes untagged `intnat` integers directly.
4. Allocating C stubs register parameter and local `value` roots (`CAMLparam*`, `CAMLlocal*`, `CAMLreturn*`) so concurrent or minor GC updates stack pointers safely.

## Multicore Statistical Memory Profiling

1. Statistical allocation sampling (`Gc.Memprof`) tracks minor and major heap allocations per domain using Poisson-distributed word intervals, invoking user tracker callbacks at safe allocation points across domains and continuation fibers (OCaml 5.3+).

## External Nominal Types

1. Declarations of the form `type t = external "tag"` (and variance-annotated parameterized forms) introduce nominal FFI types that are injective and provably distinct from every built-in type, algebraic type, and `external` type carrying a different tag string (OCaml 5.5+).
2. Type-equality witnesses over distinct `external` nominal types are uninhabited and may be discharged via GADT refutation clauses (`| _ -> .`).

## OCaml 5.5.2 Codegen and GC Invariants

1. Major GC pacing includes `sweep-only` and `idle` slice modes reducing mutator latency when mark queues are empty, and runtime/stdlib lookup paths remain relocatable relative to executable installation prefixes (OCaml 5.5+).
2. Instruction lowering MUST preserve acquire / sequentially consistent ordering on all `Atomic.get` and `[@atomic]` field loads (never folding or reordering them into relaxed plain loads) and MUST evaluate 63-bit immediate range pattern comparisons (`lo..hi`) using signed bounds checks immune to wraparound at extreme `OcamlInt63` boundaries (OCaml 5.5.2 bugfix parity).
3. Binary demarshaling (`Marshal`) MUST validate header magic, object counts, block `wosize` limits, and back-reference offsets prior to allocation (`OSEC-2026-23`), and `Runtime_events` ring-buffer consumers MUST validate head/tail cursors on every read step to guarantee bounds safety and termination (`OSEC-2026-25`, `OSEC-2026-26`).

## Windows MSVC PE COFF and Win64 ARM64 ABI Invariants

1. Internal OCaml lifted functions and direct `.ocmx` cross-module entrypoints MAY use a register-rich tail-call convention (`tailcc`) to guarantee `O(1)` constant-stack mutual tail recursion across arbitrary parameter arities and eliminate per-call 32-byte Win64 shadow-space frames, bridging via C-ABI shims where invoked from C or `olang-rt`.
2. Every lowered native function emitted into a Windows COFF object MUST carry unwind metadata (`uwtable`) generating PE `.pdata` (`RUNTIME_FUNCTION`) and `.xdata` (`UNWIND_INFO`) records so `RtlLookupFunctionEntry` and `RtlVirtualUnwind` (as well as debuggers and ETW profilers) unwind across OCaml, Rust runtime, and C FFI frames deterministically.
3. On PE/COFF executables, LLVM statepoint `.llvm_stackmaps` sections MUST be anchored against `/OPT:REF` dead-stripping via an explicit sentinel symbol and discovered at process startup by parsing the loaded module's PE section headers from `__ImageBase`, recognizing Win64 callee-saved registers `%rsi` and `%rdi` alongside `%rbx`, `%rbp`, and `%r12`..`%r15`.
4. Multi-unit ODR wrapper symbols (`weak_odr` / `linkonce_odr`) emitted into COFF objects MUST be placed in self-named `comdat any` groups, and `-g` debug builds targeting `*-windows-msvc` MUST emit CodeView (`.debug$S`, `.debug$T`, `.debug$H` GHASH) metadata linked into `.pdb` symbol databases.
5. C FFI headers (`<caml/*.h>`) compiled under MSVC MUST annotate non-returning exception raisers with `__declspec(noreturn)` and export `CAMLprim` entrypoints with `__declspec(dllexport)` when building Windows dynamic libraries (`_WINDLL` / `CAML_DLL`).

## WebAssembly Uniform 64-Bit Value ABI Linear Shadow-Stack GC and Host Bindings

1. Across both 32-bit (`wasm32-*`) and 64-bit (`wasm64-*`) WebAssembly targets, `olang` preserves a uniform 64-bit runtime value word (`i64`), 63-bit signed tagged integers (`OcamlInt63`), 64-bit `Nativeint`, and 64-bit `[wosize:54 | color:2 | tag:8]` heap block headers; on `wasm32`, 8-byte-aligned linear-memory block pointers are zero-extended into 64-bit words, and all `CamlDomainState` and `CamlRootsBlock` pointer slots occupy fixed 8-byte aligned cells (`AbiPtr64`).
2. Every indirect function call (`call_indirect`) across closure application and C FFI dispatch on WebAssembly MUST invoke the target function table entry with its exact parameter count and WebAssembly value types (`0` padded variadic or mismatched-arity indirect calls), and internal/cross-module tail calls (`tailcc` / `musttail`) lower under `+tail-call` to WebAssembly `return_call` and `return_call_indirect` instructions executing in `O(1)` VM call-stack space.
3. Because WebAssembly execution frames reside outside linear memory, WebAssembly codegen lowers GC roots via `WasmLinearShadowStack`: functions proven `GcLeaf` and SSA values proven `ImmediateInt63` emit zero shadow-stack frames, while GC-crossing functions link a single coalesced entry-block `CamlRootsBlock` frame into `CamlDomainState::local_roots`, enabling lock-free per-domain `32 KiB` `BiBOP` slab minor promotion without conservative stack scanning.
4. Under `__wasm__`, `<caml/*.h>` defines `value`, `intnat`, `uintnat`, `header_t`, and `mlsize_t` as 64-bit integers (`int64_t` / `uint64_t`), casts block addresses through `uintptr_t` on `wasm32`, and matches the fixed 64-byte `caml__roots_block` layout.
5. Top-level OCaml bindings annotated with `[@@wasm_export "name"]` and `external` declarations annotated with `[@@wasm_import "module" "name"]` bind directly to WebAssembly module exports and imports, pairing with generated ES Module (`.mjs`), TypeScript (`.d.ts`), and WASI Preview 2 WIT (`.wit`) host interfaces.

## C ABI Tag Compatibility Deferred Memprof Safepoints and ASLR-Safe Marshal

1. Exported C allocation entrypoints (`caml_alloc`, `caml_alloc_small`, `caml_alloc_shr`, `caml_alloc_1`..`caml_alloc_9`) accept `tag_t` as C `unsigned int` (`core::ffi::c_uint`) matching `<caml/mlvalues.h>`, route small string and boxed-float/boxed-int allocations through lock-free minor nursery bump allocation with STW-aware locking on slow paths, and represent OCaml exception packets uniformly as standard tag-`0` blocks `[exn_ctor_object_248, arg_1, ..., arg_k]`.
2. `<caml/memory.h>`, `<caml/domain_state.h>`, `<caml/compatibility.h>`, and companion `<caml/*.h>` headers expose zero-call `CAMLparam0` / `CAMLdrop` local-root restoration, generational global root registration, `Caml_state_opt` (`NULL` on unattached foreign C threads), dense `domain_index` slots, `caml_result` / `caml_callback*_res` non-unwinding result APIs, and cross-platform `caml_stat_alloc*` heap helpers on both POSIX and Windows MSVC.
3. Statistical `Gc.Memprof` allocation triggers (`memprof_young_trigger`) integrate directly into `young_limit` without synchronous OCaml callback re-entry inside `caml_alloc_small`, `caml_alloc`, or `caml_alloc_custom`; sampled allocation records enqueue onto a per-domain pending-sample buffer and invoke user tracker callbacks solely at safe mutator/GC poll points.
4. `Marshal` implements OCaml's standard `intext` prefix and opcode wire format (`PREFIX_SMALL_BLOCK`, `PREFIX_SMALL_INT`, `PREFIX_SMALL_STRING`, `CODE_INT8/16/32/64`, `CODE_SHARED8/16/32`, `CODE_BLOCK32/64`, `CODE_STRING8/32`, `CODE_DOUBLE_*`, `CODE_CUSTOM_LEN`/`CODE_CUSTOM_FIXED`, `CODE_CODEPOINTER`/`CODE_INFIXPOINTER`) with pre-flight bounds validation (`OSEC-2026-23`) and serializes closures (`Marshal.Closures`) via `(16-byte code-table MD5/SHA prefix, deterministic function-table index)` pairs invariant under PIE ASLR across process restarts.
