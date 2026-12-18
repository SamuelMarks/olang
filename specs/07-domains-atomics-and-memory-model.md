<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 07 — OCaml 5 Multicore Domains, Atomics & Memory Model

## Domains and Lifecycle

1. `Domain.spawn f` creates a parallel OS execution domain with its own minor heap arena and `Domain_state`, running `f ()` concurrently.
2. `Domain.join d` blocks the caller until domain `d` terminates, returning `d`'s result value or re-raising `d`'s uncaught exception.
3. Domain-local storage (`Domain.DLS.new_key ?split_from_parent init`) provides per-domain isolated state slots initialized lazily or transformed via `split_from_parent` when spawning child domains.

## Atomics and Memory Model

1. `'a Atomic.t` (`make`, `get`, `set`, `exchange`, `compare_and_set`, `fetch_and_add`) provides sequentially consistent synchronization operations across domains while maintaining generational GC write-barrier invariants.
2. Non-atomic mutable locations (`ref`, mutable record fields, arrays) obey OCaml 5's **local data-race-freedom (LDRF) bounding memory model**: programs without data races have sequential semantics, and even racy non-atomic reads/writes remain memory-safe (never forging pointers or tearing 64-bit OCaml values), while `Atomic.t` establishes happens-before edges for message passing.

## Synchronization and Stop-The-World GC

1. `Mutex`, `Condition`, `Semaphore.Counting`, and `Semaphore.Binary` provide blocking inter-domain synchronization releasing/reacquiring domain runtime locks cleanly around OS waits.
2. Function prologues and backward loop edges emit `young_limit` safepoint polls so all active domains reach stop-the-world minor/major GC barriers in bounded time without deadlocking.

## Atomic Record Fields

1. Mutable record fields annotated with `[@atomic]` (`type t = { mutable count : int [@atomic]; name : string }`) compile direct field projections and assignments into sequentially consistent atomic loads and release/seq-cst barriered stores without allocating a separate `Atomic.t` heap block (OCaml 5.4+).
2. Records containing one or more `[@atomic]` fields always use uniform word representation (`Structured` tag `0`) and are never unboxed as `Double_array_tag` flat float records.
3. The `[%atomic.loc r.field]` form produces an interior field location `'a Atomic.Loc.t` supporting `Atomic.Loc.get`, `set`, `exchange`, `compare_and_set`, and `fetch_and_add` directly on the interior record slot while preserving generational GC remembered-set invariants.

## WebAssembly Shared Linear Memory Domains and Atomics

1. On multithreaded WebAssembly (`wasm32-wasip1-threads` compiled with `+atomics`, `+bulk-memory`, and `+mutable-globals` over a bounded shared linear memory), `Domain.spawn` launches a parallel WebAssembly worker thread with an isolated per-domain `__tls_base` context, minor nursery arena, and `Domain_state`, coordinating blocking synchronization (`Mutex`, `Condition`, `Semaphore`) and stop-the-world GC handshakes via sequentially consistent 64-bit Wasm atomic RMW operations and `memory.atomic.wait32` / `memory.atomic.notify`.
2. On single-threaded WebAssembly profiles (`wasm32-wasip1`, `wasm32-wasip2`, `wasm32-unknown-unknown`, and `wasm64-unknown-unknown` without `+atomics`), `Domain.recommended_domain_count ()` evaluates to `1`, all `Atomic` and `[@atomic]` field operations preserve sequential program-order and generational write-barrier semantics on domain `0`, and `Domain.spawn` raises a catchable `Sys_error` rather than trapping the WebAssembly instance.

## Parallel STW Minor GC Concurrent SATB Major GC and Evacuating Compaction

1. Multi-domain mutating write barriers (`caml_modify`, `Atomic.set`, `Atomic.exchange`, `Atomic.compare_and_set`, `Array.set`, `Weak.set`, and `Ephemeron` mutations) record major-to-minor and atomic-to-minor slot addresses in preallocated flat per-domain `DomainRefTable` chunks in `O(1)` time without triggering immediate minor collections when multiple domains are active.
2. When any domain exhausts its `2 MiB` minor nursery, a coordinated parallel stop-the-world minor GC handshake pauses active mutators briefly while every domain promotes its own nursery and drains its own `DomainRefTable` into its per-domain `DomainMajorSlabCache` in parallel using atomic forwarding-header compare-and-swap on shared young objects, scanning `caml_register_generational_global_root` roots strictly when dirtied via `caml_modify_generational_global_root`.
3. Major garbage collection executes concurrently with mutators across per-domain work-stealing mark stacks (`DomainMarkStack`) and per-domain BiBOP sweep cursors (`DomainSweepCursor`), enforcing a live Yuasa snapshot-at-the-beginning (SATB) deletion barrier in `caml_modify` and compiler-inlined barriered stores (even when overwriting with an immediate value) plus black/gray promotion shading whenever `MajorGcPhase != Idle`, restricting brief STW handshakes strictly to root-snapshot initialization and final mark-termination / `O(E)` ephemeron fixpoint resolution.
4. `Gc.compact ()` performs true evacuating BiBOP slab compaction: sparse `32 KiB` slabs per size class evacuate live blocks into dense target slabs with forwarding headers, rewrite all domain stack, register, global, slab, and large-block pointers in a single linear pass, return emptied slabs to the OS, and update `compactions`, `heap_chunks`, `free_words`, `free_blocks`, `largest_free`, and `live_stacks_words` (`Gc.ramp_up`, `Gc.ramp_down`, and `Gc.Tweak` included).
5. `Runtime_events` backs per-domain telemetry rings with an OS shared-memory `mmap` file `<dir>/<pid>.events` supporting cross-process `olly`-compatible `create_cursor (Some (dir, pid))` polling and live minor/major/compaction/domain lifecycle counters.
