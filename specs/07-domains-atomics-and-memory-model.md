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
