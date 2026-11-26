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
