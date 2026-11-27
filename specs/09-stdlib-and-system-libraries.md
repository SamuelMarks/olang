<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 09 — Standard Library & Companion System Libraries (OCaml 5.5.2)

## Core Primitives and Two-Way String Algorithms

1. `Stdlib` exports core scalar operators, predefined exceptions, mutable references, buffered I/O channels (`In_channel`, `Out_channel`), and scalar/sequence modules (`Unit`, `Bool`, `Char`, `Uchar`, `Int`, `Int32`, `Int64`, `Nativeint`, `Float`, `Bytes`, `String`, `List`, `Array`, `Seq`, `Option`, `Result`, `Either`, `Fun`).
2. `String` provides linear-time `O(n + m)` constant-space substring search (`find_first`, `find_last`, `find_all`), replacement (`replace_first`, `replace_last`, `replace_all`), and splitting (`split_first`, `split_last`, `split_all`, `cut_affix`, `drop_prefix`, `drop_suffix`) based on the Crochemore-Perrin two-way string-matching factorization (OCaml 5.5+).

## OCaml 5.3 and 5.4 Container Additions

1. `Dynarray` provides dynamically resized contiguous mutable arrays backed by an unallocated empty sentinel until first insertion, supporting amortized `O(1)` `add_last` and `pop_last` (OCaml 5.3+).
2. `Iarray` provides covariant immutable arrays interoperable with type-directed `[| ... |]` syntax; `Pair` provides two-element tuple combinators; `Pqueue` provides functorial minimum and maximum binary heap priority queues; and `Repr` exposes explicit physical and structural comparison operations (OCaml 5.4+).

## Formatting Channels and System Interfaces

1. `CamlinternalFormatBasics` and `CamlinternalFormat` type-check format strings as GADT witnesses (`format6`) shared across `Printf`, `Format`, and `Scanf`.
2. `Effect`, `Domain`, `Atomic` (including `Atomic.Loc`), `Mutex`, `Condition`, `Semaphore`, `Lazy`, `Weak`, `Ephemeron`, `Gc`, `Bigarray`, `Unix`, `Str`, and `Runtime_events` expose the runtime concurrency, memory-management, and OS interfaces to OCaml programs.

## OCaml 5.5.2 Security Hardening Invariants

1. `Str.string_partial_match` MUST validate match-state bounds on partial suffix transitions (`OSEC-2026-21`).
2. `Unix.map_file` MUST check multi-dimensional element-count and byte-size multiplications for integer overflow before invoking OS memory mapping (`OSEC-2026-22`).
3. `Filename.quote_command` MUST escape embedded quotes, trailing backslashes, and metacharacters safely under both POSIX shells and Windows `CreateProcess` command-line parsing rules (`OSEC-2026-24`).
