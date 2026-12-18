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

## Windows Win32 System and Channel Semantics

1. When executing on native Windows (`*-windows-msvc`), `Sys.os_type` evaluates to `"Win32"`, `Sys.win32` evaluates to `true`, and `Sys.unix` and `Sys.cygwin` evaluate to `false`.
2. Shell-backed process helpers in `Unix` (`system`, `open_process_in`, `open_process_out`, `open_process`) invoke `cmd.exe /c` when `Sys.win32` is `true` and `/bin/sh -c` on POSIX hosts.
3. Buffered runtime channels (`In_channel`, `Out_channel`, `open_in_gen`, `open_out_gen`, `set_binary_mode_in`, `set_binary_mode_out`) honor `Open_text` CRLF (`\r\n` <-> `\n`) translation versus `Open_binary` verbatim byte streaming on Windows hosts.

## WebAssembly WASI and Freestanding System Semantics

1. On all WebAssembly targets (`wasm32-*` and `wasm64-*`), `Sys.word_size` evaluates to `64`, `Sys.int_size` evaluates to `63`, `Nativeint.size` evaluates to `64`, and `Sys.big_endian` evaluates to `false`.
2. On WASI targets (`wasm32-wasip1`, `wasm32-wasip1-threads`, `wasm32-wasip2`), `Sys.os_type` evaluates to `"Unix"` (`Sys.unix = true`), `Filename.dir_sep` is `"/"`, channels stream binary LF bytes without CRLF translation, and `Filename.get_temp_dir_name ()` falls back cleanly to `"."` when `"/tmp"` is not preopened in the capability sandbox.
3. On freestanding WebAssembly (`wasm32-unknown-unknown` and `wasm64-unknown-unknown`), standard output/error channel flushes, monotonic/wall-clock queries (`Sys.time`, `Unix.gettimeofday`), and PRNG seeding (`Random.self_init`) route through clean `"olang_host"` host imports without invoking unsupported OS traps.

## Sealed Abstract Handles GADT Bigarray Format6 and Domain-Multiplexed Systhreads

1. Every standard-library and system-library resource handle (`in_channel`, `out_channel`, `Mutex.t`, `Domain.DLS.key`, `Unix.file_descr`, `Obj.t`, `Buffer.t`, `Dynarray.t`, `Queue.t`, `Stack.t`, `Hashtbl.t`, `Map.S.t`, `Pqueue.*.t`, `Random.State.t`, `Weak.t`, `Ephemeron.*.t`, `Printexc.backtrace_slot`, `Runtime_events.*`, and `Scanf.Scanning.in_channel`) is sealed as an abstract type in its public `.mli` interface so safe OCaml code cannot forge raw descriptors or pointers, and `Stdlib` exports all 68 canonical `Stdlib.<Module>` module aliases with dependency-free `-no-alias-deps` resolution plus pervasive `format6`, `format4`, `format`, `format_of_string`, `string_of_format`, and `( ^^ )`.
2. `Bigarray` seals all 14 element-witness types, layout witnesses, and `Genarray`/`Array0`..`Array3` handles while exposing `('a, 'b) Bigarray.kind` and `'a Bigarray.layout` as true GADTs whose pattern matching refines scalar and layout type equations, and `Unix.map_file` tracks mapped-file ownership so `Bigarray` finalization unmaps regions cleanly via `munmap` / `UnmapViewOfFile`.
3. `CamlinternalFormatBasics` defines the true mutually recursive `fmt`, `fmtty_rel`, and `format6` GADTs evaluated without runtime `Obj.magic` format-string re-parsing; `Printf.printf` and `Printf.eprintf` share `Stdlib.stdout` and `Stdlib.stderr` directly; `Printf.Args` and `Format.Args` support OCaml 5.5 heterogeneous argument lists (`lprintf`, `lasprintf`, etc.); and `Scanf` supports `%r` custom readers, `%n`/`%l`/`%N`/`%L` counters, and `%(...%)` meta-formats.
4. `Thread` (`systhreads`) multiplexes OS threads created via `Thread.create` onto the calling domain's runtime lock, minor nursery, and `Domain.DLS` state (with lock-handoff `Thread.yield` and blocking `Thread.wait_signal`), `Unix` provides complete POSIX (`termios`, passwd/group DB, `itimer`/`alarm`, network DB, typed `getsockopt_*`/`setsockopt_*`, `sigwait`) and Win32 (`CreateProcessW`, pipes, files, Winsock2) coverage, and `Dynlink` validates `@__olang_plugin_descriptor` interface-assumption SHA-256 digests and unit-allowlist policies prior to executing plugin initializers.
