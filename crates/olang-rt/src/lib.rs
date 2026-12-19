// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 multicore domains, generational/major GC, fibers, and `<caml/*.h>` C FFI runtime.
//!
//! Implements `olang`'s self-contained runtime library (`rlib` + `staticlib` `libolang_rt.a`),
//! built over hexagonal OS memory, synchronization, and fiber architecture ports.

/// 5-architecture (`aarch64`, `x86_64`, `riscv64`, `s390x`, `powerpc64le`) and WebAssembly machine-context, exception, and fiber trampolines.
pub mod arch;
/// Polymorphic structural comparison (`caml_compare`), IEEE equality (`caml_equal`), and `caml_hash`.
pub mod compare;
/// Strongly typed `OCAMLRUNPARAM` / `CAMLRUNPARAM` runtime sizing and GC pacing configuration.
pub mod config;
/// Multicore domains, `CamlDomainState`, `Domain.DLS`, synchronization primitives, and STW safepoints.
pub mod domain;
/// Clean-room DWARF `.eh_frame_hdr` and `.eh_frame` virtual stack unwinder for ELF targets.
pub mod eh_frame;
/// `<caml/*.h>` and `@olang_rt_*` C FFI ABI entrypoints, `Bigarray`, `Callback`, and exception traps.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod ffi;
/// Continuation fiber stacks, dynamic stack growth/shrinking, and `@olang_rt_*` effect switching.
pub mod fiber;
/// Clean-room LLVM 23 `StackMap` v3 parser and native relocating stack-frame walker.
pub mod frametable;
/// Non-moving size-segregated major GC, OCaml 5.5 pacing, `Lazy`, `Weak`, `Ephemeron`, and finalisers.
pub mod gc_major;
/// Per-domain minor bump arena, `caml_modify` barrier, frametable root walker, and minor GC promotion.
pub mod gc_minor;
/// Size-segregated `32 KiB` BiBOP major slabs, 2-bit mark bitmaps, and thread-local domain caches.
pub mod gc_slab;
/// Clean-room `Marshal` serializer and `OSEC-2026-23`-hardened deserializer.
pub mod marshal;
/// Hexagonal OS memory, synchronization, and fiber stack architecture ports + simulated adapters.
pub mod ports;
/// Clean-room `Runtime_events` ring buffer and `OSEC-2026-25` / `OSEC-2026-26` cursor reader.
pub mod runtime_events;
/// Uniform 64-bit `RuntimeValue` kernel and heap block tag/header accessors.
pub mod value;

/// Returns the canonical Cargo package identifier for [`olang_rt`](crate).
///
/// # Returns
/// Static `"olang-rt"` package identifier string.
#[must_use]
pub const fn crate_id() -> &'static str {
    "olang-rt"
}
