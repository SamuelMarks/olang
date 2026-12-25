// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Consolidated single-binary integration test suite achieving 100% branch coverage for `olang-types`.

/// Shared assertion, cloning, ordering/hashing, and attribute-enum helpers for `olang-types` tests.
#[path = "suite/common.rs"]
pub mod common;
/// Compiler pipeline modes, target triples, arena/bytecode/dynlib IDs, and domain enum coverage tests.
#[path = "suite/compiler_and_triples.rs"]
mod compiler_and_triples;
/// Paths, citations, spans, provenance digests, OCaml ABI words, and harness mode coverage tests.
#[path = "suite/paths_and_abi.rs"]
mod paths_and_abi;
/// WebAssembly memory/feature/ABI models, root bitmaps, UTF-16 spans, VM fuel, and typestate tests.
#[path = "suite/wasm_and_typestates.rs"]
mod wasm_and_typestates;
