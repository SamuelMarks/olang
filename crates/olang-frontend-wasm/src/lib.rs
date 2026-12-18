// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust OCaml 5.5.2 compiler frontend compiled to WebAssembly (`olang-frontend-wasm`).
//!
//! Combines `olang-syntax` and `olang-sema` with an embedded 80-unit OCaml 5.5.2 virtual
//! `stdlib/*.mli` library, a JSON + linear-memory `extern "C"` ABI for browsers and Node.js, and
//! the standalone WASI Preview 1 `olang-check` CLI driver—with zero LLVM/MLIR or C/C++ dependencies.

/// Standalone `olang-check` / `olang-check.wasm` WASI Preview 1 CLI argument parser and runner.
pub mod cli;
/// Embedded 80-unit OCaml 5.5.2 `stdlib/*.mli` interface bundle and lazy `.ocmi` virtual cache.
pub mod embedded_stdlib;
/// In-memory execution engine running all 9 pure-frontend phases and virtual multi-file workspaces.
pub mod engine;
/// Bounds-checked `extern "C"` linear-memory entrypoints (`olang_fe_alloc`, `olang_fe_run_json_ptr`, etc.).
pub mod ffi;
/// Strongly typed JSON request, response, diagnostic, and `.ocmi` artifact protocol types.
pub mod protocol;

pub use engine::{
    execute_frontend_json_bytes, execute_frontend_request, execute_frontend_request_with_fs,
};
pub use ffi::{
    FRONTEND_WASM_VERSION, MAX_FFI_ALLOC_BYTES, olang_fe_alloc, olang_fe_free,
    olang_fe_response_len, olang_fe_response_ptr, olang_fe_run_json_ptr, olang_fe_version_len,
    olang_fe_version_ptr,
};
pub use protocol::{
    CompiledCmiArtifact, FrontendWasmRequest, FrontendWasmResponse, StdlibMode, WasmCompletionItem,
    WasmDiagnostic, WasmDiagnosticSeverity, WasmFrontendPhase, WasmHoverInfo, WasmResponseStatus,
};
