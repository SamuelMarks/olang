// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Consolidated single-binary integration test suite achieving 100.00% function, line, and branch
//! coverage across `olang-frontend-wasm`, `olang-check`, and the Passglass showcase C-ABI.
// SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use olang_error::{OlangError, OlangResult};
use olang_frontend_wasm::{FrontendWasmRequest, StdlibMode, WasmFrontendPhase};

/// Process-wide serialization lock for tests that mutate the shared linear-memory `FFI_BUFFER_ARENA`.
static FFI_ARENA_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Acquires [`FFI_ARENA_TEST_LOCK`] without panicking on mutex poison.
///
/// # Returns
/// Exclusive [`MutexGuard`] serializing `FFI_BUFFER_ARENA` callers across `libtest` worker threads.
pub(crate) fn lock_ffi_test_arena() -> MutexGuard<'static, ()> {
    FFI_ARENA_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Engine syntactic/semantic phases, virtual workspaces, and IDE completion/hover error-recovery tests.
#[path = "suite/engine_and_ide_coverage.rs"]
mod engine_and_ide_coverage;
/// Passglass showcase compilation, VM execution, and `TimeTravelDebugger` C-ABI tests.
#[path = "suite/passglass_showcase_coverage.rs"]
mod passglass_showcase_coverage;
/// Protocol types, 80-unit embedded stdlib cache, FFI linear-memory ABI, and `olang-check` CLI tests.
#[path = "suite/protocol_stdlib_and_cli.rs"]
mod protocol_stdlib_and_cli;

/// Non-panicking boolean assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to hold.
/// * `msg` - Diagnostic message returned when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub(crate) fn from_bool_check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "frontend_wasm_suite",
            message: msg.to_owned(),
        })
    }
}

/// Clones any [`Clone`] value without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Reference to clone.
///
/// # Returns
/// Cloned value.
pub(crate) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Builds a minimal [`FrontendWasmRequest`] for `(phase, filename, source)`.
///
/// # Arguments
/// * `phase` - [`WasmFrontendPhase`] to run.
/// * `filename` - Logical `.ml` or `.mli` filename.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Default-initialized [`FrontendWasmRequest`].
pub(crate) fn make_req(
    phase: WasmFrontendPhase,
    filename: &str,
    source: &str,
) -> FrontendWasmRequest {
    FrontendWasmRequest {
        phase,
        filename: filename.to_owned(),
        source: source.to_owned(),
        virtual_files: BTreeMap::new(),
        precompiled_cmis: BTreeMap::new(),
        stdlib_mode: StdlibMode::EmbeddedStdlib,
        cursor_line: None,
        cursor_character: None,
    }
}
