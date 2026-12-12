// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-check` (host & WASI Preview 1 OCaml 5.5.2 frontend checker).

use std::process::ExitCode;

use olang_frontend_wasm::cli::run_olang_check_process_env;

/// Runs `olang-check` using the active process environment and standard streams.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on clean completion, [`ExitCode::FAILURE`] on compiler or CLI errors.
fn main() -> ExitCode {
    run_olang_check_process_env()
}
