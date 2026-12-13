// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-bc` (`olangc`, `olangrun`, `olang-repl`, and `olang-debug`).

use std::process::ExitCode;

use olang_bc::execute_bc_from_env_args;
use olang_ports::fs::StdFs;

/// Parses process arguments and dispatches `olangc`, `olangrun`, `olang-repl`, or `olang-debug`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on completion, or [`ExitCode::FAILURE`] on CLI, compile, or VM errors.
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    match execute_bc_from_env_args(&raw_args, "", &StdFs) {
        Ok(exec) => {
            eprint!("{}", exec.stderr);
            print!("{}", exec.stdout);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
