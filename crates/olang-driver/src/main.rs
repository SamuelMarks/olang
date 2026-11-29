// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for the top-level `olang` native OCaml 5.5.2 compiler driver.

use std::process::ExitCode;

use olang_driver::{OlangDriverCommand, execute_driver, format_driver_error};
use olang_ports::fs::StdFs;

/// Parses process arguments and executes the `olang` compiler driver.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on `-version` or completed compilation/linking, [`ExitCode::FAILURE`] otherwise.
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    match OlangDriverCommand::parse(&raw_args).and_then(|cmd| execute_driver(&cmd, &StdFs)) {
        Ok(exec) => {
            eprint!("{}", exec.stderr);
            print!("{}", exec.stdout);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", format_driver_error(&err));
            ExitCode::FAILURE
        }
    }
}
