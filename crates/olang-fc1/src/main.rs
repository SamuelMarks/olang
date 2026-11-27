// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-fc1` (frontend phase driver).

use std::process::ExitCode;

use olang_fc1::{Fc1Command, execute_fc1_full, format_fc1_error};
use olang_ports::fs::StdFs;

/// Parses process arguments and runs `olang-fc1`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on `--version` or completed phases, [`ExitCode::FAILURE`] otherwise.
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    match Fc1Command::parse(&raw_args).and_then(|cmd| execute_fc1_full(&cmd, &StdFs)) {
        Ok(exec) => {
            eprint!("{}", exec.stderr);
            print!("{}", exec.stdout);
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", format_fc1_error(&err));
            ExitCode::FAILURE
        }
    }
}
