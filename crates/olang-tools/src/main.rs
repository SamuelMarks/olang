// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-tools` (`lex`, `yacc`, `dep`, `objinfo`, `fmt`, `doc`, and `lsp`).

use std::process::ExitCode;

use olang_ports::fs::StdFs;
use olang_tools::execute_tools_from_env_args_with_stdio;

/// Parses process arguments and dispatches `olang-tools` subcommands or `argv[0]` tool aliases.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on completion, or [`ExitCode::FAILURE`] on CLI, generation, or protocol errors.
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    match execute_tools_from_env_args_with_stdio(&raw_args, &mut reader, &mut writer, &StdFs) {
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
