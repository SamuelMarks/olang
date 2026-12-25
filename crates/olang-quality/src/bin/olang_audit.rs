// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Lightweight zero-LLVM binary entrypoint for `olang-audit` static and coverage verification.

use std::path::Path;
use std::process::ExitCode;

use olang_ports::fs::StdFs;
use olang_quality::audit_cli::{OlangAuditCommand, execute_olang_audit};

/// Parses process CLI arguments and executes `olang-audit`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on clean audit completion, [`ExitCode::FAILURE`] on any [`olang_error::OlangError`].
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let default_root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let outcome = OlangAuditCommand::parse(&raw_args, default_root)
        .and_then(|cmd| execute_olang_audit(&cmd, &StdFs));

    match outcome {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("olang-audit error: {err}");
            ExitCode::FAILURE
        }
    }
}
