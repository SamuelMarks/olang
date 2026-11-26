// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-opt` (MLIR roundtrip and diagnostic verifier).

use std::io::Read;
use std::process::ExitCode;

use olang_mlir::MeliorBackend;
use olang_opt::{OlangOptArgs, OptAction, OptInputSource, execute_olang_opt};
use olang_ports::fs::StdFs;

/// Runs `olang-opt` from process environment arguments and standard streams.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on clean execution, or [`ExitCode::FAILURE`] after printing [`olang_error::OlangError`].
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let outcome = OlangOptArgs::parse(&raw_args).and_then(|args| {
        let mut stdin_buf = String::new();
        if args.action != OptAction::DumpRegisteredDialects && args.input == OptInputSource::Stdin {
            std::io::stdin()
                .read_to_string(&mut stdin_buf)
                .map_err(|err| olang_error::OlangError::io("<stdin>", err))?;
        }
        let mut backend = MeliorBackend::new();
        execute_olang_opt(&args, &StdFs, &stdin_buf, &mut backend)
    });

    match outcome {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("olang-opt error: {err}");
            ExitCode::FAILURE
        }
    }
}
