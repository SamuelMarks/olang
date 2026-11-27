// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-test` (unified LIT, oracle, corpus, fuzzer, audit, and matrix CLI).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use olang_ports::{fs::StdFs, http::CurlProcessFetcher, process::OSProcessRunner};
use olang_test::{ToolDiscoveryEnv, cli::OlangTestCommand, execute_olang_test};
use olang_types::{modes::TimeoutMillis, paths::SandboxDirPath};

/// Builds the default [`ToolDiscoveryEnv`] from process environment variables and standard Homebrew/PATH locations.
///
/// # Returns
/// Configured [`ToolDiscoveryEnv`].
fn build_default_discovery_env() -> ToolDiscoveryEnv {
    let current_exe = std::env::current_exe().unwrap_or_default();
    let scratch_root = SandboxDirPath::from_temp_dir();

    let mut search_dirs = vec![
        PathBuf::from("/opt/homebrew/opt/llvm@23/bin"),
        PathBuf::from("/opt/homebrew/opt/llvm/bin"),
        PathBuf::from("/opt/homebrew/bin"),
    ];
    if let Ok(path_var) = std::env::var("PATH") {
        search_dirs.extend(std::env::split_paths(&path_var));
    }

    ToolDiscoveryEnv {
        scratch_root,
        current_exe,
        search_dirs,
    }
}

/// Parses process arguments and dispatches `olang-test`.
///
/// # Returns
/// [`ExitCode::SUCCESS`] on clean execution, [`ExitCode::FAILURE`] on any [`olang_error::OlangError`].
fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let default_root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));

    let env = build_default_discovery_env();
    let http = CurlProcessFetcher::new(
        &OSProcessRunner,
        "/usr/bin/curl",
        TimeoutMillis::THIRTY_SECONDS,
    );
    let outcome = OlangTestCommand::parse(&raw_args, default_root)
        .and_then(|cmd| execute_olang_test(&cmd, &env, &StdFs, &OSProcessRunner, &http));

    match outcome {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("olang-test error: {err}");
            ExitCode::FAILURE
        }
    }
}
