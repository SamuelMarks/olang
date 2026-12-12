// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary entrypoint for `olang-test` (unified LIT, oracle, corpus, fuzzer, audit, and matrix CLI).

use std::path::Path;
use std::process::ExitCode;

use olang_ports::{fs::StdFs, http::CurlProcessFetcher, process::OSProcessRunner};
use olang_test::{
    ToolDiscoveryEnv, append_wasmtime_search_dirs, build_discovery_search_dirs,
    cli::OlangTestCommand, execute_olang_test,
};
use olang_types::{modes::TimeoutMillis, paths::SandboxDirPath};

/// Builds the default [`ToolDiscoveryEnv`] from process environment variables and standard tool prefixes.
///
/// # Returns
/// Configured [`ToolDiscoveryEnv`].
fn build_default_discovery_env() -> ToolDiscoveryEnv {
    let current_exe = std::env::current_exe().unwrap_or_default();
    let scratch_root = SandboxDirPath::from_temp_dir();
    let path_var = std::env::var_os("PATH");
    let system_root = std::env::var_os("SystemRoot");
    let wasmtime_home = std::env::var_os("WASMTIME_HOME");
    let home_dir = std::env::var_os("HOME");
    let user_profile = std::env::var_os("USERPROFILE");
    let mut search_dirs = build_discovery_search_dirs(path_var.as_deref(), system_root.as_deref());
    append_wasmtime_search_dirs(
        &mut search_dirs,
        wasmtime_home.as_deref(),
        home_dir.as_deref(),
        user_profile.as_deref(),
    );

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
    let curl_bin = env.resolve_binary_or_fallback("curl", &StdFs);
    let http = CurlProcessFetcher::new(&OSProcessRunner, curl_bin, TimeoutMillis::THIRTY_SECONDS);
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
