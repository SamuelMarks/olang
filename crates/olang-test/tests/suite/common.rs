// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Shared non-panicking assertions, process queue helpers, and baseline benchmark fixtures.

use std::path::PathBuf;

use olang_error::{OlangError, OlangResult};
use olang_ports::process::{CommandOutput, RecordedProcessRunner};
use olang_test::benchmark::{BenchmarkCliArgs, BenchmarkSuiteMode};
use olang_types::{modes::ProcessExitCode, paths::SandboxDirPath};

/// Non-panicking boolean assertion helper (named `from_bool_*` per strong-typing boundary convention).
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub fn from_bool_check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "test_cli_suite",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
#[must_use]
pub fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Converts string slices into `Vec<String>` CLI tokens.
///
/// # Arguments
/// * `items` - Borrowed token slices.
///
/// # Returns
/// Owned `Vec<String>`.
#[must_use]
pub fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// Enqueues a succeeding [`CommandOutput`] carrying `stdout` bytes onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `stdout` - Raw standard output bytes.
pub fn push_ok(runner: &RecordedProcessRunner, stdout: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: stdout.to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
}

/// Builds a baseline [`BenchmarkCliArgs`] targeting `/repo` and `/work` with optional filter `"01"`.
///
/// # Returns
/// Configured [`BenchmarkCliArgs`].
///
/// # Errors
/// Returns [`OlangError`] if `/work` validation fails.
pub fn sample_bench_args() -> OlangResult<BenchmarkCliArgs> {
    Ok(BenchmarkCliArgs {
        suite_dir: PathBuf::from("/repo/suite"),
        markdown_out: PathBuf::from("/repo/BENCHMARKS.md"),
        work_dir: SandboxDirPath::new("/work")?,
        warmup_runs: 1,
        measured_runs: 2,
        suite_filter: Some(String::from("01")),
        mode: BenchmarkSuiteMode::HostNative,
        olang_bin: None,
        ocamlopt_bin: None,
        hyperfine_bin: None,
        wasmtime_bin: None,
    })
}
