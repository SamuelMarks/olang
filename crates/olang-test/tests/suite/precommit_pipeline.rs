// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% branch tests for `pre-commit-lint`, `pre-commit-coverage`, `pre-commit-test-shield`,
//! and unified `pre-commit-all` across concurrent Cargo, `olang-quality`, Python, and Shell legs.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use olang_error::OlangResult;
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::StubArchiveFetcher,
    process::{CommandOutput, CommandSpec, ProcessPort, RecordedProcessRunner},
};
use olang_test::{
    ToolDiscoveryEnv, cli::OlangTestCommand, execute_olang_test, resolve_coverage_target_dir,
    resolve_precommit_work_target_dir,
};
use olang_types::{modes::ProcessExitCode, paths::SandboxDirPath};

use crate::common::{args, clone_val, from_bool_check as check, push_ok};

/// [`ProcessPort`] wrapper writing a synthetic `100.00%` `llvm-cov-summary.json` when `llvm-cov` runs.
#[derive(Debug)]
struct MockLlvmCovWriterRunner<'a> {
    /// Underlying recorded subprocess queue.
    inner: RecordedProcessRunner,
    /// Target virtual filesystem receiving `summary_path`.
    vfs: &'a InMemoryFs,
    /// Virtual `llvm-cov-summary.json` path populated on `llvm-cov` execution.
    summary_path: &'a Path,
}

impl ProcessPort for MockLlvmCovWriterRunner<'_> {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        let out = self.inner.run_command(spec)?;
        if out.exit_code.is_success()
            && spec
                .args
                .iter()
                .any(|arg| arg.to_str() == Some("--output-path"))
        {
            self.vfs.write_bytes(
                self.summary_path,
                br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
            )?;
        }
        Ok(out)
    }
}

/// Thread-safe binary-keyed [`ProcessPort`] double for concurrent `std::thread::scope` pre-commit legs.
#[derive(Debug)]
struct ConcurrentToolRunner<'a> {
    /// Virtual filesystem populated when `coverage json` or `llvm-cov` runs.
    vfs: &'a InMemoryFs,
    /// Optional binary+arg token `(bin_substr, arg_substr)` forced to exit with code `1`.
    fail_on: Option<(&'a str, &'a str)>,
    /// Whether `coverage json` should write a valid `100%` `python-cov.json`.
    write_valid_py_cov: bool,
    /// Target directory where `python-cov.json` and `llvm-cov-summary.json` reside.
    cov_target: &'a Path,
}

impl ProcessPort for ConcurrentToolRunner<'_> {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        let bin_str = spec.binary.to_string_lossy();
        let joined_args: Vec<String> = spec
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        if let Some((fail_bin, fail_arg)) = self.fail_on
            && bin_str.contains(fail_bin)
            && (fail_arg.is_empty() || joined_args.iter().any(|a| a.contains(fail_arg)))
        {
            return Ok(CommandOutput {
                exit_code: ProcessExitCode::new(1),
                raw_stdout: Vec::new(),
                raw_stderr: b"simulated tool failure".to_vec(),
                duration_ms: 1,
            });
        }

        if self.write_valid_py_cov
            && bin_str.contains("coverage")
            && joined_args.first().map(String::as_str) == Some("json")
        {
            self.vfs.write_bytes(
                &self.cov_target.join("python-cov.json"),
                br#"{"files":{},"totals":{"covered_lines":1,"num_statements":1,"num_branches":1,"covered_branches":1}}"#,
            )?;
        }
        if joined_args.iter().any(|a| a == "--output-path") {
            self.vfs.write_bytes(
                &self.cov_target.join("llvm-cov-summary.json"),
                br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
            )?;
        }
        Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: Vec::new(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        })
    }
}

/// Exercises `pre-commit-lint` across all subprocess and in-process auditor branches.
///
/// # Errors
/// Returns an [`OlangError`](olang_error::OlangError) on unexpected test results.
#[test]
fn pre_commit_lint_subcommand_covers_all_branches() -> OlangResult<()> {
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let http = StubArchiveFetcher::new();
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();

    check(
        execute_olang_test(
            &OlangTestCommand::PreCommitLint {
                repo_root: PathBuf::new(),
            },
            &env,
            &vfs,
            &runner,
            &http,
        )
        .is_err(),
        "empty repo_root rejected",
    )?;

    let cmd = OlangTestCommand::PreCommitLint {
        repo_root: PathBuf::from("/repo"),
    };
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "clippy spawn err",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: vec![0xFF_u8],
        duration_ms: 1,
    }));
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "clippy invalid utf8 stderr",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(101),
        raw_stdout: Vec::new(),
        raw_stderr: b"clippy warning".to_vec(),
        duration_ms: 1,
    }));
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "clippy non-zero exit",
    )?;
    push_ok(&runner, b"");
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: b"rustdoc broken link".to_vec(),
        duration_ms: 1,
    }));
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "cargo doc non-zero exit",
    )?;
    exercise_pre_commit_lint_auditors(&cmd, &env, &vfs, &runner, &http)
}

/// Exercises `pre-commit-lint` in-process SPDX, doc, and hygiene audit stages through full completion.
///
/// # Arguments
/// * `cmd` - `PreCommitLint` command targeting `/repo`.
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`](olang_error::OlangError) on unexpected test results.
fn exercise_pre_commit_lint_auditors(
    cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/repo/src/lib.rs"), b"pub fn f() {}\n")?;
    push_ok(runner, b"");
    push_ok(runner, b"");
    check(
        execute_olang_test(cmd, env, vfs, runner, http).is_err(),
        "spdx-audit failure in pre-commit-lint",
    )?;

    vfs.write_bytes(
        Path::new("/repo/src/lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\npub fn f() {}\n",
    )?;
    push_ok(runner, b"");
    push_ok(runner, b"");
    check(
        execute_olang_test(cmd, env, vfs, runner, http).is_err(),
        "doc-audit failure in pre-commit-lint",
    )?;

    vfs.write_bytes(
        Path::new("/repo/src/lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! Crate docs.\n\n/// Summary.\npub fn f() {}\n",
    )?;
    push_ok(runner, b"");
    push_ok(runner, b"");
    check(
        execute_olang_test(cmd, env, vfs, runner, http).is_err(),
        "hygiene-audit failure (missing Cargo.lock) in pre-commit-lint",
    )?;

    vfs.write_bytes(Path::new("/repo/Cargo.lock"), b"version = 4\n")?;
    push_ok(runner, b"");
    push_ok(runner, b"");
    let ok_msg = execute_olang_test(cmd, env, vfs, runner, http)?;
    let last_calls = runner.calls();
    check(
        ok_msg.contains("pre-commit-lint:")
            && last_calls.last().is_some_and(|spec| {
                spec.env.get("RUSTDOCFLAGS").map(String::as_str) == Some("-D warnings")
            }),
        "pre-commit-lint succeeds and sets RUSTDOCFLAGS=-D warnings",
    )
}

/// Exercises `resolve_coverage_target_dir` and `resolve_precommit_work_target_dir` across all precedence branches.
///
/// # Errors
/// Returns an [`OlangError`](olang_error::OlangError) on unexpected test results.
#[test]
fn pre_commit_target_dir_resolution_covers_all_branches() -> OlangResult<()> {
    check(
        resolve_coverage_target_dir(
            Path::new("/r"),
            Some(Path::new("/explicit")),
            Some(OsStr::new("/env")),
        ) == Path::new("/explicit")
            && resolve_coverage_target_dir(Path::new("/r"), None, Some(OsStr::new("/env")))
                == Path::new("/env")
            && resolve_coverage_target_dir(Path::new("/r"), None, Some(OsStr::new("")))
                == Path::new("/r/target")
            && resolve_coverage_target_dir(Path::new("/r"), None, None) == Path::new("/r/target"),
        "resolve_coverage_target_dir precedence",
    )?;
    check(
        resolve_precommit_work_target_dir(
            Path::new("/r"),
            Some(Path::new("/explicit")),
            Some(OsStr::new("/env")),
            Some(Path::new("/Volumes/Ext/olang")),
            Path::new("/tmp"),
        ) == Path::new("/explicit")
            && resolve_precommit_work_target_dir(
                Path::new("/r"),
                None,
                Some(OsStr::new("/env")),
                Some(Path::new("/Volumes/Ext/olang")),
                Path::new("/tmp"),
            ) == Path::new("/env")
            && resolve_precommit_work_target_dir(
                Path::new("/r"),
                None,
                Some(OsStr::new("")),
                Some(Path::new("/Volumes/Ext/olang")),
                Path::new("/tmp"),
            ) == Path::new("/tmp/olang-precommit-target")
            && resolve_precommit_work_target_dir(
                Path::new("/r"),
                None,
                None,
                Some(Path::new("/fast/local/olang")),
                Path::new("/tmp"),
            ) == Path::new("/r/target")
            && resolve_precommit_work_target_dir(
                Path::new("/r"),
                None,
                None,
                None,
                Path::new("/tmp"),
            ) == Path::new("/r/target"),
        "resolve_precommit_work_target_dir precedence and /Volumes symlink redirection",
    )
}

/// Exercises `pre-commit-coverage` and `pre-commit-test-shield` across all cold, warm-sentinel, and fault branches.
///
/// # Errors
/// Returns an [`OlangError`](olang_error::OlangError) on unexpected test results.
#[test]
fn pre_commit_coverage_and_test_shield_cover_all_branches() -> OlangResult<()> {
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let http = StubArchiveFetcher::new();
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let cov_cmd = OlangTestCommand::PreCommitCoverage {
        repo_root: PathBuf::from("/repo"),
        target_dir: Some(PathBuf::from("/cov")),
    };

    let mkdir_fail_fs = InMemoryFs::new();
    mkdir_fail_fs.inject_io_failure("/cov");
    check(
        execute_olang_test(&cov_cmd, &env, &mkdir_fail_fs, &runner, &http).is_err(),
        "cov_target mkdir fault",
    )?;
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err(),
        "olang-rt build err when neither .a nor .lib exists",
    )?;
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err(),
        "llvm-cov clean err after olang-rt build",
    )?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err(),
        "llvm-cov --no-clean err after clean",
    )?;

    vfs.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    vfs.write_bytes(Path::new("/cov/llvm-cov-target/old.profraw"), b"P1")?;
    vfs.write_bytes(Path::new("/cov/llvm-cov-target/old.profdata"), b"P2")?;
    vfs.write_bytes(Path::new("/cov/llvm-cov-target/keep.rlib"), b"RLIB")?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err()
            && !vfs.exists(Path::new("/cov/llvm-cov-target/old.profraw"))
            && !vfs.exists(Path::new("/cov/llvm-cov-target/old.profdata"))
            && vfs.exists(Path::new("/cov/llvm-cov-target/keep.rlib")),
        "warm sentinel rotates profraw/profdata and skips llvm-cov clean before missing summary.json err",
    )?;
    exercise_llvm_cov_sentinel_and_prof_rotation_faults(&cov_cmd, &env, &runner, &http)?;

    let msvc_fs = InMemoryFs::new();
    msvc_fs.write_bytes(Path::new("/cov/debug/olang_rt.lib"), b"LIB")?;
    msvc_fs.write_bytes(
        Path::new("/cov/llvm-cov-summary.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &msvc_fs, &runner, &http).is_err(),
        "missing README.md in pre-commit-coverage",
    )?;

    let full_fs = InMemoryFs::new();
    full_fs.write_bytes(
        Path::new("/repo/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n\n# olang\n",
    )?;
    let cov_writer = MockLlvmCovWriterRunner {
        inner: RecordedProcessRunner::new(),
        vfs: &full_fs,
        summary_path: Path::new("/cov/llvm-cov-summary.json"),
    };
    for _ in 0..3 {
        push_ok(&cov_writer.inner, b"");
    }
    let cov_ok = execute_olang_test(&cov_cmd, &env, &full_fs, &cov_writer, &http)?;
    check(
        cov_ok.contains("pre-commit-coverage: 100.00% verified"),
        "pre-commit-coverage full green",
    )?;

    exercise_pre_commit_test_shield_branches(&env, &full_fs, &http)
}

/// Exercises I/O fault-injection branches on `.olang-cov-consolidated-v1` sentinel creation and warm profraw rotation.
///
/// # Arguments
/// * `cov_cmd` - `PreCommitCoverage` command targeting `/cov`.
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) if any injected fault is not propagated.
fn exercise_llvm_cov_sentinel_and_prof_rotation_faults(
    cov_cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let sub_mkdir_fail = InMemoryFs::new();
    sub_mkdir_fail.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    sub_mkdir_fail.inject_io_failure("/cov/llvm-cov-target");
    push_ok(runner, b"");
    push_ok(runner, b"");
    check(
        execute_olang_test(cov_cmd, env, &sub_mkdir_fail, runner, http).is_err(),
        "llvm-cov-target mkdir fault after clean",
    )?;

    let sent_write_fail = InMemoryFs::new();
    sent_write_fail.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    sent_write_fail.inject_io_failure("/cov/llvm-cov-target/.olang-cov-consolidated-v1");
    push_ok(runner, b"");
    push_ok(runner, b"");
    check(
        execute_olang_test(cov_cmd, env, &sent_write_fail, runner, http).is_err(),
        "sentinel write fault after clean",
    )?;

    let list_fail = InMemoryFs::new();
    list_fail.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    list_fail.write_bytes(
        Path::new("/cov/llvm-cov-target/.olang-cov-consolidated-v1"),
        b"v1\n",
    )?;
    list_fail.inject_io_failure("/cov/llvm-cov-target");
    push_ok(runner, b"");
    check(
        execute_olang_test(cov_cmd, env, &list_fail, runner, http).is_err(),
        "warm profraw list_files_recursive fault",
    )?;

    let rm_fail = InMemoryFs::new();
    rm_fail.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    rm_fail.write_bytes(
        Path::new("/cov/llvm-cov-target/.olang-cov-consolidated-v1"),
        b"v1\n",
    )?;
    rm_fail.write_bytes(Path::new("/cov/llvm-cov-target/stuck.profraw"), b"P")?;
    rm_fail.inject_io_failure("/cov/llvm-cov-target/stuck.profraw");
    push_ok(runner, b"");
    check(
        execute_olang_test(cov_cmd, env, &rm_fail, runner, http).is_err(),
        "warm profraw remove_file fault",
    )
}

/// Exercises `PreCommitTestShield` fast-path (existing summary) and slow-path (missing summary generation).
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `existing_fs` - [`InMemoryFs`] already containing `/cov/llvm-cov-summary.json` and `/repo/README.md`.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`](olang_error::OlangError) on unexpected test results.
fn exercise_pre_commit_test_shield_branches(
    env: &ToolDiscoveryEnv,
    existing_fs: &InMemoryFs,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let shield_cmd = OlangTestCommand::PreCommitTestShield {
        repo_root: PathBuf::from("/repo"),
        target_dir: Some(PathBuf::from("/cov")),
    };
    let empty_runner = RecordedProcessRunner::new();
    let fast_ok = execute_olang_test(&shield_cmd, env, existing_fs, &empty_runner, http)?;
    check(
        fast_ok.contains("test-shield:") && empty_runner.calls().is_empty(),
        "pre-commit-test-shield fast-path skips llvm-cov when summary exists",
    )?;

    let cold_fs = InMemoryFs::new();
    cold_fs.write_bytes(
        Path::new("/repo/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n\n# olang\n",
    )?;
    cold_fs.write_bytes(Path::new("/cov/debug/olang_rt.lib"), b"LIB")?;
    check(
        execute_olang_test(&shield_cmd, env, &cold_fs, &empty_runner, http).is_err(),
        "pre-commit-test-shield slow-path propagates llvm-cov failure",
    )?;

    let writer_runner = MockLlvmCovWriterRunner {
        inner: RecordedProcessRunner::new(),
        vfs: &cold_fs,
        summary_path: Path::new("/cov/llvm-cov-summary.json"),
    };
    push_ok(&writer_runner.inner, b"");
    push_ok(&writer_runner.inner, b"");
    push_ok(&writer_runner.inner, b"");
    let slow_ok = execute_olang_test(&shield_cmd, env, &cold_fs, &writer_runner, http)?;
    check(
        slow_ok.contains("test-shield:") && writer_runner.inner.calls().len() == 3,
        "pre-commit-test-shield slow-path generates summary and updates README.md",
    )
}

/// Seeds a minimal valid multi-language (`/repo/pyproject.toml`, `/repo/benchmarks/run_benchmarks.sh`,
/// `/repo/README.md`, `/repo/Cargo.lock`, `/repo/src/lib.rs`) virtual workspace for `PreCommitAll`.
///
/// # Arguments
/// * `vfs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) if virtual writes fail.
fn seed_multilang_precommit_repo(vfs: &InMemoryFs) -> OlangResult<()> {
    vfs.write_bytes(Path::new("/repo/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(
        Path::new("/repo/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n\n# olang\n",
    )?;
    vfs.write_bytes(
        Path::new("/repo/src/lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! Lib.\n",
    )?;
    vfs.write_bytes(
        Path::new("/repo/pyproject.toml"),
        b"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n[tool.mypy]\nstrict = true\n",
    )?;
    vfs.write_bytes(
        Path::new("/repo/benchmarks/run_benchmarks.sh"),
        b"#!/bin/sh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# @file a.sh\n# @module m\n# @description d\nset -eu\n",
    )?;
    vfs.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    Ok(())
}

/// Exercises `pre-commit-all` CLI parsing and concurrent Python (`mypy`, `ruff`, `coverage`) +
/// Shell (`shellcheck`, `shfmt`, `/bin/sh` coverage) gates across all missing-tool, failing-tool,
/// and 100.00% green branches.
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) on unexpected outcomes.
#[test]
fn pre_commit_all_and_multilang_gates_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let p1 = OlangTestCommand::parse(&args(&["pre-commit-all"]), root)?;
    let p2 = OlangTestCommand::parse(
        &args(&[
            "pre-commit-all",
            "--repo-root",
            "/repo",
            "--target-dir",
            "/cov",
        ]),
        root,
    )?;
    check(
        p1 == clone_val(&p1)
            && p1 != p2
            && !format!("{p2:?}").is_empty()
            && OlangTestCommand::parse(&args(&["pre-commit-all", "--bad"]), root).is_err(),
        "pre-commit-all CLI parser and traits",
    )?;

    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/tools/olang-test"),
        search_dirs: vec![PathBuf::from("/tools")],
    };
    let http = StubArchiveFetcher::new();
    let vfs = InMemoryFs::new();
    seed_multilang_precommit_repo(&vfs)?;

    // 1. `pyproject.toml` and `benchmarks/run_benchmarks.sh` exist, NO optional tools or `/bin/sh` installed:
    let ok_no_tools = execute_olang_test(
        &p2,
        &env,
        &vfs,
        &ConcurrentToolRunner {
            vfs: &vfs,
            fail_on: None,
            write_valid_py_cov: false,
            cov_target: Path::new("/cov"),
        },
        &http,
    )?;
    check(
        ok_no_tools.contains("pre-commit-all: static ok")
            && ok_no_tools.contains("pre-commit-coverage: 100.00% verified"),
        "pre-commit-all succeeds on unprovisioned CI runner without optional host linters",
    )?;

    // 2. Install `mypy`, `ruff`, `coverage`, `shellcheck`, `shfmt`, and `/bin/sh`:
    for tool in [
        "/tools/cargo",
        "/tools/mypy",
        "/tools/ruff",
        "/tools/coverage",
        "/tools/shellcheck",
        "/tools/shfmt",
        "/bin/sh",
    ] {
        vfs.write_bytes(Path::new(tool), b"BIN")?;
    }

    exercise_multilang_tool_failure_and_success_branches(&p2, &env, &vfs, &http)
}

/// Exercises every individual failure branch (`mypy`, `ruff`, `coverage run`, `coverage json`,
/// `audit_python_cov_json`, `shellcheck`, `shfmt`, `run_workspace_shell_coverage`, `llvm-cov`)
/// and the full green `pre-commit-all` run when all tools are installed.
///
/// # Arguments
/// * `cmd` - `PreCommitAll` command targeting `/repo` and `/cov`.
/// * `env` - [`ToolDiscoveryEnv`] pointing to `/tools`.
/// * `vfs` - Seeded [`InMemoryFs`] with all optional tool binaries.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) on unexpected test results.
fn exercise_multilang_tool_failure_and_success_branches(
    cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    for (fail_bin, fail_arg) in [
        ("mypy", ""),
        ("ruff", ""),
        ("coverage", "run"),
        ("coverage", "json"),
        ("shellcheck", ""),
        ("shfmt", ""),
        ("cargo", "llvm-cov"),
    ] {
        let failing_runner = ConcurrentToolRunner {
            vfs,
            fail_on: Some((fail_bin, fail_arg)),
            write_valid_py_cov: true,
            cov_target: Path::new("/cov"),
        };
        check(
            execute_olang_test(cmd, env, vfs, &failing_runner, http).is_err(),
            "individual optional tool or coverage failure propagated",
        )?;
    }

    // Missing `python-cov.json` after `coverage json` (`write_valid_py_cov: false`):
    let _ = vfs.remove_file(Path::new("/cov/python-cov.json"));
    let bad_py_cov_runner = ConcurrentToolRunner {
        vfs,
        fail_on: None,
        write_valid_py_cov: false,
        cov_target: Path::new("/cov"),
    };
    check(
        execute_olang_test(cmd, env, vfs, &bad_py_cov_runner, http).is_err(),
        "missing python-cov.json fails audit_python_cov_json",
    )?;

    // Uncovered shell function in `benchmarks/run_benchmarks.sh` fails `run_workspace_shell_coverage`:
    vfs.write_bytes(
        Path::new("/repo/benchmarks/run_benchmarks.sh"),
        b"#!/bin/sh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# @file a.sh\n# @module m\n# @description d\nset -eu\n# Summary.\n# @noargs\n# @return 0\nf() {\n    return 0\n}\n",
    )?;
    let green_runner = ConcurrentToolRunner {
        vfs,
        fail_on: None,
        write_valid_py_cov: true,
        cov_target: Path::new("/cov"),
    };
    check(
        execute_olang_test(cmd, env, vfs, &green_runner, http).is_err(),
        "uncovered shell function fails run_workspace_shell_coverage in pre-commit-all",
    )?;

    // Restore 100%-covered shell script, verify `<cov_target>/doc` cleanup + fault branch, and verify full green `pre-commit-all`!
    vfs.write_bytes(
        Path::new("/repo/benchmarks/run_benchmarks.sh"),
        b"#!/bin/sh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# @file a.sh\n# @module m\n# @description d\nset -eu\n",
    )?;
    let doc_fail_fs = InMemoryFs::new();
    seed_multilang_precommit_repo(&doc_fail_fs)?;
    doc_fail_fs.write_bytes(Path::new("/cov/doc/index.html"), b"<html/>")?;
    doc_fail_fs.inject_io_failure("/cov/doc");
    let doc_fail_runner = ConcurrentToolRunner {
        vfs: &doc_fail_fs,
        fail_on: None,
        write_valid_py_cov: true,
        cov_target: Path::new("/cov"),
    };
    check(
        execute_olang_test(cmd, env, &doc_fail_fs, &doc_fail_runner, http).is_err(),
        "remove_dir_all fault on <cov_target>/doc propagated",
    )?;

    vfs.write_bytes(Path::new("/cov/doc/index.html"), b"<html/>")?;
    let full_green = execute_olang_test(cmd, env, vfs, &green_runner, http)?;
    let readme = vfs.read_to_string(Path::new("/repo/README.md"))?;
    check(
        full_green.contains("pre-commit-all: static ok")
            && full_green.contains("doc_shield=100%")
            && full_green.contains("shield=100%")
            && !vfs.exists(Path::new("/cov/doc/index.html"))
            && readme.contains("doc_coverage")
            && readme.contains("test_coverage"),
        "full green pre-commit-all removes ephemeral doc/, updates both README shields, and runs all gates",
    )
}
