// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-test`.

use std::path::{Path, PathBuf};
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::{ArchiveUrl, StubArchiveFetcher},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_test::{
    ToolDiscoveryEnv,
    cli::{CorpusSubcommand, OlangTestCommand},
    execute_olang_test,
    matrix::{MatrixOutputFormat, ReadinessMatrixReport, SuiteReadinessRow, compute_readiness_matrix},
};
use olang_types::{
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, ErrorCheckDriverMode, OracleRunMode, ProcessExitCode},
    paths::{OcamlSourcePath, SandboxDirPath},
};
use sha2::{Digest, Sha256};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "test_cli_coverage",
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
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Converts string slices into `Vec<String>` CLI tokens.
///
/// # Arguments
/// * `items` - Borrowed token slices.
///
/// # Returns
/// Owned `Vec<String>`.
fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// Exercises CLI parsing for version, audits, `configure-lit`, and `matrix`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn cli_parser_audits_lit_and_matrix_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    check(OlangTestCommand::parse(&[], root).is_err(), "empty args")?;
    check(
        OlangTestCommand::parse(&args(&["nope"]), root).is_err(),
        "unknown subcommand",
    )?;

    let ver = OlangTestCommand::parse(&args(&["--version"]), root)?;
    let spdx = OlangTestCommand::parse(&args(&["spdx-audit", "--repo-root", "/r"]), root)?;
    let hyg1 = OlangTestCommand::parse(&args(&["hygiene-audit"]), root)?;
    let hyg2 = OlangTestCommand::parse(&args(&["code-hygiene-audit", "--repo-root", "/r"]), root)?;
    let doc = OlangTestCommand::parse(&args(&["doc-audit"]), root)?;
    check(
        ver == clone_val(&ver)
            && ver != spdx
            && hyg1 != hyg2
            && !format!("{ver:?}{spdx:?}{doc:?}").is_empty(),
        "command traits",
    )?;
    check(
        OlangTestCommand::parse(&args(&["spdx-audit", "--repo-root"]), root).is_err()
            && OlangTestCommand::parse(&args(&["spdx-audit", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["hygiene-audit", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["doc-audit", "--bad"]), root).is_err(),
        "repo-root parser errors",
    )?;

    check(
        OlangTestCommand::parse(&args(&["coverage-audit", "--summary-json", "/c.json"]), root)
            .is_ok()
            && OlangTestCommand::parse(&args(&["coverage-audit"]), root).is_err()
            && OlangTestCommand::parse(&args(&["coverage-audit", "--summary-json"]), root).is_err()
            && OlangTestCommand::parse(&args(&["coverage-audit", "--bad"]), root).is_err(),
        "coverage-audit parser",
    )?;

    check(
        OlangTestCommand::parse(
            &args(&["configure-lit", "--repo-root", "/r", "--filecheck-bin", "/fc"]),
            root,
        )
        .is_ok()
            && OlangTestCommand::parse(&args(&["configure-lit", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["configure-lit", "--repo-root"]), root).is_err()
            && OlangTestCommand::parse(&args(&["configure-lit", "--filecheck-bin"]), root).is_err(),
        "configure-lit parser",
    )?;

    let m_md = OlangTestCommand::parse(
        &args(&["matrix", "--repo-root", "/r", "--format", "markdown"]),
        root,
    )?;
    let m_js = OlangTestCommand::parse(&args(&["matrix", "--format", "json"]), root)?;
    check(
        m_md != m_js
            && OlangTestCommand::parse(&args(&["matrix", "--format", "xml"]), root).is_err()
            && OlangTestCommand::parse(&args(&["matrix", "--repo-root"]), root).is_err()
            && OlangTestCommand::parse(&args(&["matrix", "--format"]), root).is_err()
            && OlangTestCommand::parse(&args(&["matrix", "--bad"]), root).is_err(),
        "matrix parser",
    )
}

/// Exercises CLI parsing for `check-*`, `diff-oracle`, `corpus`, and `fuzz-gen`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn cli_parser_runners_corpus_and_fuzz_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    for bad in [
        &["check-errors"][..],
        &["check-errors", "--mode", "oracle"],
        &["check-errors", "a.ml"],
        &["check-errors", "--mode", "bad", "a.ml"],
        &["check-errors", "--mode"],
        &["check-errors", "--compiler-bin"],
        &["check-errors", "--bad"],
        &["check-errors", "--mode", "oracle", "a.ml", "b.ml"],
        &["check-symbols"],
        &["check-symbols", "--fc1-bin"],
        &["check-symbols", "--bad"],
        &["check-symbols", "a.ml", "b.ml"],
        &["check-cmi"],
        &["diff-oracle"],
        &["diff-oracle", "a.txt"],
        &["diff-oracle", "a.ml", "b.ml"],
        &["diff-oracle", "--mode", "bad", "a.ml"],
        &["diff-oracle", "--policy", "bad", "a.ml"],
        &["diff-oracle", "--mode"],
        &["diff-oracle", "--policy"],
        &["diff-oracle", "--olang-bin"],
        &["diff-oracle", "--bad", "a.ml"],
        &["corpus"],
        &["corpus", "unknown"],
        &["corpus", "fetch", "--manifest"],
        &["corpus", "fetch", "--corpus-root"],
        &["corpus", "fetch", "--suite"],
        &["corpus", "fetch", "--bad"],
        &["fuzz-gen"],
        &["fuzz-gen", "--seed", "x"],
        &["fuzz-gen", "--count", "x"],
        &["fuzz-gen", "--out-dir", ""],
        &["fuzz-gen", "--seed", "1"],
        &["fuzz-gen", "--seed", "1", "--count", "1"],
        &["fuzz-gen", "--seed"],
        &["fuzz-gen", "--count"],
        &["fuzz-gen", "--out-dir"],
        &["fuzz-gen", "--mode"],
        &["fuzz-gen", "--mode", "bad"],
        &["fuzz-gen", "--olang-bin"],
        &["fuzz-gen", "--bad"],
    ] {
        check(OlangTestCommand::parse(&args(bad), root).is_err(), "expected err")?;
    }

    for ok in [
        &["check-errors", "--mode", "oracle", "a.ml"][..],
        &["check-errors", "--mode", "fc1", "--compiler-bin", "/c", "a.ml"],
        &["check-errors", "--mode", "olang", "a.ml"],
        &["check-symbols", "--fc1-bin", "/f", "a.ml"],
        &["check-cmi", "a.mli"],
        &["diff-oracle", "--mode", "calibrate", "--policy", "exact", "a.ml"],
        &["diff-oracle", "--policy", "deterministic", "a.ml"],
        &["diff-oracle", "--mode", "compare", "--policy", "unordered-lines", "--olang-bin", "/o", "a.ml"],
        &["diff-oracle", "--policy", "exit-only", "a.ml"],
        &["corpus", "fetch", "--manifest", "/m", "--corpus-root", "/c", "--suite", "s"],
        &["corpus", "verify"],
        &["corpus", "clean"],
        &["fuzz-gen", "--seed", "1", "--count", "2", "--out-dir", "/o", "--mode", "compare", "--olang-bin", "/b"],
    ] {
        let parsed = OlangTestCommand::parse(&args(ok), root)?;
        if let OlangTestCommand::Corpus(sub) = &parsed {
            check(sub == &clone_val(sub) && !format!("{sub:?}").is_empty(), "CorpusSubcommand traits")?;
        }
    }
    Ok(())
}

/// Exercises `matrix.rs` across compliant, non-compliant, `XFAIL`, `Inputs`, Markdown, JSON, and I/O faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn matrix_scanner_and_renderer_cover_all_branches() -> OlangResult<()> {
    let fmt_md = MatrixOutputFormat::Markdown;
    let fmt_js = MatrixOutputFormat::Json;
    check(
        fmt_md == clone_val(&fmt_md) && fmt_md != fmt_js && !format!("{fmt_md:?}").is_empty(),
        "MatrixOutputFormat traits",
    )?;

    let vfs = InMemoryFs::new();
    vfs.create_dir_all(Path::new("/r/tests/lit"))?;
    vfs.write_bytes(
        Path::new("/r/specs/01.md"),
        b"SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Heading One
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/HLOML/ok.mlir"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/01.md#heading-one
// RUN: %olang_opt %s
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Semantics/neg.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: specs/01.md#heading-one *)
(* RUN: %olang_test check-errors --mode oracle %s *)
(* XFAIL: * *)
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Semantics/Inputs/helper.c"),
        b"// ignored input
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Semantics/readme.txt"),
        b"ignored non-test extension
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/no_spdx.ml"),
        b"(* RUN: %olang_fc1 %s *)
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/no_spec.mli"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/bad_cite.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: invalid_cite *)
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/missing_doc.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: specs/99.md#x *)
",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/bad_anchor.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: specs/01.md#missing *)
(* RUN: --mode calibrate *)
",
    )?;

    let report: ReadinessMatrixReport = compute_readiness_matrix(Path::new("/r"), &vfs)?;
    let row_sample: &SuiteReadinessRow = &report.totals;
    check(
        report == clone_val(&report)
            && row_sample == &clone_val(row_sample)
            && !format!("{report:?}{row_sample:?}").is_empty(),
        "ReadinessMatrixReport traits",
    )?;
    check(
        report.totals.total_files == 7
            && report.totals.spdx_spec_compliant == 2
            && report.totals.oracle_calibrated == 2
            && report.totals.olang_pass == 2
            && report.totals.olang_xfail == 1,
        "matrix counts accurate",
    )?;
    check(
        report.render(MatrixOutputFormat::Markdown).contains("| TOTAL |")
            && report
                .render(MatrixOutputFormat::Json)
                .contains(r#""suite_name": "TOTAL""#),
        "matrix markdown and json renderers",
    )?;

    vfs.inject_io_failure("/r/tests/lit/HLOML/ok.mlir");
    check(compute_readiness_matrix(Path::new("/r"), &vfs).is_err(), "read_to_string fault")?;
    vfs.inject_io_failure("/r/tests/lit");
    check(compute_readiness_matrix(Path::new("/r"), &vfs).is_err(), "list_files fault")
}

/// Exercises `ToolDiscoveryEnv` and `execute_olang_test` for audits, `configure-lit`, `check-*`, and `matrix`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn execute_audits_lit_and_checks_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env_no_parent = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::new(),
        search_dirs: vec![PathBuf::from("/search")],
    };
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/search")],
    };
    check(
        env == clone_val(&env) && env != env_no_parent && !format!("{env:?}").is_empty(),
        "ToolDiscoveryEnv traits",
    )?;

    check(
        env_no_parent.resolve_binary("t", "missing", None, &vfs).is_err()
            && env.resolve_binary("t", "x", Some(Path::new("/nope")), &vfs).is_err(),
        "resolve_binary misses",
    )?;
    vfs.write_bytes(Path::new("/explicit/bin"), b"")?;
    vfs.write_bytes(Path::new("/search/FileCheck"), b"")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-test"), b"")?;
    check(
        env.resolve_binary("t", "x", Some(Path::new("/explicit/bin")), &vfs)?
            == Path::new("/explicit/bin")
            && env.resolve_binary("t", "FileCheck", None, &vfs)? == Path::new("/search/FileCheck"),
        "resolve_binary explicit and search_dirs",
    )?;

    let ver_out = execute_olang_test(&OlangTestCommand::Version, &env, &vfs, &runner, &http)?;
    check(ver_out.contains("olang-test"), "version output")?;

    let cfg_cmd = OlangTestCommand::ConfigureLit {
        repo_root: PathBuf::from("/repo"),
        filecheck_bin: None,
    };
    check(execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http).is_err(), "missing fc1")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1"), b"")?;
    check(execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http).is_err(), "missing opt")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-opt"), b"")?;
    let cfg_bad_fc = OlangTestCommand::ConfigureLit { repo_root: PathBuf::from("/repo"), filecheck_bin: Some(PathBuf::from("/missing_fc")) };
    check(execute_olang_test(&cfg_bad_fc, &env, &vfs, &runner, &http).is_err(), "missing fc")?;
    let env_unbacked = ToolDiscoveryEnv { scratch_root: SandboxDirPath::new("/sb")?, current_exe: PathBuf::from("/cargo/bin/missing-test"), search_dirs: vec![PathBuf::from("/cargo/bin"), PathBuf::from("/search")] };
    check(execute_olang_test(&cfg_cmd, &env_unbacked, &vfs, &runner, &http).is_err(), "write_lit_site_cfg err")?;
    check(
        execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http)?.contains("configure-lit"),
        "configure-lit ok",
    )?;

    vfs.write_bytes(Path::new("/repo/REUSE.toml"), b"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
")?;
    vfs.write_bytes(Path::new("/repo/Cargo.lock"), b"version = 4
")?;
    vfs.write_bytes(Path::new("/repo/.git/hooks/pre-push"), b"#!/bin/sh
# PUSH_PROHIBITED
exit 1
")?;
    vfs.set_executable(Path::new("/repo/.git/hooks/pre-push"))?;
    vfs.write_bytes(
        Path::new("/repo/target/summary.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    for ok_cmd in [
        OlangTestCommand::SpdxAudit { repo_root: PathBuf::from("/repo") },
        OlangTestCommand::HygieneAudit { repo_root: PathBuf::from("/repo") },
        OlangTestCommand::DocAudit { repo_root: PathBuf::from("/repo") },
        OlangTestCommand::CoverageAudit { summary_json: PathBuf::from("/repo/target/summary.json") },
        OlangTestCommand::Matrix { repo_root: PathBuf::from("/repo"), format: MatrixOutputFormat::Markdown },
    ] {
        check(!execute_olang_test(&ok_cmd, &env, &vfs, &runner, &http)?.is_empty(), "audit ok")?;
    }
    vfs.write_bytes(Path::new("/bad_repo/bad.rs"), b"fn bad() { x.unwrap(); }\n")?;
    for bad_cmd in [
        OlangTestCommand::SpdxAudit { repo_root: PathBuf::from("/bad_repo") },
        OlangTestCommand::HygieneAudit { repo_root: PathBuf::from("/bad_repo") },
        OlangTestCommand::DocAudit { repo_root: PathBuf::from("/bad_repo") },
        OlangTestCommand::CoverageAudit { summary_json: PathBuf::from("/missing.json") },
    ] {
        check(execute_olang_test(&bad_cmd, &env, &vfs, &runner, &http).is_err(), "audit err")?;
    }
    let fault_mat_fs = InMemoryFs::new();
    fault_mat_fs.create_dir_all(Path::new("/m/tests/lit"))?;
    fault_mat_fs.inject_io_failure("/m/tests/lit");
    check(
        execute_olang_test(
            &OlangTestCommand::Matrix { repo_root: PathBuf::from("/m"), format: MatrixOutputFormat::Json },
            &env,
            &fault_mat_fs,
            &runner,
            &http,
        )
        .is_err(),
        "matrix fault",
    )
}

/// Exercises `CheckErrors`, `CheckSymbols`, `CheckCmi`, `DiffOracle`, `Corpus`, `FuzzGen`, and CLI binary.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn execute_runners_corpus_fuzz_and_binary_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/search")],
    };
    vfs.write_bytes(Path::new("/t.ml"), b"(* DEF: x : val *)
(* CMI-BEGIN val x : int CMI-END *)
let x = 1
")?;

    for missing_bin_cmd in [
        OlangTestCommand::CheckErrors { mode: ErrorCheckDriverMode::OracleOcamlc, source_path: PathBuf::from("/t.ml"), compiler_bin: None },
        OlangTestCommand::CheckSymbols { source_path: PathBuf::from("/t.ml"), fc1_bin: None },
        OlangTestCommand::CheckCmi { source_path: PathBuf::from("/t.ml"), fc1_bin: None },
        OlangTestCommand::DiffOracle { mode: OracleRunMode::CalibrateBytecodeVsNative, policy: ConcurrencyOutputPolicy::DeterministicExact, source_path: OcamlSourcePath::new("/t.ml")?, olang_bin: None },
    ] {
        check(execute_olang_test(&missing_bin_cmd, &env, &vfs, &runner, &http).is_err(), "missing bin")?;
    }

    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1"), b"")?;
    vfs.write_bytes(Path::new("/search/ocamlc.opt"), b"")?;
    check(
        env.resolve_oracle_toolchain("t", None, &vfs, &runner).is_err(),
        "missing ocamlopt",
    )?;
    vfs.write_bytes(Path::new("/search/ocamlopt.opt"), b"")?;
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"4.14.0
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"4.14.0
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    check(env.resolve_oracle_toolchain("t", None, &vfs, &runner).is_err(), "non-5.x rejected")?;

    check(execute_olang_test(&OlangTestCommand::CheckErrors { mode: ErrorCheckDriverMode::OlangFc1, source_path: PathBuf::from("/missing.ml"), compiler_bin: None }, &env, &vfs, &runner, &http).is_err(), "err_check read fail")?;
    check(execute_olang_test(&OlangTestCommand::CheckSymbols { source_path: PathBuf::from("/missing.ml"), fc1_bin: None }, &env, &vfs, &runner, &http).is_err(), "sym read fail")?;
    check(execute_olang_test(&OlangTestCommand::CheckCmi { source_path: PathBuf::from("/missing.ml"), fc1_bin: None }, &env, &vfs, &runner, &http).is_err(), "cmi read fail")?;

    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"x : val
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"val x : int
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    check(execute_olang_test(&OlangTestCommand::CheckErrors { mode: ErrorCheckDriverMode::OracleOcamlc, source_path: PathBuf::from("/t.ml"), compiler_bin: None }, &env, &vfs, &runner, &http).is_ok(), "oracle check-errors ok")?;
    check(execute_olang_test(&OlangTestCommand::CheckErrors { mode: ErrorCheckDriverMode::OlangFc1, source_path: PathBuf::from("/t.ml"), compiler_bin: None }, &env, &vfs, &runner, &http).is_ok(), "fc1 check-errors ok")?;
    check(execute_olang_test(&OlangTestCommand::CheckSymbols { source_path: PathBuf::from("/t.ml"), fc1_bin: None }, &env, &vfs, &runner, &http).is_ok(), "check-symbols ok")?;
    check(execute_olang_test(&OlangTestCommand::CheckCmi { source_path: PathBuf::from("/t.ml"), fc1_bin: None }, &env, &vfs, &runner, &http).is_ok(), "check-cmi ok")?;

    for _ in 0..2 {
        runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"5.5.2
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    }
    check(execute_olang_test(&OlangTestCommand::DiffOracle { mode: OracleRunMode::CompareOlangVsNative, policy: ConcurrencyOutputPolicy::DeterministicExact, source_path: OcamlSourcePath::new("/t.ml")?, olang_bin: None }, &env, &vfs, &runner, &http).is_err(), "diff-oracle compare without olang_bin")?;

    for out in [b"5.5.2
".as_slice(), b"5.5.2
", b"", b"ok
", b"", b"ok
"] {
        runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: out.to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    }
    check(execute_olang_test(&OlangTestCommand::DiffOracle { mode: OracleRunMode::CalibrateBytecodeVsNative, policy: ConcurrencyOutputPolicy::DeterministicExact, source_path: OcamlSourcePath::new("/t.ml")?, olang_bin: None }, &env, &vfs, &runner, &http).is_ok(), "diff-oracle calibrate ok")?;

    check(execute_olang_test(&OlangTestCommand::FuzzGen { seed: DeterministicSeed::new(1), count: 1, out_dir: SandboxDirPath::new("/f")?, mode: OracleRunMode::CalibrateBytecodeVsNative, olang_bin: None }, &env, &vfs, &runner, &http).is_err(), "fuzz toolchain err")?;
    for _ in 0..2 {
        runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: b"5.5.2
".to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    }
    check(execute_olang_test(&OlangTestCommand::FuzzGen { seed: DeterministicSeed::new(1), count: 0, out_dir: SandboxDirPath::new("/f")?, mode: OracleRunMode::CalibrateBytecodeVsNative, olang_bin: None }, &env, &vfs, &runner, &http).is_err(), "fuzz count 0 err")?;
    for out in [b"5.5.2
".as_slice(), b"5.5.2
", b"", b"1
", b"", b"1
"] {
        runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: out.to_vec(), raw_stderr: Vec::new(), duration_ms: 1 }));
    }
    check(execute_olang_test(&OlangTestCommand::FuzzGen { seed: DeterministicSeed::new(1), count: 1, out_dir: SandboxDirPath::new("/f")?, mode: OracleRunMode::CalibrateBytecodeVsNative, olang_bin: None }, &env, &vfs, &runner, &http).is_ok(), "fuzz ok")?;

    exercise_corpus_and_binary(&env, &vfs, &runner, &http)
}

/// Covers `execute_corpus_subcommand` (`fetch`, `verify`, `clean`) and spawns the `olang-test` binary.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_corpus_and_binary(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let payload = b"tar_bytes";
    let sha_arr: [u8; 32] = Sha256::digest(payload).into();
    let hex = olang_types::provenance::Sha256Digest::from_bytes(sha_arr).to_hex_string();
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let manifest_src = format!(
        r#"allowed_spdx = ["MIT"]
[[suite]]
name = "s1"
repo = "https://github.com/org/s1"
rev = "{rev}"
sha256 = "{hex}"
expected_spdx = "MIT"
include_globs = ["*.ml"]
tags = []
[[suite]]
name = "s2"
repo = "https://github.com/org/s2"
rev = "{rev}"
sha256 = "{hex}"
expected_spdx = "MIT"
include_globs = ["*.ml"]
tags = []
"#
    );

    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/no.toml"), corpus_root: PathBuf::from("/c"), suite_filter: None }), env, vfs, runner, http).is_err(), "fetch missing manifest")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Verify { manifest_path: PathBuf::from("/no.toml"), corpus_root: PathBuf::from("/c"), suite_filter: None }), env, vfs, runner, http).is_err(), "verify missing manifest")?;
    vfs.write_bytes(Path::new("/bad.toml"), b"not = valid")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/bad.toml"), corpus_root: PathBuf::from("/c"), suite_filter: None }), env, vfs, runner, http).is_err(), "fetch bad manifest")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Verify { manifest_path: PathBuf::from("/bad.toml"), corpus_root: PathBuf::from("/c"), suite_filter: None }), env, vfs, runner, http).is_err(), "verify bad manifest")?;

    vfs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("none")) }), env, vfs, runner, http).is_err(), "fetch filter miss")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_err(), "fetch http miss")?;

    let s2_url = ArchiveUrl::parse(&format!("https://github.com/org/s2/archive/{rev}.tar.gz"))?;
    http.register_archive(clone_val(&s2_url), b"wrong".to_vec());
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_err(), "fetch sha mismatch")?;

    http.register_archive(s2_url, payload.to_vec());
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_err(), "fetch extract fail")?;

    let stage_fail_fs = InMemoryFs::new();
    stage_fail_fs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    stage_fail_fs.write_bytes(Path::new("/c/s2/upstream/LICENSE"), b"Permission is hereby granted, free of charge")?;
    stage_fail_fs.inject_io_failure("/c/s2/PROVENANCE.txt");
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, &stage_fail_fs, runner, http).is_err(), "stage_lit_suite fail")?;

    let s1_url = ArchiveUrl::parse(&format!("https://github.com/org/s1/archive/{rev}.tar.gz"))?;
    http.register_archive(s1_url, payload.to_vec());
    vfs.write_bytes(Path::new("/c/s1/upstream/LICENSE"), b"Permission is hereby granted, free of charge")?;
    vfs.write_bytes(Path::new("/c/s2/upstream/LICENSE"), b"Permission is hereby granted, free of charge")?;
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: None }), env, vfs, runner, http).is_ok(), "fetch all ok")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_err(), "fetch s2 no tar response")?;
    runner.push_response(Ok(CommandOutput { exit_code: ProcessExitCode::new(0), raw_stdout: Vec::new(), raw_stderr: Vec::new(), duration_ms: 1 }));
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Fetch { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_ok(), "fetch s2 ok")?;

    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Verify { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("s2")) }), env, vfs, runner, http).is_ok(), "verify s2 ok")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Verify { manifest_path: PathBuf::from("/m.toml"), corpus_root: PathBuf::from("/c"), suite_filter: Some(String::from("none")) }), env, vfs, runner, http).is_err(), "verify none missing")?;

    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Clean { corpus_root: PathBuf::from("/absent") }), env, vfs, runner, http).is_ok(), "clean absent")?;
    let clean_fail_fs = InMemoryFs::new();
    clean_fail_fs.create_dir_all(Path::new("/c"))?;
    clean_fail_fs.inject_io_failure("/c");
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Clean { corpus_root: PathBuf::from("/c") }), env, &clean_fail_fs, runner, http).is_err(), "clean fault")?;
    check(execute_olang_test(&OlangTestCommand::Corpus(CorpusSubcommand::Clean { corpus_root: PathBuf::from("/c") }), env, vfs, runner, http).is_ok(), "clean ok")?;

    let bin = env!("CARGO_BIN_EXE_olang-test");
    let ok_path = Command::new(bin).arg("--version").output().map_err(|e| OlangError::io(bin, e))?;
    let ok_nopath = Command::new(bin).arg("--version").env_remove("PATH").output().map_err(|e| OlangError::io(bin, e))?;
    let bad_run = Command::new(bin).arg("bad").output().map_err(|e| OlangError::io(bin, e))?;
    check(ok_path.status.success() && ok_nopath.status.success() && !bad_run.status.success(), "olang-test main binary")
}
