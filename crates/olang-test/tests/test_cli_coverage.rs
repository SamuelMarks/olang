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
    matrix::{
        MatrixOutputFormat, ReadinessMatrixReport, SuiteReadinessRow, compute_readiness_matrix,
    },
};
use olang_types::{
    modes::{
        ConcurrencyOutputPolicy, DeterministicSeed, ErrorCheckDriverMode, OracleRunMode,
        ProcessExitCode,
    },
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
        OlangTestCommand::parse(
            &args(&["coverage-audit", "--summary-json", "/c.json"]),
            root,
        )
        .is_ok()
            && OlangTestCommand::parse(&args(&["coverage-audit"]), root).is_err()
            && OlangTestCommand::parse(&args(&["coverage-audit", "--summary-json"]), root).is_err()
            && OlangTestCommand::parse(&args(&["coverage-audit", "--bad"]), root).is_err(),
        "coverage-audit parser",
    )?;
    check(
        OlangTestCommand::parse(&args(&["doc-shield"]), root).is_ok()
            && OlangTestCommand::parse(&args(&["doc-shield", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["test-shield"]), root).is_ok()
            && OlangTestCommand::parse(
                &args(&[
                    "test-shield",
                    "--repo-root",
                    "/r",
                    "--summary-json",
                    "/s.json",
                ]),
                root,
            )
            .is_ok()
            && OlangTestCommand::parse(&args(&["test-shield", "--repo-root"]), root).is_err()
            && OlangTestCommand::parse(&args(&["test-shield", "--summary-json"]), root).is_err()
            && OlangTestCommand::parse(&args(&["test-shield", "--bad"]), root).is_err(),
        "doc-shield and test-shield parsers",
    )?;

    check(
        OlangTestCommand::parse(
            &args(&[
                "configure-lit",
                "--repo-root",
                "/r",
                "--filecheck-bin",
                "/fc",
            ]),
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
        check(
            OlangTestCommand::parse(&args(bad), root).is_err(),
            "expected err",
        )?;
    }
    Ok(())
}

/// Exercises valid CLI parsing combinations for `check-*`, `diff-oracle`, `corpus`, and `fuzz-gen`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn cli_parser_positive_runners_corpus_and_fuzz_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    for ok in [
        &["check-errors", "--mode", "oracle", "a.ml"][..],
        &[
            "check-errors",
            "--mode",
            "fc1",
            "--compiler-bin",
            "/c",
            "a.ml",
        ],
        &["check-errors", "--mode", "olang", "a.ml"],
        &["check-symbols", "--fc1-bin", "/f", "a.ml"],
        &["check-cmi", "a.mli"],
        &[
            "diff-oracle",
            "--mode",
            "calibrate",
            "--policy",
            "exact",
            "a.ml",
        ],
        &["diff-oracle", "--policy", "deterministic", "a.ml"],
        &[
            "diff-oracle",
            "--mode",
            "compare",
            "--policy",
            "unordered-lines",
            "--olang-bin",
            "/o",
            "a.ml",
        ],
        &["diff-oracle", "--policy", "exit-only", "a.ml"],
        &[
            "corpus",
            "fetch",
            "--manifest",
            "/m",
            "--corpus-root",
            "/c",
            "--suite",
            "s",
        ],
        &["corpus", "verify"],
        &["corpus", "clean"],
        &[
            "fuzz-gen",
            "--seed",
            "1",
            "--count",
            "2",
            "--out-dir",
            "/o",
            "--mode",
            "compare",
            "--olang-bin",
            "/b",
        ],
    ] {
        let parsed = OlangTestCommand::parse(&args(ok), root)?;
        if let OlangTestCommand::Corpus(sub) = &parsed {
            check(
                sub == &clone_val(sub) && !format!("{sub:?}").is_empty(),
                "CorpusSubcommand traits",
            )?;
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
        b"SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# Heading One\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/HLOML/ok.mlir"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n// SPEC: specs/01.md#heading-one\n// RUN: %olang_opt %s\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Semantics/neg.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/01.md#heading-one *)\n(* RUN: %olang_test check-errors --mode oracle %s *)\n(* XFAIL: * *)\n",
    )?;
    vfs.write_bytes(Path::new("/r/tests/lit/Semantics/Inputs/helper.c"), b"//\n")?;
    vfs.write_bytes(Path::new("/r/tests/lit/Semantics/readme.txt"), b"txt\n")?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/no_spdx.ml"),
        b"(* RUN: %olang_fc1 %s *)\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/no_spec.mli"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/bad_cite.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: invalid_cite *)\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/missing_doc.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/99.md#x *)\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Lexer/bad_anchor.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/01.md#missing *)\n(* RUN: %olang_test --mode calibrate %s *)\n",
    )?;
    vfs.write_bytes(
        Path::new("/r/tests/lit/Runtime/cmp.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/01.md#heading-one *)\n(* RUN: %olang_test diff-oracle --mode compare --olang-bin %olang %s *)\n",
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
        report.totals.total_files == 8
            && report.totals.spdx_spec_compliant == 3
            && report.totals.oracle_calibrated == 2
            && report.totals.olang_pass == 3
            && report.totals.olang_xfail == 1,
        "matrix counts accurate",
    )?;
    check(
        report
            .render(MatrixOutputFormat::Markdown)
            .contains("| TOTAL |")
            && report
                .render(MatrixOutputFormat::Json)
                .contains(r#""suite_name": "TOTAL""#),
        "matrix markdown and json renderers",
    )?;

    vfs.inject_io_failure("/r/tests/lit/HLOML/ok.mlir");
    check(
        compute_readiness_matrix(Path::new("/r"), &vfs).is_err(),
        "read_to_string fault",
    )?;
    vfs.inject_io_failure("/r/tests/lit");
    check(
        compute_readiness_matrix(Path::new("/r"), &vfs).is_err(),
        "list_files fault",
    )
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
        env_no_parent
            .resolve_binary("t", "missing", None, &vfs)
            .is_err()
            && env
                .resolve_binary("t", "x", Some(Path::new("/nope")), &vfs)
                .is_err(),
        "resolve_binary misses",
    )?;
    vfs.write_bytes(Path::new("/explicit/bin"), b"")?;
    vfs.write_bytes(Path::new("rel/bin"), b"")?;
    vfs.write_bytes(Path::new("/search/FileCheck"), b"")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-test"), b"")?;
    check(
        env.resolve_binary("t", "x", Some(Path::new("/explicit/bin")), &vfs)?
            == Path::new("/explicit/bin")
            && env
                .resolve_binary("t", "x", Some(Path::new("rel/bin")), &vfs)?
                .ends_with("rel/bin")
            && env.resolve_binary("t", "FileCheck", None, &vfs)? == Path::new("/search/FileCheck"),
        "resolve_binary explicit and search_dirs",
    )?;

    let ver_out = execute_olang_test(&OlangTestCommand::Version, &env, &vfs, &runner, &http)?;
    check(ver_out.contains("olang-test"), "version output")?;

    let cfg_cmd = OlangTestCommand::ConfigureLit {
        repo_root: PathBuf::from("/repo"),
        filecheck_bin: None,
    };
    check(
        execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http).is_err(),
        "missing olang",
    )?;
    vfs.write_bytes(Path::new("/cargo/bin/olang"), b"")?;
    check(
        execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http).is_err(),
        "missing fc1",
    )?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1"), b"")?;
    check(
        execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http).is_err(),
        "missing opt",
    )?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-opt"), b"")?;
    let cfg_bad_fc = OlangTestCommand::ConfigureLit {
        repo_root: PathBuf::from("/repo"),
        filecheck_bin: Some(PathBuf::from("/missing_fc")),
    };
    check(
        execute_olang_test(&cfg_bad_fc, &env, &vfs, &runner, &http).is_err(),
        "missing fc",
    )?;
    let env_unbacked = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/missing-test"),
        search_dirs: vec![PathBuf::from("/cargo/bin"), PathBuf::from("/search")],
    };
    check(
        execute_olang_test(&cfg_cmd, &env_unbacked, &vfs, &runner, &http).is_err(),
        "write_lit_site_cfg err",
    )?;
    check(
        execute_olang_test(&cfg_cmd, &env, &vfs, &runner, &http)?.contains("configure-lit"),
        "configure-lit ok",
    )
}

/// Exercises positive `execute_olang_test` dispatch for workspace audits, shields, and `matrix`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn execute_positive_audits_and_shields_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/search")],
    };
    vfs.write_bytes(
        Path::new("/repo/REUSE.toml"),
        b"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n",
    )?;
    vfs.write_bytes(Path::new("/repo/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(
        Path::new("/repo/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n\n# Repo\n",
    )?;
    vfs.write_bytes(
        Path::new("/repo/target/summary.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    for ok_cmd in [
        OlangTestCommand::SpdxAudit {
            repo_root: PathBuf::from("/repo"),
        },
        OlangTestCommand::HygieneAudit {
            repo_root: PathBuf::from("/repo"),
        },
        OlangTestCommand::DocAudit {
            repo_root: PathBuf::from("/repo"),
        },
        OlangTestCommand::CoverageAudit {
            summary_json: PathBuf::from("/repo/target/summary.json"),
        },
        OlangTestCommand::DocShield {
            repo_root: PathBuf::from("/repo"),
        },
        OlangTestCommand::TestShield {
            repo_root: PathBuf::from("/repo"),
            summary_json: PathBuf::from("/repo/target/summary.json"),
        },
        OlangTestCommand::Matrix {
            repo_root: PathBuf::from("/repo"),
            format: MatrixOutputFormat::Markdown,
        },
    ] {
        check(
            !execute_olang_test(&ok_cmd, &env, &vfs, &runner, &http)?.is_empty(),
            "audit ok",
        )?;
    }
    Ok(())
}

/// Exercises failure propagation across audit, shield, and `matrix` execution paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn execute_audit_failures_and_matrix_fault_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/search")],
    };
    vfs.write_bytes(Path::new("/bad_repo/bad.rs"), b"fn bad() { x.unwrap(); }\n")?;
    for bad_cmd in [
        OlangTestCommand::SpdxAudit {
            repo_root: PathBuf::from("/bad_repo"),
        },
        OlangTestCommand::HygieneAudit {
            repo_root: PathBuf::from("/bad_repo"),
        },
        OlangTestCommand::DocAudit {
            repo_root: PathBuf::from("/bad_repo"),
        },
        OlangTestCommand::CoverageAudit {
            summary_json: PathBuf::from("/missing.json"),
        },
        OlangTestCommand::DocShield {
            repo_root: PathBuf::from("/bad_repo"),
        },
        OlangTestCommand::TestShield {
            repo_root: PathBuf::from("/bad_repo"),
            summary_json: PathBuf::from("/missing.json"),
        },
    ] {
        check(
            execute_olang_test(&bad_cmd, &env, &vfs, &runner, &http).is_err(),
            "audit err",
        )?;
    }
    let fault_mat_fs = InMemoryFs::new();
    fault_mat_fs.create_dir_all(Path::new("/m/tests/lit"))?;
    fault_mat_fs.inject_io_failure("/m/tests/lit");
    check(
        execute_olang_test(
            &OlangTestCommand::Matrix {
                repo_root: PathBuf::from("/m"),
                format: MatrixOutputFormat::Json,
            },
            &env,
            &fault_mat_fs,
            &runner,
            &http,
        )
        .is_err(),
        "matrix fault",
    )
}

/// Enqueues a succeeding [`CommandOutput`] carrying `stdout` bytes onto `runner`.
///
/// # Arguments
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `stdout` - Raw standard output bytes.
fn push_ok(runner: &RecordedProcessRunner, stdout: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: stdout.to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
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
    vfs.write_bytes(
        Path::new("/t.ml"),
        b"(* DEF: x : val *)\n(* CMI-BEGIN val x : int CMI-END *)\nlet x = 1\n",
    )?;

    exercise_check_runners(&env, &vfs, &runner, &http)?;
    exercise_oracle_and_fuzz(&env, &vfs, &runner, &http)?;
    exercise_corpus_negative(&env, &vfs, &runner, &http)?;
    exercise_corpus_positive_and_binary(&env, &vfs, &runner, &http)
}

/// Covers `CheckErrors`, `CheckSymbols`, and `CheckCmi` execution and binary lookup errors.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_check_runners(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    for missing_bin_cmd in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OracleOcamlc,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::DiffOracle {
            mode: OracleRunMode::CalibrateBytecodeVsNative,
            policy: ConcurrencyOutputPolicy::DeterministicExact,
            source_path: OcamlSourcePath::new("/t.ml")?,
            olang_bin: None,
        },
    ] {
        check(
            execute_olang_test(&missing_bin_cmd, env, vfs, runner, http).is_err(),
            "missing bin",
        )?;
    }

    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1"), b"")?;
    vfs.write_bytes(Path::new("/search/ocamlc.opt"), b"")?;
    check(
        env.resolve_oracle_toolchain("t", None, vfs, runner)
            .is_err(),
        "missing ocamlopt",
    )?;
    vfs.write_bytes(Path::new("/search/ocamlopt.opt"), b"")?;
    push_ok(runner, b"4.14.0\n");
    push_ok(runner, b"4.14.0\n");
    check(
        env.resolve_oracle_toolchain("t", None, vfs, runner)
            .is_err(),
        "non-5.x rejected",
    )?;

    for missing_src in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OlangFc1,
            source_path: PathBuf::from("/missing.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/missing.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/missing.ml"),
            fc1_bin: None,
        },
    ] {
        check(
            execute_olang_test(&missing_src, env, vfs, runner, http).is_err(),
            "missing source file",
        )?;
    }

    for out in [b"".as_slice(), b"", b"x : val\n", b"val x : int\n"] {
        push_ok(runner, out);
    }
    for ok_cmd in [
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OracleOcamlc,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckErrors {
            mode: ErrorCheckDriverMode::OlangFc1,
            source_path: PathBuf::from("/t.ml"),
            compiler_bin: None,
        },
        OlangTestCommand::CheckSymbols {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
        OlangTestCommand::CheckCmi {
            source_path: PathBuf::from("/t.ml"),
            fc1_bin: None,
        },
    ] {
        check(
            execute_olang_test(&ok_cmd, env, vfs, runner, http).is_ok(),
            "check-* runner ok",
        )?;
    }
    Ok(())
}

/// Covers `DiffOracle` and `FuzzGen` execution paths across calibration, comparison, and errors.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_oracle_and_fuzz(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    for _ in 0..2 {
        push_ok(runner, b"5.5.2\n");
    }
    let cmp_missing_bin = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CompareOlangVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
    };
    check(
        execute_olang_test(&cmp_missing_bin, env, vfs, runner, http).is_err(),
        "diff-oracle compare without olang_bin",
    )?;

    for out in [
        b"5.5.2\n".as_slice(),
        b"5.5.2\n",
        b"",
        b"ok\n",
        b"",
        b"ok\n",
    ] {
        push_ok(runner, out);
    }
    let cal_ok = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
    };
    check(
        execute_olang_test(&cal_ok, env, vfs, runner, http).is_ok(),
        "diff-oracle calibrate ok",
    )?;

    let fuzz_one = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 1,
        out_dir: SandboxDirPath::new("/f")?,
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        olang_bin: None,
    };
    check(
        execute_olang_test(&fuzz_one, env, vfs, runner, http).is_err(),
        "fuzz toolchain err",
    )?;

    for _ in 0..2 {
        push_ok(runner, b"5.5.2\n");
    }
    let fuzz_zero = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 0,
        out_dir: SandboxDirPath::new("/f")?,
        mode: OracleRunMode::CalibrateBytecodeVsNative,
        olang_bin: None,
    };
    check(
        execute_olang_test(&fuzz_zero, env, vfs, runner, http).is_err(),
        "fuzz count 0 err",
    )?;

    for out in [b"5.5.2\n".as_slice(), b"5.5.2\n", b"", b"1\n", b"", b"1\n"] {
        push_ok(runner, out);
    }
    check(
        execute_olang_test(&fuzz_one, env, vfs, runner, http).is_ok(),
        "fuzz ok",
    )
}

/// Builds the two-suite corpus manifest TOML fixture and registers `/m.toml` after negative checks.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_corpus_negative(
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
        "allowed_spdx = [\"MIT\"]\n[[suite]]\nname = \"s1\"\nrepo = \"https://github.com/org/s1\"\nrev = \"{rev}\"\nsha256 = \"{hex}\"\nexpected_spdx = \"MIT\"\ninclude_globs = [\"*.ml\"]\ntags = []\n[[suite]]\nname = \"s2\"\nrepo = \"https://github.com/org/s2\"\nrev = \"{rev}\"\nsha256 = \"{hex}\"\nexpected_spdx = \"MIT\"\ninclude_globs = [\"*.ml\"]\ntags = []\n"
    );

    vfs.write_bytes(Path::new("/bad.toml"), b"not = valid")?;
    for bad_path in ["/no.toml", "/bad.toml"] {
        for sub in [
            CorpusSubcommand::Fetch {
                manifest_path: PathBuf::from(bad_path),
                corpus_root: PathBuf::from("/c"),
                suite_filter: None,
            },
            CorpusSubcommand::Verify {
                manifest_path: PathBuf::from(bad_path),
                corpus_root: PathBuf::from("/c"),
                suite_filter: None,
            },
        ] {
            check(
                execute_olang_test(&OlangTestCommand::Corpus(sub), env, vfs, runner, http).is_err(),
                "missing or malformed manifest rejected",
            )?;
        }
    }

    vfs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    for bad_filter in [Some(String::from("none")), Some(String::from("s2"))] {
        let cmd = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
            manifest_path: PathBuf::from("/m.toml"),
            corpus_root: PathBuf::from("/c"),
            suite_filter: bad_filter,
        });
        check(
            execute_olang_test(&cmd, env, vfs, runner, http).is_err(),
            "filter miss or http miss",
        )?;
    }

    let s2_url = ArchiveUrl::parse(&format!("https://github.com/org/s2/archive/{rev}.tar.gz"))?;
    let fetch_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    http.register_archive(clone_val(&s2_url), b"wrong".to_vec());
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch sha mismatch",
    )?;
    http.register_archive(s2_url, payload.to_vec());
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch extract fail",
    )?;

    let stage_fail_fs = InMemoryFs::new();
    stage_fail_fs.write_bytes(Path::new("/m.toml"), manifest_src.as_bytes())?;
    stage_fail_fs.write_bytes(
        Path::new("/c/s2/upstream/LICENSE"),
        b"Permission is hereby granted, free of charge",
    )?;
    stage_fail_fs.inject_io_failure("/c/s2/PROVENANCE.txt");
    push_ok(runner, b"");
    check(
        execute_olang_test(&fetch_s2, env, &stage_fail_fs, runner, http).is_err(),
        "stage_lit_suite fail",
    )
}

/// Covers positive `corpus` (`fetch`, `verify`, `clean`) flows and spawns the `olang-test` binary.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture containing `/m.toml` and `s2` archive.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_corpus_positive_and_binary(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let s1_url = ArchiveUrl::parse(&format!("https://github.com/org/s1/archive/{rev}.tar.gz"))?;
    http.register_archive(s1_url, b"tar_bytes".to_vec());
    for lic in ["/c/s1/upstream/LICENSE", "/c/s2/upstream/LICENSE"] {
        vfs.write_bytes(
            Path::new(lic),
            b"Permission is hereby granted, free of charge",
        )?;
    }
    push_ok(runner, b"");
    push_ok(runner, b"");
    let fetch_all = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: None,
    });
    let fetch_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Fetch {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    check(
        execute_olang_test(&fetch_all, env, vfs, runner, http).is_ok()
            && execute_olang_test(&fetch_s2, env, vfs, runner, http).is_err(),
        "fetch all ok + s2 without tar response fails",
    )?;
    push_ok(runner, b"");
    check(
        execute_olang_test(&fetch_s2, env, vfs, runner, http).is_ok(),
        "fetch s2 ok",
    )?;

    let ver_s2 = OlangTestCommand::Corpus(CorpusSubcommand::Verify {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("s2")),
    });
    let ver_none = OlangTestCommand::Corpus(CorpusSubcommand::Verify {
        manifest_path: PathBuf::from("/m.toml"),
        corpus_root: PathBuf::from("/c"),
        suite_filter: Some(String::from("none")),
    });
    let clean_absent = OlangTestCommand::Corpus(CorpusSubcommand::Clean {
        corpus_root: PathBuf::from("/absent"),
    });
    let clean_c = OlangTestCommand::Corpus(CorpusSubcommand::Clean {
        corpus_root: PathBuf::from("/c"),
    });
    let clean_fail_fs = InMemoryFs::new();
    clean_fail_fs.create_dir_all(Path::new("/c"))?;
    clean_fail_fs.inject_io_failure("/c");
    check(
        execute_olang_test(&ver_s2, env, vfs, runner, http).is_ok()
            && execute_olang_test(&ver_none, env, vfs, runner, http).is_err()
            && execute_olang_test(&clean_absent, env, vfs, runner, http).is_ok()
            && execute_olang_test(&clean_c, env, &clean_fail_fs, runner, http).is_err()
            && execute_olang_test(&clean_c, env, vfs, runner, http).is_ok(),
        "verify and clean cases",
    )?;

    let bin = env!("CARGO_BIN_EXE_olang-test");
    let ok_path = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let ok_nopath = Command::new(bin)
        .arg("--version")
        .env_remove("PATH")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let bad_run = Command::new(bin)
        .arg("bad")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    check(
        ok_path.status.success() && ok_nopath.status.success() && !bad_run.status.success(),
        "olang-test main binary",
    )
}
