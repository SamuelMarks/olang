// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration and CLI binary tests achieving 100% function, line, region, and branch coverage for `olang-test`.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::{ArchiveUrl, StubArchiveFetcher},
    process::{CommandOutput, CommandSpec, ProcessPort, RecordedProcessRunner},
};
use olang_test::{
    OracleWasmTargetSpec, ToolDiscoveryEnv, append_wasmtime_search_dirs,
    benchmark::{
        BENCHMARK_TABLE_END, BENCHMARK_TABLE_START, BenchmarkCliArgs, BenchmarkSuiteMode,
        BenchmarkWorkloadRow, CompilerModeMetrics, WASM_BENCHMARK_TABLE_END,
        WASM_BENCHMARK_TABLE_START, format_duration_ms, format_hyperfine_path, format_kib,
        format_mib, format_speed_ratio, parse_hyperfine_json, parse_hyperfine_triplet_json,
        parse_scaled_u64, render_benchmark_table, render_benchmark_table_for_mode,
        upsert_benchmark_table_for_mode, upsert_benchmark_table_in_markdown,
        wasm_benchmark_triple_for_stem,
    },
    build_discovery_search_dirs, candidate_binary_names,
    cli::{CorpusSubcommand, FuzzEngineScope, OlangTestCommand},
    execute_olang_test,
    matrix::{
        MatrixOutputFormat, ReadinessMatrixReport, SuiteReadinessRow, compute_readiness_matrix,
    },
    resolve_coverage_target_dir,
};
use olang_types::{
    compiler::TargetTriple,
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

/// Exercises CLI parsing for `pre-commit-lint`, `pre-commit-coverage`, and `pre-commit-test-shield`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected parser results.
#[test]
fn cli_parser_pre_commit_subcommands_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    check(
        OlangTestCommand::parse(&args(&["pre-commit-lint"]), root).is_ok()
            && OlangTestCommand::parse(&args(&["pre-commit-lint", "--repo-root", "/r"]), root)
                .is_ok()
            && OlangTestCommand::parse(&args(&["pre-commit-lint", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["pre-commit-coverage"]), root).is_ok()
            && OlangTestCommand::parse(
                &args(&[
                    "pre-commit-coverage",
                    "--repo-root",
                    "/r",
                    "--target-dir",
                    "/t",
                ]),
                root,
            )
            .is_ok()
            && OlangTestCommand::parse(&args(&["pre-commit-coverage", "--repo-root"]), root)
                .is_err()
            && OlangTestCommand::parse(&args(&["pre-commit-coverage", "--target-dir"]), root)
                .is_err()
            && OlangTestCommand::parse(&args(&["pre-commit-coverage", "--bad"]), root).is_err()
            && OlangTestCommand::parse(&args(&["pre-commit-test-shield"]), root).is_ok()
            && OlangTestCommand::parse(
                &args(&[
                    "pre-commit-test-shield",
                    "--repo-root",
                    "/r",
                    "--target-dir",
                    "/t",
                ]),
                root,
            )
            .is_ok()
            && OlangTestCommand::parse(&args(&["pre-commit-test-shield", "--bad"]), root).is_err(),
        "pre-commit-* parsers",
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
    let host_rooted_bin = std::env::temp_dir().join("olang_explicit_bin");
    vfs.write_bytes(&host_rooted_bin, b"")?;
    vfs.write_bytes(Path::new("/explicit/bin"), b"")?;
    vfs.write_bytes(Path::new("rel/bin"), b"")?;
    vfs.write_bytes(Path::new("/search/FileCheck"), b"")?;
    vfs.write_bytes(Path::new("/cargo/bin/olang-test"), b"")?;
    check(
        env.resolve_binary("t", "x", Some(&host_rooted_bin), &vfs)? == host_rooted_bin
            && env.resolve_binary("t", "x", Some(Path::new("/explicit/bin")), &vfs)?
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
            target_triple: None,
            wasmtime_bin: None,
            wasi_sysroot: None,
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
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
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
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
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
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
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
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: None,
        wasmtime_bin: None,
        wasi_sysroot: None,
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
    let dll_only_path = std::env::var_os("MLIR_SYS_230_PREFIX")
        .map_or_default(|prefix| PathBuf::from(prefix).join("bin"));
    let ok_minimal_path = Command::new(bin)
        .arg("--version")
        .env("PATH", dll_only_path)
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let bad_run = Command::new(bin)
        .arg("bad")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    check(
        ok_path.status.success() && ok_minimal_path.status.success() && !bad_run.status.success(),
        "olang-test main binary",
    )
}

/// Exercises `benchmark` CLI flags, decimal scaling, `hyperfine` v1/v2 JSON, and Markdown table upsert.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn benchmark_cli_parser_and_formatting_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let def_cmd = OlangTestCommand::parse(&args(&["benchmark"]), root)?;
    let full_cmd = OlangTestCommand::parse(
        &args(&[
            "benchmark",
            "--suite-dir",
            "/s",
            "--markdown-out",
            "/m.md",
            "--work-dir",
            "/w",
            "--warmup",
            "1",
            "--runs",
            "3",
            "--filter",
            "01",
            "--olang-bin",
            "/bin/olang",
            "--ocamlopt-bin",
            "/bin/ocamlopt.opt",
            "--hyperfine-bin",
            "/bin/hyperfine",
        ]),
        root,
    )?;
    check(
        def_cmd == clone_val(&def_cmd)
            && def_cmd != full_cmd
            && !format!("{def_cmd:?}{full_cmd:?}").is_empty(),
        "benchmark command traits",
    )?;

    for bad in [
        &["benchmark", "--suite-dir"][..],
        &["benchmark", "--markdown-out"],
        &["benchmark", "--work-dir"],
        &["benchmark", "--work-dir", ""],
        &["benchmark", "--warmup"],
        &["benchmark", "--warmup", "nope"],
        &["benchmark", "--runs"],
        &["benchmark", "--runs", "nope"],
        &["benchmark", "--runs", "0"],
        &["benchmark", "--filter"],
        &["benchmark", "--olang-bin"],
        &["benchmark", "--ocamlopt-bin"],
        &["benchmark", "--hyperfine-bin"],
        &["benchmark", "--unknown"],
    ] {
        check(
            OlangTestCommand::parse(&args(bad), root).is_err(),
            "invalid benchmark CLI rejected",
        )?;
    }

    for bad_num in ["", "  ", "-1.0", "1eX", ".", "12a.3", "1.2b"] {
        check(
            parse_scaled_u64(bad_num, 6, "ctx").is_err(),
            "malformed scaled decimal rejected",
        )?;
    }
    check(
        parse_scaled_u64("0", 0, "c")? == 0
            && parse_scaled_u64("+1.5", 6, "c")? == 1_500_000
            && parse_scaled_u64(".5", 6, "c")? == 500_000
            && parse_scaled_u64("5.", 6, "c")? == 5_000_000
            && parse_scaled_u64("0.0100306", 6, "c")? == 10_031
            && parse_scaled_u64("0.0100302", 6, "c")? == 10_030
            && parse_scaled_u64("1.987", 0, "c")? == 2
            && parse_scaled_u64("4.8e-5", 6, "c")? == 48
            && parse_scaled_u64("1.2E+2", 0, "c")? == 120
            && parse_scaled_u64("99999999999999999999999999", 6, "c")? == u64::MAX,
        "scaled decimal edge cases",
    )?;

    exercise_hyperfine_json_and_table_rendering()
}

/// Exercises `parse_hyperfine_json` and `parse_hyperfine_triplet_json` (v1 & v2 schemas).
///
/// # Returns
/// Parsed `v2` [`olang_test::benchmark::SampleStats`] sample for downstream table tests.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_hyperfine_json_parsing() -> OlangResult<olang_test::benchmark::SampleStats> {
    for bad_json in [
        "not json",
        "{}",
        r#"{"results": 1}"#,
        r#"{"results": []}"#,
        r#"{"results": [{"summary": {}}]}"#,
        r#"{"results": [{"summary": {"time_wall_clock": {}}}]}"#,
        r#"{"results": [{"summary": {"time_wall_clock": {"median": "x"}}}]}"#,
        r#"{"results": [{"summary": {"time_wall_clock": {"median": -1}}}]}"#,
        r#"{"results": [{"summary": {"time_wall_clock": {"median": 0.1, "stddev": -1}}}]}"#,
        r#"{"results": [{"summary": {"time_wall_clock": {"median": 0.1}, "memory_peak_resident": {"median": -1}}}]}"#,
        r#"{"results": [{}]}"#,
        r#"{"results": [{"median": -1}]}"#,
        r#"{"results": [{"median": 0.1, "stddev": -1}]}"#,
        r#"{"results": [{"median": 0.1, "memory_bytes": -1}]}"#,
    ] {
        check(
            parse_hyperfine_json("hf.json", bad_json).is_err(),
            "invalid hyperfine json rejected",
        )?;
    }

    let v2_full = parse_hyperfine_json(
        "v2",
        r#"{"results": [{"summary": {"time_wall_clock": {"median": 0.025, "stddev": 0.002}, "memory_peak_resident": {"median": 2097152.0}}}]}"#,
    )?;
    let v2_no_mem = parse_hyperfine_json(
        "v2_nomem",
        r#"{"results": [{"summary": {"time_wall_clock": {"median": 0.010, "stddev": null}}}]}"#,
    )?;
    let v1_ok = parse_hyperfine_json(
        "v1",
        r#"{"results": [{"median": 0.050, "stddev": null, "memory_bytes": 1048576}]}"#,
    )?;
    check(
        v2_full == clone_val(&v2_full)
            && v2_full != v2_no_mem
            && v2_full.median_us == 25_000
            && v2_full.stddev_us == 2_000
            && v2_full.peak_rss_bytes == 2_097_152
            && v2_no_mem.peak_rss_bytes == 0
            && v1_ok.median_us == 50_000
            && v1_ok.peak_rss_bytes == 1_048_576
            && parse_hyperfine_triplet_json("bad", "not json").is_err()
            && parse_hyperfine_triplet_json("short", r#"{"results":[{"median":0.01}]}"#).is_err()
            && parse_hyperfine_triplet_json(
                "bad0",
                r#"{"results":[{},{"median":0.01},{"median":0.01}]}"#,
            )
            .is_err()
            && parse_hyperfine_triplet_json(
                "bad1",
                r#"{"results":[{"median":0.01},{},{"median":0.01}]}"#,
            )
            .is_err()
            && parse_hyperfine_triplet_json(
                "bad2",
                r#"{"results":[{"median":0.01},{"median":0.01},{}]}"#,
            )
            .is_err()
            && parse_hyperfine_triplet_json(
                "ok3",
                r#"{"results":[{"median":0.01},{"median":0.02},{"median":0.03}]}"#,
            )
            .is_ok()
            && !format!("{v2_full:?}").is_empty(),
        "hyperfine v1, v2, and triplet parsing",
    )?;
    Ok(v2_full)
}

/// Exercises `parse_hyperfine_json` (v1 & v2), unit formatters, and `upsert_benchmark_table_in_markdown`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_hyperfine_json_and_table_rendering() -> OlangResult<()> {
    let v2_full = exercise_hyperfine_json_parsing()?;

    check(
        format_duration_ms(12_345) == "12.35 ms"
            && format_speed_ratio(75, 100) == "0.75x"
            && format_speed_ratio(100, 0) == "100.00x"
            && format_mib(2_621_440) == "2.5 MiB"
            && format_kib(4096) == "4 KiB"
            && format_hyperfine_path(Path::new(r"C:\work\bench\olang_o2_bin.exe"))
                == "C:/work/bench/olang_o2_bin.exe"
            && format_hyperfine_path(Path::new(r"C:\Program Files\olang\bin\olang.exe"))
                == "\"C:/Program Files/olang/bin/olang.exe\"",
        "formatting and hyperfine path helpers",
    )?;

    let empty_tbl = render_benchmark_table(&[], "5.5.2");
    let sample_mode = CompilerModeMetrics {
        compile: v2_full,
        execution: v2_full,
        binary_bytes: 51_200,
    };
    let row_a = BenchmarkWorkloadRow {
        name: String::from("bench_01_fast"),
        ocamlopt: clone_val(&sample_mode),
        olang_o2: sample_mode,
        olang_o3: sample_mode,
    };
    let mut row_b = clone_val(&row_a);
    row_b.name = String::from("custom_name");
    let full_tbl = render_benchmark_table(&[clone_val(&row_a), clone_val(&row_b)], "5.5.2");
    check(
        sample_mode == clone_val(&sample_mode)
            && row_a != row_b
            && !format!("{sample_mode:?}{row_a:?}").is_empty()
            && empty_tbl.contains("TOTAL / MAX-RSS / AVG-SIZE")
            && full_tbl.contains("`01_fast`")
            && full_tbl.contains("`custom_name`"),
        "table rendering and model traits",
    )?;

    check(
        upsert_benchmark_table_in_markdown("no markers", "| t |").is_err()
            && upsert_benchmark_table_in_markdown(BENCHMARK_TABLE_START, "| t |").is_err()
            && upsert_benchmark_table_in_markdown(
                &format!("{BENCHMARK_TABLE_END}\n{BENCHMARK_TABLE_START}"),
                "| t |",
            )
            .is_err(),
        "marker error validation",
    )?;
    let doc = format!(
        "# Title\nProse mentioning `{BENCHMARK_TABLE_START}` inline.\n{BENCHMARK_TABLE_START}\nold\n{BENCHMARK_TABLE_END}\n## Roadmap\nKeep me.\n"
    );
    let updated = upsert_benchmark_table_in_markdown(&doc, "| A |\n| --- |")?;
    check(
        updated.starts_with(&format!(
            "# Title\nProse mentioning `{BENCHMARK_TABLE_START}` inline.\n"
        )) && updated.ends_with("\n## Roadmap\nKeep me.\n")
            && updated.contains("| A |")
            && !updated.contains("old"),
        "surgical table replacement preserves prose",
    )
}

/// Seeds a minimal valid benchmark filesystem in `vfs` for `run_benchmark_suite` tests.
///
/// # Arguments
/// * `vfs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns an [`OlangError`] if virtual writes fail.
fn seed_benchmark_vfs(vfs: &InMemoryFs) -> OlangResult<()> {
    for bin in ["/bin/ocamlopt.opt", "/bin/olang", "/bin/hyperfine"] {
        vfs.write_bytes(Path::new(bin), b"BIN")?;
    }
    let md = format!("# Header\n{BENCHMARK_TABLE_START}\nold\n{BENCHMARK_TABLE_END}\n# Footer\n");
    vfs.write_bytes(Path::new("/repo/BENCHMARKS.md"), md.as_bytes())?;
    vfs.write_bytes(Path::new("/repo/suite/README"), b"ignore")?;
    vfs.write_bytes(Path::new("/repo/suite/notes.txt"), b"ignore")?;
    vfs.write_bytes(Path::new("/repo/suite/bench_01.ml"), b"let () = ()\n")?;
    vfs.write_bytes(Path::new("/repo/suite/bench_02.ml"), b"let () = ()\n")?;

    let hf_json = br#"{"results":[{"summary":{"time_wall_clock":{"median":0.020,"stddev":0.001},"memory_peak_resident":{"median":3145728.0}}},{"summary":{"time_wall_clock":{"median":0.015,"stddev":0.001},"memory_peak_resident":{"median":2097152.0}}},{"summary":{"time_wall_clock":{"median":0.012,"stddev":0.001},"memory_peak_resident":{"median":2097152.0}}}]}"#;
    for exe in ["ocamlopt_bin.exe", "olang_o2_bin.exe", "olang_o3_bin.exe"] {
        vfs.write_bytes(&Path::new("/work/bench_01_0000").join(exe), &[0_u8; 4096])?;
    }
    for jf in ["compile_all.json", "run_all.json"] {
        vfs.write_bytes(&Path::new("/work/bench_01_0000").join(jf), hf_json)?;
    }
    Ok(())
}

/// Enqueues a complete successful sequence of subprocess responses for one benchmark workload.
///
/// # Arguments
/// * `runner` - Target [`RecordedProcessRunner`].
/// * `ref_out` - `ocamlopt_bin` stdout bytes.
/// * `two_out` - `olang_o2_bin` stdout bytes.
/// * `three_out` - `olang_o3_bin` stdout bytes.
/// * `hf_steps` - Number of trailing `hyperfine` invocations to enqueue (`0..=6`).
fn push_workload_responses(
    runner: &RecordedProcessRunner,
    ref_out: &[u8],
    two_out: &[u8],
    three_out: &[u8],
    hf_steps: usize,
) {
    push_ok(runner, b"5.5.2\n");
    push_ok(runner, b"");
    push_ok(runner, ref_out);
    push_ok(runner, b"");
    push_ok(runner, two_out);
    push_ok(runner, b"");
    push_ok(runner, three_out);
    for _ in 0..hf_steps {
        push_ok(runner, b"");
    }
}

/// Builds a baseline [`BenchmarkCliArgs`] targeting `/repo` and `/work` with optional filter `"01"`.
///
/// # Returns
/// Configured [`BenchmarkCliArgs`].
///
/// # Errors
/// Returns [`OlangError`] if `/work` validation fails.
fn sample_bench_args() -> OlangResult<BenchmarkCliArgs> {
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

/// Exercises all discovery, parity, subprocess, `hyperfine`, and I/O branches in `run_benchmark_suite`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn benchmark_execution_pipeline_covers_all_branches() -> OlangResult<()> {
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let http = StubArchiveFetcher::new();
    let base_args = sample_bench_args()?;
    let cmd = OlangTestCommand::Benchmark(clone_val(&base_args));

    // 1. Missing markdown & missing markers
    let empty_fs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing markdown_out fails",
    )?;
    empty_fs.write_bytes(Path::new("/repo/BENCHMARKS.md"), b"no markers")?;
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing markers fails",
    )?;

    // 2. Missing binaries one by one
    empty_fs.write_bytes(
        Path::new("/repo/BENCHMARKS.md"),
        format!("{BENCHMARK_TABLE_START}\n{BENCHMARK_TABLE_END}").as_bytes(),
    )?;
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing ocamlopt.opt",
    )?;
    empty_fs.write_bytes(Path::new("/bin/ocamlopt.opt"), b"1")?;
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing olang",
    )?;
    empty_fs.write_bytes(Path::new("/bin/olang"), b"1")?;
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing hyperfine",
    )?;

    // 3. Version check failures: spawn err, non-zero exit (valid + invalid utf8 stderr), invalid utf8 stdout, 4.x
    empty_fs.write_bytes(Path::new("/bin/hyperfine"), b"1")?;
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "ocamlopt -version spawn err",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: b"boom".to_vec(),
        duration_ms: 1,
    }));
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "ocamlopt -version exit 1",
    )?;
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: vec![0xFF_u8],
        duration_ms: 1,
    }));
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "non-zero exit invalid utf8 stderr",
    )?;
    push_ok(&runner, &[0xFF_u8]);
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "zero exit invalid utf8 stdout",
    )?;
    push_ok(&runner, b"4.14.2\n");
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "ocaml 4.x rejected",
    )?;

    // 4. Suite directory list error and empty matching workloads
    push_ok(&runner, b"5.5.2\n");
    check(
        execute_olang_test(&cmd, &env, &empty_fs, &runner, &http).is_err(),
        "missing suite_dir fails",
    )?;
    let vfs = InMemoryFs::new();
    seed_benchmark_vfs(&vfs)?;
    let mut unmatched_args = clone_val(&base_args);
    unmatched_args.suite_filter = Some(String::from("nonexistent"));
    push_ok(&runner, b"5.5.2\n");
    check(
        execute_olang_test(
            &OlangTestCommand::Benchmark(unmatched_args),
            &env,
            &vfs,
            &runner,
            &http,
        )
        .is_err(),
        "empty matched suite rejected",
    )?;

    exercise_benchmark_workload_faults(&env, &base_args, &http)?;
    exercise_benchmark_success_and_readonly_write(&env, &base_args, &http)
}

/// Exercises per-workload staging, compile/probe, parity mismatch, and `hyperfine` step failures.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `base_args` - Baseline [`BenchmarkCliArgs`].
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_benchmark_workload_faults(
    env: &ToolDiscoveryEnv,
    base_args: &BenchmarkCliArgs,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let cmd = OlangTestCommand::Benchmark(clone_val(base_args));
    let runner = RecordedProcessRunner::new();

    // Faults on mkdir `/work/bench_01_0000`, read `/repo/suite/bench_01.ml`, write `/work/bench_01_0000/bench_01.ml`
    for fault_path in [
        "/work/bench_01_0000",
        "/repo/suite/bench_01.ml",
        "/work/bench_01_0000/bench_01.ml",
    ] {
        let ffs = InMemoryFs::new();
        seed_benchmark_vfs(&ffs)?;
        ffs.inject_io_failure(fault_path);
        push_ok(&runner, b"5.5.2\n");
        check(
            execute_olang_test(&cmd, env, &ffs, &runner, http).is_err(),
            "workload staging fs fault",
        )?;
    }

    // Missing compiled binary `ocamlopt_bin.exe`
    let missing_bin_fs = InMemoryFs::new();
    seed_benchmark_vfs(&missing_bin_fs)?;
    missing_bin_fs.inject_io_failure("/work/bench_01_0000/ocamlopt_bin.exe");
    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cmd, env, &missing_bin_fs, &runner, http).is_err(),
        "missing compiled exe fails",
    )?;

    // Subprocess queue exhaustion at each step: ocamlopt compile/run, o2 compile, o3 compile, and 6 hyperfine runs
    let vfs = InMemoryFs::new();
    seed_benchmark_vfs(&vfs)?;
    for ok_count in [1_usize, 2, 3, 5] {
        for _ in 0..ok_count {
            push_ok(&runner, b"5.5.2\n");
        }
        check(
            execute_olang_test(&cmd, env, &vfs, &runner, http).is_err(),
            "compile/probe subprocess failure",
        )?;
    }

    // Stdout parity mismatches (`oc != o2` and `oc == o2 && oc != o3`)
    push_workload_responses(&runner, b"42\n", b"99\n", b"42\n", 0);
    check(
        execute_olang_test(&cmd, env, &vfs, &runner, http).is_err(),
        "oc != o2 parity mismatch",
    )?;
    push_workload_responses(&runner, b"42\n", b"42\n", b"99\n", 0);
    check(
        execute_olang_test(&cmd, env, &vfs, &runner, http).is_err(),
        "oc != o3 parity mismatch",
    )?;

    // Failure at each of the 2 interleaved hyperfine JSON steps (`0..2`) + missing/corrupt JSON
    for hf_ok in 0..2_usize {
        push_workload_responses(&runner, b"42\n", b"42\n", b"42\n", hf_ok);
        check(
            execute_olang_test(&cmd, env, &vfs, &runner, http).is_err(),
            "hyperfine step failure",
        )?;
    }
    let bad_hf_fs = InMemoryFs::new();
    seed_benchmark_vfs(&bad_hf_fs)?;
    bad_hf_fs.inject_io_failure("/work/bench_01_0000/run_all.json");
    push_workload_responses(&runner, b"42\n", b"42\n", b"42\n", 1);
    check(
        execute_olang_test(&cmd, env, &bad_hf_fs, &runner, http).is_err(),
        "missing hyperfine json file",
    )?;
    let corrupt_hf_fs = InMemoryFs::new();
    seed_benchmark_vfs(&corrupt_hf_fs)?;
    corrupt_hf_fs.write_bytes(Path::new("/work/bench_01_0000/run_all.json"), b"bad")?;
    push_workload_responses(&runner, b"42\n", b"42\n", b"42\n", 1);
    check(
        execute_olang_test(&cmd, env, &corrupt_hf_fs, &runner, http).is_err(),
        "corrupt hyperfine json file",
    )
}

/// Exercises a full green `run_benchmark_suite` run (with `filter: None` and `Some`) and read-only write failure.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `base_args` - Baseline [`BenchmarkCliArgs`].
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_benchmark_success_and_readonly_write(
    env: &ToolDiscoveryEnv,
    base_args: &BenchmarkCliArgs,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    seed_benchmark_vfs(&vfs)?;
    let _ = vfs.remove_dir_all(Path::new("/repo/suite/bench_02.ml"));
    let mut no_filter_args = clone_val(base_args);
    no_filter_args.suite_filter = None;

    let vfs_single = InMemoryFs::new();
    seed_benchmark_vfs(&vfs_single)?;
    let runner = RecordedProcessRunner::new();
    push_workload_responses(&runner, b"42\n", b"42\n", b"42\n", 2);
    let summary = execute_olang_test(
        &OlangTestCommand::Benchmark(clone_val(base_args)),
        env,
        &vfs_single,
        &runner,
        http,
    )?;
    let updated_md = vfs_single.read_to_string(Path::new("/repo/BENCHMARKS.md"))?;
    check(
        summary.contains("1 workloads vs ocamlopt 5.5.2")
            && updated_md.starts_with("# Header\n")
            && updated_md.ends_with("\n# Footer\n")
            && updated_md.contains("`01`"),
        "full benchmark update success",
    )?;

    // Also cover `suite_filter = None` on a 1-file suite
    let vfs_nofilter = InMemoryFs::new();
    for bin in ["/bin/ocamlopt.opt", "/bin/olang", "/bin/hyperfine"] {
        vfs_nofilter.write_bytes(Path::new(bin), b"BIN")?;
    }
    vfs_nofilter.write_bytes(
        Path::new("/repo/BENCHMARKS.md"),
        format!("# H\n{BENCHMARK_TABLE_START}\n{BENCHMARK_TABLE_END}\n").as_bytes(),
    )?;
    vfs_nofilter.write_bytes(Path::new("/repo/suite/bench_01.ml"), b"let () = ()\n")?;
    let hf_json = br#"{"results":[{"median":0.010,"stddev":0.001,"memory_bytes":1048576},{"median":0.009,"stddev":0.001,"memory_bytes":1048576},{"median":0.008,"stddev":0.001,"memory_bytes":1048576}]}"#;
    for exe in ["ocamlopt_bin.exe", "olang_o2_bin.exe", "olang_o3_bin.exe"] {
        vfs_nofilter.write_bytes(&Path::new("/work/bench_01_0000").join(exe), &[0_u8; 2048])?;
    }
    for jf in ["compile_all.json", "run_all.json"] {
        vfs_nofilter.write_bytes(&Path::new("/work/bench_01_0000").join(jf), hf_json)?;
    }
    push_workload_responses(&runner, b"42\n", b"42\n", b"42\n", 2);
    check(
        execute_olang_test(
            &OlangTestCommand::Benchmark(no_filter_args),
            env,
            &vfs_nofilter,
            &runner,
            http,
        )
        .is_ok(),
        "unfiltered benchmark suite success",
    )?;
    exercise_benchmark_final_write_fault(env, base_args, http)
}

/// [`ProcessPort`] wrapper injecting an [`InMemoryFs`] fault on `fault_path` once subprocess execution starts.
#[derive(Debug)]
struct FaultPathOnProcess<'a> {
    /// Underlying recorded subprocess queue.
    inner: RecordedProcessRunner,
    /// Target virtual filesystem to fault after initial preflight reads succeed.
    vfs: &'a InMemoryFs,
    /// Virtual path marked failing on the first subprocess invocation.
    fault_path: &'a str,
}

impl ProcessPort for FaultPathOnProcess<'_> {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        self.vfs.inject_io_failure(self.fault_path);
        self.inner.run_command(spec)
    }
}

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

/// Exercises the final `fs.write_bytes(&args.markdown_out, ...)` error branch cross-platform via [`InMemoryFs`].
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `base_args` - Baseline [`BenchmarkCliArgs`].
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn exercise_benchmark_final_write_fault(
    env: &ToolDiscoveryEnv,
    base_args: &BenchmarkCliArgs,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let suite_fault_fs = InMemoryFs::new();
    seed_benchmark_vfs(&suite_fault_fs)?;
    suite_fault_fs.inject_io_failure("/repo/suite");
    let suite_fault_runner = RecordedProcessRunner::new();
    push_ok(&suite_fault_runner, b"5.5.2\n");
    check(
        execute_olang_test(
            &OlangTestCommand::Benchmark(clone_val(base_args)),
            env,
            &suite_fault_fs,
            &suite_fault_runner,
            http,
        )
        .is_err(),
        "suite_dir list_files_recursive fault",
    )?;

    let vfs = InMemoryFs::new();
    seed_benchmark_vfs(&vfs)?;
    let fault_runner = FaultPathOnProcess {
        inner: RecordedProcessRunner::new(),
        vfs: &vfs,
        fault_path: "/repo/BENCHMARKS.md",
    };
    push_workload_responses(&fault_runner.inner, b"42\n", b"42\n", b"42\n", 2);
    let res = execute_olang_test(
        &OlangTestCommand::Benchmark(clone_val(base_args)),
        env,
        &vfs,
        &fault_runner,
        http,
    );
    check(res.is_err(), "final markdown_out write failure")
}

/// Exercises Windows `.exe` tool discovery, `SystemRoot\System32` search dirs, and fallback binary lookup.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected discovery results.
#[test]
fn windows_exe_tool_discovery_covers_all_branches() -> OlangResult<()> {
    check(
        candidate_binary_names("olang") == vec![String::from("olang"), String::from("olang.exe")]
            && candidate_binary_names("ocamlc.opt")
                == vec![String::from("ocamlc.opt"), String::from("ocamlc.opt.exe")]
            && candidate_binary_names("olang.exe") == vec![String::from("olang.exe")]
            && candidate_binary_names("OLANG.EXE") == vec![String::from("OLANG.EXE")],
        "candidate_binary_names handles extensionless, .opt, and .exe/.EXE inputs",
    )?;

    let minimal_dirs = build_discovery_search_dirs(None, None);
    let windows_dirs = build_discovery_search_dirs(
        Some(OsStr::new("/custom/llvm/bin")),
        Some(OsStr::new("/Windows")),
    );
    check(
        minimal_dirs.contains(&PathBuf::from("/usr/bin"))
            && !minimal_dirs.contains(&PathBuf::from("/Windows/System32"))
            && windows_dirs.contains(&PathBuf::from("/custom/llvm/bin"))
            && windows_dirs.contains(&PathBuf::from("/Windows/System32")),
        "build_discovery_search_dirs appends PATH, SystemRoot/System32, and /usr/bin",
    )?;

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/cargo/bin/olang-fc1.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/llvm23/bin/FileCheck.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/opam/bin/ocamlc.opt.exe"), b"MZ")?;
    vfs.write_bytes(Path::new("/Windows/System32/curl.exe"), b"MZ")?;

    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/cargo/bin/olang-test.exe"),
        search_dirs: vec![
            PathBuf::from("/llvm23/bin"),
            PathBuf::from("/opam/bin"),
            PathBuf::from("/Windows/System32"),
        ],
    };
    check(
        env.resolve_binary("t", "olang-fc1", None, &vfs)? == Path::new("/cargo/bin/olang-fc1.exe")
            && env.resolve_binary("t", "olang-fc1.exe", None, &vfs)?
                == Path::new("/cargo/bin/olang-fc1.exe")
            && env.resolve_binary("t", "FileCheck", None, &vfs)?
                == Path::new("/llvm23/bin/FileCheck.exe")
            && env.resolve_binary("t", "ocamlc.opt", None, &vfs)?
                == Path::new("/opam/bin/ocamlc.opt.exe")
            && env.resolve_binary_or_fallback("curl", &vfs)
                == Path::new("/Windows/System32/curl.exe")
            && env.resolve_binary_or_fallback("missing-tool", &vfs) == Path::new("missing-tool"),
        "resolve_binary and resolve_binary_or_fallback discover .exe tools deterministically",
    )
}

/// Exercises `pre-commit-lint` across all subprocess and in-process auditor branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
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

    // 1. Empty repo_root rejected by SandboxDirPath::new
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
    // 2. clippy spawn error, non-zero + invalid UTF-8 stderr, non-zero + UTF-8 stderr, and doc failure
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
/// Returns an [`OlangError`] on unexpected test results.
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

/// Exercises `resolve_coverage_target_dir`, `pre-commit-coverage`, and `pre-commit-test-shield` across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn pre_commit_coverage_and_test_shield_cover_all_branches() -> OlangResult<()> {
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

    // 1. cov_target mkdir fault & olang-rt build failure & clean failure & llvm-cov failure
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
        "llvm-cov clean --profraw-only err after olang-rt build",
    )?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err(),
        "llvm-cov --no-clean err after clean",
    )?;

    // 2. libolang_rt.a present -> skips olang-rt build -> fails missing summary_json
    vfs.write_bytes(Path::new("/cov/debug/libolang_rt.a"), b"AR")?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &vfs, &runner, &http).is_err(),
        "missing summary.json after llvm-cov",
    )?;

    // 3. olang_rt.lib present (Windows MSVC staticlib) -> skips olang-rt build -> fails missing README.md
    let msvc_fs = InMemoryFs::new();
    msvc_fs.write_bytes(Path::new("/cov/debug/olang_rt.lib"), b"LIB")?;
    msvc_fs.write_bytes(
        Path::new("/cov/llvm-cov-summary.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    push_ok(&runner, b"");
    push_ok(&runner, b"");
    check(
        execute_olang_test(&cov_cmd, &env, &msvc_fs, &runner, &http).is_err(),
        "missing README.md in pre-commit-coverage",
    )?;

    // 4. Full green pre-commit-coverage (building olang-rt when absent) + pre-commit-test-shield branches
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

/// Exercises `PreCommitTestShield` fast-path (existing summary) and slow-path (missing summary generation).
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `existing_fs` - [`InMemoryFs`] already containing `/cov/llvm-cov-summary.json` and `/repo/README.md`.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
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
    let slow_ok = execute_olang_test(&shield_cmd, env, &cold_fs, &writer_runner, http)?;
    check(
        slow_ok.contains("test-shield:") && writer_runner.inner.calls().len() == 2,
        "pre-commit-test-shield slow-path generates summary and updates README.md",
    )
}

/// Exercises `WebAssembly` CLI flags for `oracle`, `diff-oracle`, `fuzz-gen`, and `benchmark --wasm`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected parser results.
#[test]
fn wasm_cli_flags_and_discovery_helpers_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    for ok_args in [
        &[
            "oracle",
            "--mode",
            "compare",
            "--target",
            "wasm32-wasip1",
            "--wasmtime-bin",
            "/wt",
            "--wasi-sysroot",
            "/sr",
            "a.ml",
        ][..],
        &[
            "diff-oracle",
            "--target=wasm32-wasip1-threads",
            "--wasmtime-bin=/wt2",
            "--wasi-sysroot=/sr2",
            "a.ml",
        ],
        &[
            "fuzz-gen",
            "--seed",
            "1",
            "--count",
            "2",
            "--out-dir",
            "/o",
            "--target",
            "wasm32-wasip1",
            "--wasmtime-bin",
            "/wt",
            "--wasi-sysroot",
            "/sr",
        ],
        &[
            "fuzz-gen",
            "--seed",
            "1",
            "--count",
            "2",
            "--out-dir",
            "/o",
            "--target=wasm32-wasip1-threads",
            "--wasmtime-bin=/wt2",
            "--wasi-sysroot=/sr2",
        ],
        &["benchmark", "--wasm", "--wasmtime-bin", "/wt"],
    ] {
        let _ = OlangTestCommand::parse(&args(ok_args), root)?;
    }

    for bad_args in [
        &["oracle", "--target"][..],
        &["oracle", "--target", "bad", "a.ml"],
        &["oracle", "--target=bad", "a.ml"],
        &["oracle", "--wasmtime-bin"],
        &["oracle", "--wasi-sysroot"],
        &["fuzz-gen", "--target"],
        &["fuzz-gen", "--target", "bad"],
        &["fuzz-gen", "--target=bad"],
        &["fuzz-gen", "--wasmtime-bin"],
        &["fuzz-gen", "--wasi-sysroot"],
        &["benchmark", "--wasmtime-bin"],
    ] {
        check(
            OlangTestCommand::parse(&args(bad_args), root).is_err(),
            "invalid wasm CLI rejected",
        )?;
    }

    let mut dirs = Vec::new();
    append_wasmtime_search_dirs(&mut dirs, None, None, None);
    append_wasmtime_search_dirs(
        &mut dirs,
        Some(OsStr::new("")),
        Some(OsStr::new("")),
        Some(OsStr::new("")),
    );
    check(dirs.is_empty(), "empty env vars skipped")?;
    append_wasmtime_search_dirs(
        &mut dirs,
        Some(OsStr::new("/opt/wt")),
        Some(OsStr::new("/Users/u")),
        Some(OsStr::new("C:/Users/u")),
    );
    check(dirs.len() == 3, "non-empty wasmtime search dirs appended")
}

/// Exercises `OracleWasmTargetSpec`, `configure_oracle_wasm_target`, and WASM `DiffOracle`/`FuzzGen` execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected execution results.
#[test]
fn wasm_oracle_and_fuzz_execution_cover_all_branches() -> OlangResult<()> {
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let host_triple = TargetTriple::new("aarch64-apple-darwin")?;
    let spec_def = OracleWasmTargetSpec::default();
    let spec_wasm = OracleWasmTargetSpec {
        target_triple: Some(&wasip1),
        wasmtime_bin: Some(Path::new("/bin/wasmtime")),
        wasi_sysroot: Some(Path::new("/wasi-sysroot")),
    };
    check(
        spec_def == clone_val(&spec_def)
            && spec_def != spec_wasm
            && !format!("{spec_wasm:?}").is_empty(),
        "OracleWasmTargetSpec traits",
    )?;

    let vfs = InMemoryFs::new();
    for p in ["/bin/ocamlc.opt", "/bin/ocamlopt.opt", "/bin/olang"] {
        vfs.write_bytes(Path::new(p), b"BIN")?;
    }
    vfs.write_bytes(Path::new("/t.ml"), b"let () = print_endline \"ok\"\n")?;
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();

    // Explicit olang_bin + host non-WASM triple keeps HostNative mode
    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    let base_tc =
        env.resolve_oracle_toolchain("t", Some(PathBuf::from("/bin/olang")), &vfs, &runner)?;
    let host_tc = env.configure_oracle_wasm_target(
        "t",
        base_tc,
        OracleWasmTargetSpec {
            target_triple: Some(&host_triple),
            wasmtime_bin: None,
            wasi_sysroot: None,
        },
        &vfs,
    )?;
    check(!host_tc.target_mode.is_wasm(), "non-wasm triple stays host")?;

    exercise_wasm_oracle_and_fuzz_commands(&env, &vfs, &runner, &http, &wasip1)
}

/// Exercises missing-`wasmtime` errors and green WASM runs for `DiffOracle` and `FuzzGen`.
///
/// # Arguments
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - [`InMemoryFs`] fixture containing OCaml and `olang` binaries.
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
/// * `wasip1` - `wasm32-wasip1` [`TargetTriple`].
///
/// # Errors
/// Returns an [`OlangError`] on unexpected execution results.
fn exercise_wasm_oracle_and_fuzz_commands(
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
    wasip1: &TargetTriple,
) -> OlangResult<()> {
    let diff_wasm = OlangTestCommand::DiffOracle {
        mode: OracleRunMode::CompareOlangVsNative,
        policy: ConcurrencyOutputPolicy::DeterministicExact,
        source_path: OcamlSourcePath::new("/t.ml")?,
        olang_bin: None,
        target_triple: Some(wasip1.clone()),
        wasmtime_bin: None,
        wasi_sysroot: Some(PathBuf::from("/wasi-sysroot")),
    };
    let fuzz_wasm = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(7),
        count: 1,
        out_dir: SandboxDirPath::new("/wfuzz")?,
        mode: OracleRunMode::CompareOlangVsNative,
        scope: FuzzEngineScope::TwoWay,
        olang_bin: None,
        target_triple: Some(wasip1.clone()),
        wasmtime_bin: None,
        wasi_sysroot: None,
    };

    for cmd in [&diff_wasm, &fuzz_wasm] {
        push_ok(runner, b"5.5.2\n");
        push_ok(runner, b"5.5.2\n");
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_err(),
            "missing wasmtime fails wasm oracle/fuzz",
        )?;
    }

    vfs.write_bytes(Path::new("/bin/wasmtime"), b"WT")?;
    for cmd in [&diff_wasm, &fuzz_wasm] {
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
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_ok(),
            "wasm diff-oracle and fuzz-gen succeed with auto-discovered olang and wasmtime",
        )?;
    }
    Ok(())
}

/// Exercises `BenchmarkSuiteMode::WasmWasi` traits, table splicing, and full `Wasmtime` execution + faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
#[test]
fn wasm_benchmark_suite_mode_covers_all_branches() -> OlangResult<()> {
    let host_m = BenchmarkSuiteMode::default();
    let wasm_m = BenchmarkSuiteMode::WasmWasi;
    check(
        host_m == BenchmarkSuiteMode::HostNative
            && host_m == clone_val(&host_m)
            && host_m != wasm_m
            && !format!("{wasm_m:?}").is_empty()
            && host_m.table_markers() == (BENCHMARK_TABLE_START, BENCHMARK_TABLE_END)
            && wasm_m.table_markers() == (WASM_BENCHMARK_TABLE_START, WASM_BENCHMARK_TABLE_END)
            && wasm_benchmark_triple_for_stem("bench_08_multicore_domains_atomics")
                == "wasm32-wasip1-threads"
            && wasm_benchmark_triple_for_stem("bench_domains_only") == "wasm32-wasip1-threads"
            && wasm_benchmark_triple_for_stem("bench_01_int63") == "wasm32-wasip1",
        "BenchmarkSuiteMode traits and stem triple selector",
    )?;

    let dual_md = format!(
        "# Native\n{BENCHMARK_TABLE_START}\nnative_keep\n{BENCHMARK_TABLE_END}\n# Wasm\n{WASM_BENCHMARK_TABLE_START}\nwasm_old\n{WASM_BENCHMARK_TABLE_END}\n"
    );
    let wasm_tbl = render_benchmark_table_for_mode(&[], "5.5.2", wasm_m);
    let spliced = upsert_benchmark_table_for_mode(&dual_md, &wasm_tbl, wasm_m)?;
    check(
        spliced.contains("native_keep")
            && !spliced.contains("wasm_old")
            && spliced.contains("`wasmtime` Run")
            && upsert_benchmark_table_for_mode("no wasm markers", "| x |", wasm_m).is_err()
            && upsert_benchmark_table_for_mode(WASM_BENCHMARK_TABLE_START, "| x |", wasm_m)
                .is_err(),
        "surgical WASM benchmark table replacement preserves native table",
    )?;

    exercise_wasm_benchmark_pipeline_and_faults(&dual_md)
}

/// Seeds a virtual filesystem and exercises `BenchmarkSuiteMode::WasmWasi` faults and multi-triple success.
///
/// # Arguments
/// * `dual_md` - Initial `BENCHMARKS.md` text containing both native and WASM table markers.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
fn exercise_wasm_benchmark_pipeline_and_faults(dual_md: &str) -> OlangResult<()> {
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/sb")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };
    let http = StubArchiveFetcher::new();
    let mut wasm_args = sample_bench_args()?;
    wasm_args.mode = BenchmarkSuiteMode::WasmWasi;
    wasm_args.suite_filter = None;
    let cmd = OlangTestCommand::Benchmark(wasm_args);

    let vfs = InMemoryFs::new();
    for bin in ["/bin/ocamlopt.opt", "/bin/olang", "/bin/hyperfine"] {
        vfs.write_bytes(Path::new(bin), b"BIN")?;
    }
    vfs.write_bytes(Path::new("/repo/BENCHMARKS.md"), dual_md.as_bytes())?;
    vfs.write_bytes(Path::new("/repo/suite/bench_01_int63.ml"), b"let () = ()\n")?;
    vfs.write_bytes(
        Path::new("/repo/suite/bench_08_multicore.ml"),
        b"let () = ()\n",
    )?;
    let runner = RecordedProcessRunner::new();
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "missing wasmtime in --wasm mode fails",
    )?;

    vfs.write_bytes(Path::new("/bin/wasmtime"), b"WT")?;
    // Missing compiled olang_o2_bin.wasm fault
    for out in [b"5.5.2\n".as_slice(), b"", b"42\n", b""] {
        push_ok(&runner, out);
    }
    vfs.write_bytes(
        Path::new("/work/bench_01_int63_0000/ocamlopt_bin.exe"),
        &[0_u8; 1024],
    )?;
    check(
        execute_olang_test(&cmd, &env, &vfs, &runner, &http).is_err(),
        "missing olang_o2_bin.wasm fails",
    )?;

    exercise_wasm_benchmark_subprocess_faults_and_green(&cmd, &env, &vfs, &runner, &http)
}

/// Covers remaining WASM compile/run subprocess faults and full 2-workload (`wasip1` + `wasip1-threads`) pass.
///
/// # Arguments
/// * `cmd` - `Benchmark` command in `WasmWasi` mode.
/// * `env` - Shared [`ToolDiscoveryEnv`].
/// * `vfs` - Seeded [`InMemoryFs`].
/// * `runner` - [`RecordedProcessRunner`] fixture.
/// * `http` - [`StubArchiveFetcher`] fixture.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected benchmark results.
fn exercise_wasm_benchmark_subprocess_faults_and_green(
    cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    vfs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    http: &StubArchiveFetcher,
) -> OlangResult<()> {
    let hf_json = br#"{"results":[{"median":0.010,"stddev":0.001,"memory_bytes":1048576},{"median":0.012,"stddev":0.001,"memory_bytes":2097152},{"median":0.011,"stddev":0.001,"memory_bytes":2097152}]}"#;
    for dir in ["/work/bench_01_int63_0000", "/work/bench_08_multicore_0000"] {
        for bin in ["ocamlopt_bin.exe", "olang_o2_bin.wasm", "olang_o3_bin.wasm"] {
            vfs.write_bytes(&Path::new(dir).join(bin), &[0_u8; 2048])?;
        }
        for jf in ["compile_all.json", "run_all.json"] {
            vfs.write_bytes(&Path::new(dir).join(jf), hf_json)?;
        }
    }

    // Queue exhaustion at o2 compile (3), o2 wasmtime run (4), o3 compile (5), o3 wasmtime run (6)
    for ok_count in [3_usize, 4, 5, 6] {
        push_ok(runner, b"5.5.2\n");
        for _ in 1..ok_count {
            push_ok(runner, b"42\n");
        }
        check(
            execute_olang_test(cmd, env, vfs, runner, http).is_err(),
            "wasm compile/run subprocess failure",
        )?;
    }

    // Full green 2-workload WASM run (`bench_01_int63` + `bench_08_multicore`)
    push_ok(runner, b"5.5.2\n");
    for _ in 0..2 {
        for out in [
            b"".as_slice(),
            b"42\n",
            b"",
            b"42\n",
            b"",
            b"42\n",
            b"",
            b"",
        ] {
            push_ok(runner, out);
        }
    }
    let summary = execute_olang_test(cmd, env, vfs, runner, http)?;
    let updated = vfs.read_to_string(Path::new("/repo/BENCHMARKS.md"))?;
    check(
        summary.contains("2 workloads vs ocamlopt 5.5.2")
            && updated.contains("native_keep")
            && updated.contains("`01_int63`")
            && updated.contains("`08_multicore`"),
        "full 2-workload wasm benchmark suite succeeds",
    )
}

/// Exercises `FuzzEngineScope::FourWay` (`--four-way`) CLI parsing and derived traits.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected CLI parse outcomes.
#[test]
fn four_way_fuzz_gen_cli_parsing_and_traits_cover_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let s2 = FuzzEngineScope::TwoWay;
    let s4 = FuzzEngineScope::FourWay {
        wasm_triple: wasip1,
    };
    check(
        s2 == clone_val(&s2) && s4 == clone_val(&s4) && s2 != s4 && !format!("{s4:?}").is_empty(),
        "FuzzEngineScope derived traits",
    )?;

    for bad_cli in [
        &[
            "fuzz-gen",
            "--four-way",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/o",
        ][..],
        &[
            "fuzz-gen",
            "--four-way",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/o",
        ],
    ] {
        check(
            OlangTestCommand::parse(&args(bad_cli), root).is_err(),
            "--four-way rejects missing or non-wasm --target",
        )?;
    }
    Ok(())
}

/// Exercises `FuzzEngineScope::FourWay` toolchain resolution errors, zero-count rejection, and green 4-way execution.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected 4-way `fuzz-gen` outcomes.
#[test]
fn four_way_fuzz_gen_execution_covers_all_branches() -> OlangResult<()> {
    let root = Path::new("/repo");
    let wasip1 = TargetTriple::new("wasm32-wasip1")?;
    let s4 = FuzzEngineScope::FourWay {
        wasm_triple: wasip1.clone(),
    };
    let parsed = OlangTestCommand::parse(
        &args(&[
            "fuzz-gen",
            "--four-way",
            "--target",
            "wasm32-wasip1",
            "--seed",
            "1",
            "--count",
            "1",
            "--out-dir",
            "/fuzz4",
            "--wasi-sysroot",
            "/sr",
        ]),
        root,
    )?;

    let vfs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let http = StubArchiveFetcher::new();
    let env = ToolDiscoveryEnv {
        scratch_root: SandboxDirPath::new("/tmp")?,
        current_exe: PathBuf::from("/bin/olang-test"),
        search_dirs: vec![PathBuf::from("/bin")],
    };

    check(
        execute_olang_test(&parsed, &env, &vfs, &runner, &http).is_err(),
        "4-way missing ocaml toolchain fails",
    )?;
    vfs.write_bytes(Path::new("/bin/ocamlc.opt"), b"OC")?;
    vfs.write_bytes(Path::new("/bin/ocamlopt.opt"), b"OO")?;

    for (bin_to_add, msg) in [
        ("/bin/olang", "4-way missing olang fails"),
        ("/bin/wasmtime", "4-way missing wasmtime fails"),
        ("/bin/olang-bc", "4-way missing olang-bc fails"),
    ] {
        push_ok(&runner, b"5.5.2\n");
        push_ok(&runner, b"5.5.2\n");
        check(
            execute_olang_test(&parsed, &env, &vfs, &runner, &http).is_err(),
            msg,
        )?;
        vfs.write_bytes(Path::new(bin_to_add), b"BIN")?;
    }

    let zero_cmd = OlangTestCommand::FuzzGen {
        seed: DeterministicSeed::new(1),
        count: 0,
        out_dir: SandboxDirPath::new("/fuzz4")?,
        mode: OracleRunMode::CompareOlangVsNative,
        scope: s4,
        olang_bin: None,
        target_triple: Some(wasip1),
        wasmtime_bin: None,
        wasi_sysroot: None,
    };
    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    check(
        execute_olang_test(&zero_cmd, &env, &vfs, &runner, &http).is_err(),
        "4-way count == 0 fails",
    )?;

    push_ok(&runner, b"5.5.2\n");
    push_ok(&runner, b"5.5.2\n");
    for _ in 0..11 {
        push_ok(&runner, b"12\n");
    }
    let out = execute_olang_test(&parsed, &env, &vfs, &runner, &http)?;
    check(
        out.contains("fuzz-gen: 1/1 synthesized OCaml 5 programs verified"),
        "4-way fuzz-gen succeeds",
    )
}
