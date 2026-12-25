// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! CLI parser, workspace audits, shields, `configure-lit`, and readiness matrix tests.

use std::path::{Path, PathBuf};

use olang_error::OlangResult;
use olang_ports::{
    fs::{FsPort, InMemoryFs},
    http::StubArchiveFetcher,
    process::RecordedProcessRunner,
};
use olang_test::{
    ToolDiscoveryEnv,
    cli::OlangTestCommand,
    execute_olang_test,
    matrix::{
        MatrixOutputFormat, ReadinessMatrixReport, SuiteReadinessRow, compute_readiness_matrix,
    },
};
use olang_types::paths::SandboxDirPath;

use crate::common::{args, clone_val, from_bool_check as check};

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
