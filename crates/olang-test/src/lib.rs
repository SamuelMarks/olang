// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unified Flang-style LIT, differential oracle, corpus, fuzzer, audit, and matrix library for `olang`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_corpus::{CorpusManifest, verify_staged_corpora};
use olang_driver as _;
use olang_error::{OlangError, OlangResult};
use olang_fuzz_gen::run_fuzz_batch;
use olang_lit_tools::{
    check_cmi::run_check_cmi,
    check_errors::run_check_errors,
    check_symbols::run_check_symbols,
    lit_config::{LitSitePaths, write_lit_site_cfg},
};
use olang_oracle::{OracleToolchain, run_diff_oracle};
use olang_ports::{fs::FsPort, http::HttpArchivePort, process::ProcessPort};
use olang_quality::{
    coverage_audit::audit_llvm_cov_summary_json,
    doc_audit::audit_workspace_docs,
    hygiene::audit_workspace_hygiene,
    shields::{format_basis_points, update_readme_doc_shield, update_readme_test_shield},
    spdx::audit_workspace_spdx,
};
use olang_types::{modes::ErrorCheckDriverMode, paths::SandboxDirPath};

/// Replicable `olang` vs. `ocamlopt.opt` benchmark runner and surgical Markdown table updater.
pub mod benchmark;
/// Strongly typed CLI command definitions and parser.
pub mod cli;
/// Compiler bring-up readiness matrix scanner and Markdown/JSON renderer.
pub mod matrix;

use benchmark::run_benchmark_suite;
use cli::{CorpusSubcommand, OlangTestCommand};
use matrix::compute_readiness_matrix;

/// Monotonic per-process counter guaranteeing disjoint temporary sandbox directories across threads.
static SANDBOX_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Deterministic environment descriptor used by `olang-test` to locate sibling and external tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDiscoveryEnv {
    /// Validated temporary root directory where per-test sandboxes are created.
    pub scratch_root: SandboxDirPath,
    /// Path to the running `olang-test` executable (used to locate sibling Cargo binaries).
    pub current_exe: PathBuf,
    /// Ordered candidate directories searched for external binaries (`FileCheck`, `ocamlc.opt`, `ocamlopt.opt`).
    pub search_dirs: Vec<PathBuf>,
}

impl ToolDiscoveryEnv {
    /// Allocates a unique per-invocation [`SandboxDirPath`] inside `scratch_root`.
    ///
    /// # Returns
    /// Disjoint [`SandboxDirPath`] combining OS PID and monotonic sequence index.
    #[must_use]
    pub fn next_ephemeral_sandbox(&self) -> SandboxDirPath {
        let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let prefix = format!("olang_sb_{}", std::process::id());
        self.scratch_root.join_indexed_subdir(&prefix, seq)
    }

    /// Resolves a binary path from an optional explicit override, sibling Cargo directory, or `search_dirs`.
    ///
    /// # Arguments
    /// * `tool` - Subcommand context for error reporting.
    /// * `bin_name` - Executable filename (e.g. `"FileCheck"` or `"ocamlopt.opt"`).
    /// * `explicit` - Optional user-supplied path override.
    /// * `fs` - [`FsPort`] used to verify file existence.
    ///
    /// # Returns
    /// Verified existing [`PathBuf`] to the requested executable.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if the binary cannot be found.
    pub fn resolve_binary(
        &self,
        tool: &'static str,
        bin_name: &str,
        explicit: Option<&Path>,
        fs: &dyn FsPort,
    ) -> OlangResult<PathBuf> {
        if let Some(override_path) = explicit {
            if fs.exists(override_path) {
                let resolved = if override_path.is_relative() {
                    std::env::current_dir()
                        .unwrap_or_default()
                        .join(override_path)
                } else {
                    override_path.to_path_buf()
                };
                return Ok(resolved);
            }
            return Err(OlangError::CliUsage {
                tool,
                message: format!(
                    "explicit '{bin_name}' binary not found at '{}'",
                    override_path.display()
                ),
            });
        }

        if let Some(sibling_dir) = self.current_exe.parent() {
            let sibling = sibling_dir.join(bin_name);
            if fs.exists(&sibling) {
                return Ok(sibling);
            }
        }

        for dir in &self.search_dirs {
            let candidate = dir.join(bin_name);
            if fs.exists(&candidate) {
                return Ok(candidate);
            }
        }

        Err(OlangError::CliUsage {
            tool,
            message: format!("unable to locate required executable '{bin_name}'"),
        })
    }

    /// Resolves and verifies the black-box OCaml 5.x [`OracleToolchain`] (`ocamlc.opt` + `ocamlopt.opt`).
    ///
    /// # Arguments
    /// * `tool` - Subcommand name for error reporting.
    /// * `olang_bin` - Optional `olang` native compiler path.
    /// * `fs` - [`FsPort`] implementation.
    /// * `runner` - [`ProcessPort`] used to verify matching OCaml `5.x` versions.
    ///
    /// # Returns
    /// Version-verified [`OracleToolchain`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `ocamlc.opt`/`ocamlopt.opt` are missing or fail `5.x` verification.
    pub fn resolve_oracle_toolchain(
        &self,
        tool: &'static str,
        olang_bin: Option<PathBuf>,
        fs: &dyn FsPort,
        runner: &dyn ProcessPort,
    ) -> OlangResult<OracleToolchain> {
        let ocamlc_bin = self.resolve_binary(tool, "ocamlc.opt", None, fs)?;
        let ocamlopt_bin = self.resolve_binary(tool, "ocamlopt.opt", None, fs)?;
        let tc = OracleToolchain {
            ocamlc_bin,
            ocamlopt_bin,
            olang_bin,
        };
        let _ = tc.verify_ocaml5(runner)?;
        Ok(tc)
    }
}

/// Executes a [`CorpusSubcommand`] (`fetch`, `verify`, or `clean`).
///
/// # Arguments
/// * `sub` - Parsed [`CorpusSubcommand`].
/// * `env` - [`ToolDiscoveryEnv`] supplying `current_exe`.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
/// * `http` - [`HttpArchivePort`] implementation.
///
/// # Returns
/// Human-readable status summary string.
///
/// # Errors
/// Returns [`OlangError`] on manifest parse, network, SHA-256, SPDX, or I/O failure.
fn execute_corpus_subcommand(
    sub: &CorpusSubcommand,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    http: &dyn HttpArchivePort,
) -> OlangResult<String> {
    match sub {
        CorpusSubcommand::Fetch {
            manifest_path,
            corpus_root,
            suite_filter,
        } => {
            let toml_text = fs.read_to_string(manifest_path)?;
            let manifest = CorpusManifest::parse_toml(manifest_path, &toml_text)?;
            let mut staged_count: usize = 0;
            for spec in &manifest.suites {
                if let Some(target) = suite_filter
                    && spec.name.as_str() != target
                {
                    continue;
                }
                let _ = spec
                    .fetch(http)?
                    .verify_sha256()?
                    .extract_and_verify_spdx(corpus_root, &manifest.allowed_spdx, fs, runner)?
                    .stage_lit_suite(corpus_root, &env.current_exe, fs)?;
                staged_count = staged_count.saturating_add(1);
            }
            if staged_count == 0 {
                return Err(OlangError::CliUsage {
                    tool: "corpus fetch",
                    message: String::from("no matching suite found in manifest"),
                });
            }
            Ok(format!(
                "corpus fetch: staged {staged_count} permissive suites
"
            ))
        }
        CorpusSubcommand::Verify {
            manifest_path,
            corpus_root,
            suite_filter,
        } => {
            let toml_text = fs.read_to_string(manifest_path)?;
            let manifest = CorpusManifest::parse_toml(manifest_path, &toml_text)?;
            let count = verify_staged_corpora(&manifest, corpus_root, suite_filter.as_deref(), fs)?;
            Ok(format!(
                "corpus verify: {count} suites verified
"
            ))
        }
        CorpusSubcommand::Clean { corpus_root } => {
            if fs.exists(corpus_root) {
                fs.remove_dir_all(corpus_root)?;
            }
            Ok(String::from(
                "corpus clean: removed target corpus directory
",
            ))
        }
    }
}

/// Resolves `olang`, `olang-fc1`, `olang-opt`, and `FileCheck` and writes `tests/lit.site.cfg.py`.
///
/// # Arguments
/// * `repo_root` - Repository root directory.
/// * `filecheck_bin` - Optional explicit `FileCheck` path override.
/// * `env` - [`ToolDiscoveryEnv`] supplying `current_exe` and search paths.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation message naming the written `lit.site.cfg.py` path.
///
/// # Errors
/// Returns [`OlangError`] if any required binary is missing or writing `lit.site.cfg.py` fails.
fn execute_configure_lit(
    repo_root: &Path,
    filecheck_bin: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    let olang = env.resolve_binary("configure-lit", "olang", None, fs)?;
    let fc1 = env.resolve_binary("configure-lit", "olang-fc1", None, fs)?;
    let opt = env.resolve_binary("configure-lit", "olang-opt", None, fs)?;
    let fc = env.resolve_binary("configure-lit", "FileCheck", filecheck_bin, fs)?;
    let paths = LitSitePaths {
        repo_root: repo_root.to_path_buf(),
        lit_exec_root: repo_root.join("target").join("lit"),
        olang_bin: olang,
        olang_fc1_bin: fc1,
        olang_opt_bin: opt,
        olang_test_bin: env.current_exe.clone(),
        filecheck_bin: fc,
    };
    let dest = repo_root.join("tests").join("lit.site.cfg.py");
    write_lit_site_cfg(&dest, &paths, fs)?;
    Ok(format!("configure-lit: wrote {}\n", dest.display()))
}

/// Runs `spdx-audit` and formats the output summary line.
///
/// # Arguments
/// * `repo_root` - Repository root directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting verified file count.
///
/// # Errors
/// Returns [`OlangError`] on any SPDX or `SPEC:` provenance violation.
fn run_spdx_audit(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let count = audit_workspace_spdx(repo_root, fs)?;
    Ok(format!("spdx-audit: {count} files verified\n"))
}

/// Runs `hygiene-audit` and formats the output summary line.
///
/// # Arguments
/// * `repo_root` - Repository root directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting verified Rust file count.
///
/// # Errors
/// Returns [`OlangError`] on any token or `Cargo.lock` violation.
fn run_hygiene_audit(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let count = audit_workspace_hygiene(repo_root, fs)?;
    Ok(format!(
        "hygiene-audit: {count} Rust files + Cargo.lock verified\n"
    ))
}

/// Runs `doc-audit` and formats the output summary line.
///
/// # Arguments
/// * `repo_root` - Repository root directory.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting verified file count.
///
/// # Errors
/// Returns [`OlangError`] on any missing documentation item.
fn run_doc_audit(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let count = audit_workspace_docs(repo_root, fs)?;
    Ok(format!(
        "doc-audit: {count} Rust/Python/IRDL/C/stdlib files verified at 100% doc coverage\n"
    ))
}

/// Runs `coverage-audit` and formats the output summary line.
///
/// # Arguments
/// * `summary_json` - Path to `llvm-cov` summary JSON export.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting verified function, line, and branch counts.
///
/// # Errors
/// Returns [`OlangError`] if coverage is below `100.00%` or JSON parsing fails.
fn run_coverage_audit(summary_json: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let report = audit_llvm_cov_summary_json(summary_json, fs)?;
    Ok(format!(
        "coverage-audit: 100.00% verified (functions={}, lines={}, branches={})\n",
        report.covered_functions, report.covered_lines, report.covered_branches
    ))
}

/// Runs `doc-shield` to add or update the `% doc coverage` badge in `README.md`.
///
/// # Arguments
/// * `repo_root` - Repository root directory containing `README.md`.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting the updated `% doc coverage` shield value.
///
/// # Errors
/// Returns [`OlangError`] if reading workspace files or updating `README.md` fails.
fn run_doc_shield(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let metrics = update_readme_doc_shield(repo_root, fs)?;
    let pct = format_basis_points(metrics.percent_bps);
    Ok(format!(
        "doc-shield: README.md doc coverage shield set to {pct} ({}/{} files)\n",
        metrics.compliant_files, metrics.total_files
    ))
}

/// Runs `test-shield` to add or update the `% test coverage` badge in `README.md`.
///
/// # Arguments
/// * `repo_root` - Repository root directory containing `README.md`.
/// * `summary_json` - Path to `llvm-cov` summary JSON export.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Confirmation line reporting the updated `% test coverage` shield value.
///
/// # Errors
/// Returns [`OlangError`] if reading `summary_json` or updating `README.md` fails.
fn run_test_shield(repo_root: &Path, summary_json: &Path, fs: &dyn FsPort) -> OlangResult<String> {
    let metrics = update_readme_test_shield(repo_root, summary_json, fs)?;
    let pct = format_basis_points(metrics.overall_bps);
    Ok(format!(
        "test-shield: README.md test coverage shield set to {pct}\n"
    ))
}

/// Executes any parsed [`OlangTestCommand`] over injected OS boundary ports.
///
/// # Arguments
/// * `cmd` - Validated [`OlangTestCommand`].
/// * `env` - [`ToolDiscoveryEnv`] describing search paths and scratch directory.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
/// * `http` - [`HttpArchivePort`] implementation.
///
/// # Returns
/// Standard output payload to print on command completion.
///
/// # Errors
/// Returns [`OlangError`] if any audit, LIT check, oracle run, corpus step, or fuzz batch fails.
pub fn execute_olang_test(
    cmd: &OlangTestCommand,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
    http: &dyn HttpArchivePort,
) -> OlangResult<String> {
    match cmd {
        OlangTestCommand::Version => Ok(format!("olang-test {}\n", env!("CARGO_PKG_VERSION"))),
        OlangTestCommand::SpdxAudit { repo_root } => run_spdx_audit(repo_root, fs),
        OlangTestCommand::HygieneAudit { repo_root } => run_hygiene_audit(repo_root, fs),
        OlangTestCommand::DocAudit { repo_root } => run_doc_audit(repo_root, fs),
        OlangTestCommand::CoverageAudit { summary_json } => run_coverage_audit(summary_json, fs),
        OlangTestCommand::DocShield { repo_root } => run_doc_shield(repo_root, fs),
        OlangTestCommand::TestShield {
            repo_root,
            summary_json,
        } => run_test_shield(repo_root, summary_json, fs),
        OlangTestCommand::ConfigureLit {
            repo_root,
            filecheck_bin,
        } => execute_configure_lit(repo_root, filecheck_bin.as_deref(), env, fs),
        OlangTestCommand::CheckErrors {
            mode,
            source_path,
            compiler_bin,
        } => {
            let default_bin = match mode {
                ErrorCheckDriverMode::OracleOcamlc => "ocamlc.opt",
                ErrorCheckDriverMode::OlangFc1 => "olang-fc1",
            };
            let resolved =
                env.resolve_binary("check-errors", default_bin, compiler_bin.as_deref(), fs)?;
            let sb = env.next_ephemeral_sandbox();
            run_check_errors(source_path, *mode, &resolved, &sb, fs, runner)?;
            Ok(String::from(
                "check-errors: ok
",
            ))
        }
        OlangTestCommand::CheckSymbols {
            source_path,
            fc1_bin,
        } => {
            let resolved =
                env.resolve_binary("check-symbols", "olang-fc1", fc1_bin.as_deref(), fs)?;
            run_check_symbols(source_path, &resolved, fs, runner)?;
            Ok(String::from(
                "check-symbols: ok
",
            ))
        }
        OlangTestCommand::CheckCmi {
            source_path,
            fc1_bin,
        } => {
            let resolved = env.resolve_binary("check-cmi", "olang-fc1", fc1_bin.as_deref(), fs)?;
            run_check_cmi(source_path, &resolved, fs, runner)?;
            Ok(String::from(
                "check-cmi: ok
",
            ))
        }
        OlangTestCommand::DiffOracle {
            mode,
            policy,
            source_path,
            olang_bin,
        } => {
            let tc = env.resolve_oracle_toolchain("diff-oracle", olang_bin.clone(), fs, runner)?;
            let sb = env.next_ephemeral_sandbox();
            let _ = run_diff_oracle(source_path, *mode, *policy, &tc, &sb, fs, runner)?;
            Ok(String::from(
                "diff-oracle: ok
",
            ))
        }
        OlangTestCommand::Corpus(sub) => execute_corpus_subcommand(sub, env, fs, runner, http),
        OlangTestCommand::FuzzGen {
            seed,
            count,
            out_dir,
            mode,
            olang_bin,
        } => {
            let tc = env.resolve_oracle_toolchain("fuzz-gen", olang_bin.clone(), fs, runner)?;
            let verified = run_fuzz_batch(*seed, *count, out_dir, *mode, &tc, fs, runner)?;
            Ok(format!(
                "fuzz-gen: {verified}/{count} synthesized OCaml 5 programs verified
"
            ))
        }
        OlangTestCommand::Matrix { repo_root, format } => {
            let report = compute_readiness_matrix(repo_root, fs)?;
            Ok(report.render(*format))
        }
        OlangTestCommand::Benchmark(args) => run_benchmark_suite(args, env, fs, runner),
    }
}
