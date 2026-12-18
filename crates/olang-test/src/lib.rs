// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Unified Flang-style LIT, differential oracle, corpus, fuzzer, audit, and matrix library for `olang`.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use olang_corpus::{CorpusManifest, verify_staged_corpora};
use olang_driver as _;
use olang_error::{OlangError, OlangResult};
use olang_fuzz_gen::{run_fuzz_batch, run_fuzz_batch_4way};
use olang_lit_tools::{
    check_cmi::run_check_cmi,
    check_errors::run_check_errors,
    check_symbols::run_check_symbols,
    lit_config::{LitSitePaths, write_lit_site_cfg},
};
use olang_oracle::{FourWayToolchain, OracleTargetMode, OracleToolchain, run_diff_oracle};
use olang_ports::{
    fs::FsPort,
    http::HttpArchivePort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_quality::{
    coverage_audit::audit_llvm_cov_summary_json,
    doc_audit::audit_workspace_docs,
    hygiene::audit_workspace_hygiene,
    shields::{format_basis_points, update_readme_doc_shield, update_readme_test_shield},
    spdx::audit_workspace_spdx,
};
use olang_types::{
    compiler::TargetTriple,
    modes::{
        ConcurrencyOutputPolicy, DeterministicSeed, ErrorCheckDriverMode, OracleRunMode,
        TimeoutMillis,
    },
    paths::{OcamlSourcePath, SandboxDirPath},
};

/// Replicable `olang` vs. `ocamlopt.opt` benchmark runner and surgical Markdown table updater.
pub mod benchmark;
/// Strongly typed CLI command definitions and parser.
pub mod cli;
/// Compiler bring-up readiness matrix scanner and Markdown/JSON renderer.
pub mod matrix;

use benchmark::run_benchmark_suite;
use cli::{CorpusSubcommand, FuzzEngineScope, OlangTestCommand};
use matrix::compute_readiness_matrix;

/// Monotonic per-process counter guaranteeing disjoint temporary sandbox directories across threads.
static SANDBOX_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Builds the ordered candidate executable filenames (`<bin_name>` and `<bin_name>.exe`) for lookup.
///
/// When `bin_name` already ends with `.exe` (case-insensitive), only `bin_name` is returned;
/// otherwise (including extensionless binaries like `"olang"` and `.opt` binaries like `"ocamlc.opt"`),
/// both `<bin_name>` and `<bin_name>.exe` are returned.
///
/// # Arguments
/// * `bin_name` - Logical executable filename requested by a caller.
///
/// # Returns
/// Ordered vector of candidate executable filenames to probe.
#[must_use]
pub fn candidate_binary_names(bin_name: &str) -> Vec<String> {
    let already_exe = Path::new(bin_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
    if already_exe {
        vec![bin_name.to_owned()]
    } else {
        vec![bin_name.to_owned(), format!("{bin_name}.exe")]
    }
}

/// Builds the ordered default binary search directory list from `PATH` and Windows `SystemRoot`.
///
/// Prioritizes all entries from `path_var` first (preserving `rustup` `~/.cargo/bin` and `opam`
/// switch precedence), followed by standard LLVM 23 Homebrew keg-only prefixes, `<SystemRoot>\System32`
/// when `system_root` is present, and `/usr/bin` for POSIX base utilities (`curl`, `tar`).
///
/// # Arguments
/// * `path_var` - Optional `PATH` environment variable value.
/// * `system_root` - Optional Windows `SystemRoot` environment variable value.
///
/// # Returns
/// Ordered vector of candidate tool directories.
#[must_use]
pub fn build_discovery_search_dirs(
    path_var: Option<&OsStr>,
    system_root: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut search_dirs = Vec::new();
    if let Some(raw_path) = path_var {
        search_dirs.extend(std::env::split_paths(raw_path));
    }
    search_dirs.extend([
        PathBuf::from("/opt/homebrew/opt/llvm@23/bin"),
        PathBuf::from("/opt/homebrew/opt/llvm/bin"),
        PathBuf::from("/opt/homebrew/bin"),
    ]);
    if let Some(sys_root) = system_root {
        search_dirs.push(Path::new(sys_root).join("System32"));
    }
    search_dirs.push(PathBuf::from("/usr/bin"));
    search_dirs
}

/// Appends `<WASMTIME_HOME>/bin`, `<HOME>/.wasmtime/bin`, and `<USERPROFILE>/.wasmtime/bin` to `search_dirs`.
///
/// Ensures `olang-test` discovers user-installed `wasmtime` binaries (`~/.wasmtime/bin/wasmtime`)
/// automatically even when `~/.wasmtime/bin` is absent from the default non-login `PATH`.
///
/// # Arguments
/// * `search_dirs` - Mutable binary discovery directory vector.
/// * `wasmtime_home` - Optional `WASMTIME_HOME` environment variable value.
/// * `home_dir` - Optional POSIX `HOME` environment variable value.
/// * `user_profile` - Optional Windows `USERPROFILE` environment variable value.
pub fn append_wasmtime_search_dirs(
    search_dirs: &mut Vec<PathBuf>,
    wasmtime_home: Option<&OsStr>,
    home_dir: Option<&OsStr>,
    user_profile: Option<&OsStr>,
) {
    if let Some(wt_home) = wasmtime_home
        && !wt_home.is_empty()
    {
        search_dirs.push(Path::new(wt_home).join("bin"));
    }
    if let Some(home) = home_dir
        && !home.is_empty()
    {
        search_dirs.push(Path::new(home).join(".wasmtime").join("bin"));
    }
    if let Some(profile) = user_profile
        && !profile.is_empty()
    {
        search_dirs.push(Path::new(profile).join(".wasmtime").join("bin"));
    }
}

/// Optional `WebAssembly` target parameters applied to an [`OracleToolchain`] via [`ToolDiscoveryEnv`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OracleWasmTargetSpec<'a> {
    /// Optional target triple (`wasm32-*` / `wasm64-*` activates [`OracleTargetMode::WasmWasi`]).
    pub target_triple: Option<&'a TargetTriple>,
    /// Optional explicit `Wasmtime` CLI binary path override.
    pub wasmtime_bin: Option<&'a Path>,
    /// Optional explicit `wasi-sdk` sysroot directory override.
    pub wasi_sysroot: Option<&'a Path>,
}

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
                let resolved = if override_path.has_root() {
                    override_path.to_path_buf()
                } else {
                    std::env::current_dir()
                        .unwrap_or_default()
                        .join(override_path)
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

        let candidates = candidate_binary_names(bin_name);
        if let Some(sibling_dir) = self.current_exe.parent() {
            for candidate_name in &candidates {
                let sibling = sibling_dir.join(candidate_name);
                if fs.exists(&sibling) {
                    return Ok(sibling);
                }
            }
        }

        for dir in &self.search_dirs {
            for candidate_name in &candidates {
                let candidate = dir.join(candidate_name);
                if fs.exists(&candidate) {
                    return Ok(candidate);
                }
            }
        }

        Err(OlangError::CliUsage {
            tool,
            message: format!("unable to locate required executable '{bin_name}'"),
        })
    }

    /// Resolves `bin_name` (or `<bin_name>.exe`) via [`Self::resolve_binary`], falling back to `bin_name`.
    ///
    /// # Arguments
    /// * `bin_name` - Executable filename to probe (e.g. `"curl"` or `"cargo"`).
    /// * `fs` - [`FsPort`] used to verify file existence.
    ///
    /// # Returns
    /// Discovered existing [`PathBuf`], or `PathBuf::from(bin_name)` when not found in `fs`.
    #[must_use]
    pub fn resolve_binary_or_fallback(&self, bin_name: &str, fs: &dyn FsPort) -> PathBuf {
        self.resolve_binary("olang-test", bin_name, None, fs)
            .unwrap_or_else(|_| PathBuf::from(bin_name))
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
        let resolved_olang =
            olang_bin.or_else(|| self.resolve_binary(tool, "olang", None, fs).ok());
        let tc = OracleToolchain::new(ocamlc_bin, ocamlopt_bin, resolved_olang);
        let _ = tc.verify_ocaml5(runner)?;
        Ok(tc)
    }

    /// Configures [`OracleTargetMode::WasmWasi`] on `toolchain` when `wasm_spec.target_triple` is a `WebAssembly` triple.
    ///
    /// # Arguments
    /// * `tool` - Subcommand name (`"diff-oracle"` or `"fuzz-gen"`) for error reporting.
    /// * `toolchain` - Base version-verified [`OracleToolchain`].
    /// * `wasm_spec` - Optional `WebAssembly` target triple, `wasmtime` override, and `wasi-sysroot`.
    /// * `fs` - [`FsPort`] used to resolve `wasmtime`.
    ///
    /// # Returns
    /// [`OracleToolchain`] configured with [`OracleTargetMode::WasmWasi`] for `WebAssembly` triples, or unchanged otherwise.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `wasm_spec.target_triple` is `WebAssembly` and `wasmtime` cannot be found.
    pub fn configure_oracle_wasm_target(
        &self,
        tool: &'static str,
        toolchain: OracleToolchain,
        wasm_spec: OracleWasmTargetSpec<'_>,
        fs: &dyn FsPort,
    ) -> OlangResult<OracleToolchain> {
        if let Some(triple) = wasm_spec.target_triple
            && triple.is_wasm()
        {
            let resolved_wt = self.resolve_binary(tool, "wasmtime", wasm_spec.wasmtime_bin, fs)?;
            let target_mode = OracleTargetMode::wasm_wasi(
                triple.clone(),
                resolved_wt,
                wasm_spec.wasi_sysroot.map(Path::to_path_buf),
            );
            return Ok(toolchain.with_target_mode(target_mode));
        }
        Ok(toolchain)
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

/// Resolves the Cargo target directory used by `pre-commit-coverage` and `pre-commit-test-shield`.
///
/// Prefers an explicit `--target-dir` override, then a non-empty `CARGO_TARGET_DIR` environment
/// variable, and finally falls back to `<repo_root>/target`.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `explicit_target` - Optional CLI `--target-dir` override.
/// * `env_target` - Optional `CARGO_TARGET_DIR` environment variable value.
///
/// # Returns
/// Resolved target directory [`PathBuf`].
#[must_use]
pub fn resolve_coverage_target_dir(
    repo_root: &Path,
    explicit_target: Option<&Path>,
    env_target: Option<&OsStr>,
) -> PathBuf {
    if let Some(dir) = explicit_target {
        return dir.to_path_buf();
    }
    if let Some(raw) = env_target
        && !raw.is_empty()
    {
        return PathBuf::from(raw);
    }
    repo_root.join("target")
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

/// Runs a `cargo` command inside `repo_root` via `runner` and enforces a zero exit status.
///
/// # Arguments
/// * `cargo_bin` - Resolved `cargo` / `cargo.exe` executable path.
/// * `repo_root` - Workspace root working directory.
/// * `args` - Ordered `cargo` CLI arguments.
/// * `env` - Environment variable map passed to `cargo`.
/// * `runner` - [`ProcessPort`] executing the subprocess.
///
/// # Errors
/// Returns [`OlangError`] if `repo_root` is empty, spawning fails, or `cargo` exits non-zero.
fn run_checked_cargo(
    cargo_bin: &Path,
    repo_root: &Path,
    args: Vec<OsString>,
    env: BTreeMap<String, String>,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let timeout =
        TimeoutMillis::new(1_800_000).unwrap_or(TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS);
    let spec = CommandSpec {
        binary: cargo_bin.to_path_buf(),
        args,
        working_dir: Some(SandboxDirPath::new(repo_root)?),
        env,
        timeout,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: cargo_bin.to_path_buf(),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    Ok(())
}

/// Ensures `olang-rt` static archive exists (`libolang_rt.a` or `olang_rt.lib`) and runs `llvm-cov`.
///
/// # Arguments
/// * `cargo_bin` - Resolved `cargo` / `cargo.exe` executable path.
/// * `repo_root` - Workspace root directory.
/// * `cov_target` - Resolved target directory (`CARGO_TARGET_DIR` or `<repo_root>/target`).
/// * `summary_json` - Destination `llvm-cov-summary.json` path.
/// * `base_env` - Inherited host environment map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if creating `cov_target` or running `cargo` fails.
fn generate_llvm_cov_summary(
    cargo_bin: &Path,
    repo_root: &Path,
    cov_target: &Path,
    summary_json: &Path,
    base_env: &BTreeMap<String, String>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    fs.create_dir_all(cov_target)?;
    let mut cov_env = base_env.clone();
    cov_env.insert(
        String::from("CARGO_TARGET_DIR"),
        cov_target.to_string_lossy().into_owned(),
    );

    let debug_dir = cov_target.join("debug");
    let has_rt =
        fs.exists(&debug_dir.join("libolang_rt.a")) || fs.exists(&debug_dir.join("olang_rt.lib"));
    if !has_rt {
        run_checked_cargo(
            cargo_bin,
            repo_root,
            vec![
                OsString::from("build"),
                OsString::from("-p"),
                OsString::from("olang-rt"),
                OsString::from("--quiet"),
            ],
            cov_env.clone(),
            runner,
        )?;
    }

    run_checked_cargo(
        cargo_bin,
        repo_root,
        vec![
            OsString::from("+nightly"),
            OsString::from("llvm-cov"),
            OsString::from("clean"),
            OsString::from("--workspace"),
        ],
        cov_env.clone(),
        runner,
    )?;

    run_checked_cargo(
        cargo_bin,
        repo_root,
        vec![
            OsString::from("+nightly"),
            OsString::from("llvm-cov"),
            OsString::from("--no-clean"),
            OsString::from("--workspace"),
            OsString::from("--all-targets"),
            OsString::from("--branch"),
            OsString::from("--quiet"),
            OsString::from("--json"),
            OsString::from("--summary-only"),
            OsString::from("--output-path"),
            summary_json.as_os_str().to_owned(),
        ],
        cov_env,
        runner,
    )
}

/// Executes `pre-commit-lint` (`cargo clippy`, `cargo doc`, `spdx-audit`, `doc-audit`, `hygiene-audit`).
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` / `cargo.exe`.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Summary message reporting verified file counts.
///
/// # Errors
/// Returns [`OlangError`] if `clippy`, `rustdoc`, or any in-process workspace auditor fails.
fn execute_pre_commit_lint(
    repo_root: &Path,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cargo_bin = env.resolve_binary_or_fallback("cargo", fs);
    let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
    merge_essential_host_env(&mut base_env);

    run_checked_cargo(
        &cargo_bin,
        repo_root,
        vec![
            OsString::from("clippy"),
            OsString::from("--workspace"),
            OsString::from("--all-targets"),
            OsString::from("--quiet"),
            OsString::from("--"),
            OsString::from("-D"),
            OsString::from("warnings"),
        ],
        base_env.clone(),
        runner,
    )?;

    let mut doc_env = base_env;
    doc_env.insert(String::from("RUSTDOCFLAGS"), String::from("-D warnings"));
    run_checked_cargo(
        &cargo_bin,
        repo_root,
        vec![
            OsString::from("doc"),
            OsString::from("--workspace"),
            OsString::from("--no-deps"),
            OsString::from("--document-private-items"),
            OsString::from("--quiet"),
        ],
        doc_env,
        runner,
    )?;

    let spdx_count = audit_workspace_spdx(repo_root, fs)?;
    let doc_count = audit_workspace_docs(repo_root, fs)?;
    let hygiene_count = audit_workspace_hygiene(repo_root, fs)?;
    Ok(format!(
        "pre-commit-lint: clippy, rustdoc, spdx ({spdx_count}), docs ({doc_count}), hygiene ({hygiene_count}) verified\n"
    ))
}

/// Executes `pre-commit-coverage` (incremental `llvm-cov`, 100% coverage audit, and `test-shield`).
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `target_dir` - Optional explicit `--target-dir` override.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` / `cargo.exe`.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Summary message reporting verified function, line, and branch counts and updated `README.md` shield.
///
/// # Errors
/// Returns [`OlangError`] if `llvm-cov` test execution, 100% coverage audit, or `README.md` update fails.
fn execute_pre_commit_coverage(
    repo_root: &Path,
    target_dir: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cargo_bin = env.resolve_binary_or_fallback("cargo", fs);
    let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
    merge_essential_host_env(&mut base_env);

    let env_target = std::env::var_os("CARGO_TARGET_DIR");
    let cov_target = resolve_coverage_target_dir(repo_root, target_dir, env_target.as_deref());
    let summary_json = cov_target.join("llvm-cov-summary.json");

    generate_llvm_cov_summary(
        &cargo_bin,
        repo_root,
        &cov_target,
        &summary_json,
        &base_env,
        fs,
        runner,
    )?;
    let report = audit_llvm_cov_summary_json(&summary_json, fs)?;
    let shield = update_readme_test_shield(repo_root, &summary_json, fs)?;
    let pct = format_basis_points(shield.overall_bps);
    Ok(format!(
        "pre-commit-coverage: 100.00% verified (functions={}, lines={}, branches={}, shield={pct})\n",
        report.covered_functions, report.covered_lines, report.covered_branches
    ))
}

/// Executes `pre-commit-test-shield`, generating `llvm-cov-summary.json` if absent before updating `README.md`.
///
/// # Arguments
/// * `repo_root` - Workspace root directory containing `README.md`.
/// * `target_dir` - Optional explicit `--target-dir` override.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` / `cargo.exe`.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Summary message reporting the updated `% test coverage` shield value.
///
/// # Errors
/// Returns [`OlangError`] if generating/reading `llvm-cov-summary.json` or updating `README.md` fails.
fn execute_pre_commit_test_shield(
    repo_root: &Path,
    target_dir: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let env_target = std::env::var_os("CARGO_TARGET_DIR");
    let cov_target = resolve_coverage_target_dir(repo_root, target_dir, env_target.as_deref());
    let summary_json = cov_target.join("llvm-cov-summary.json");
    if !fs.exists(&summary_json) {
        let cargo_bin = env.resolve_binary_or_fallback("cargo", fs);
        let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
        merge_essential_host_env(&mut base_env);
        generate_llvm_cov_summary(
            &cargo_bin,
            repo_root,
            &cov_target,
            &summary_json,
            &base_env,
            fs,
            runner,
        )?;
    }
    run_test_shield(repo_root, &summary_json, fs)
}

/// Executes `CheckErrors` against resolved `ocamlc.opt` or `olang-fc1`.
///
/// # Arguments
/// * `mode` - Selected [`ErrorCheckDriverMode`].
/// * `source_path` - Path to `.ml` or `.mli` semantic test file.
/// * `compiler_bin` - Optional compiler path override.
/// * `env` - [`ToolDiscoveryEnv`] supplying tool paths and ephemeral sandbox.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// `"check-errors: ok\n"` confirmation string.
///
/// # Errors
/// Returns [`OlangError`] if binary discovery or error verification fails.
fn execute_check_errors_cmd(
    mode: ErrorCheckDriverMode,
    source_path: &Path,
    compiler_bin: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let default_bin = match mode {
        ErrorCheckDriverMode::OracleOcamlc => "ocamlc.opt",
        ErrorCheckDriverMode::OlangFc1 => "olang-fc1",
    };
    let resolved = env.resolve_binary("check-errors", default_bin, compiler_bin, fs)?;
    let sb = env.next_ephemeral_sandbox();
    run_check_errors(source_path, mode, &resolved, &sb, fs, runner)?;
    Ok(String::from("check-errors: ok\n"))
}

/// Resolves a version-checked [`OracleToolchain`] and applies optional `WebAssembly` target settings.
///
/// # Arguments
/// * `tool` - Subcommand name (`"diff-oracle"` or `"fuzz-gen"`).
/// * `olang_bin` - Optional explicit `--olang-bin` path.
/// * `wasm_spec` - Optional `WebAssembly` target triple, `wasmtime`, and `wasi-sysroot`.
/// * `env` - [`ToolDiscoveryEnv`] supplying tool discovery paths.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Configured [`OracleToolchain`].
///
/// # Errors
/// Returns [`OlangError`] if `ocamlc.opt`, `ocamlopt.opt`, or required `wasmtime` discovery fails.
fn resolve_configured_oracle_toolchain(
    tool: &'static str,
    olang_bin: Option<PathBuf>,
    wasm_spec: OracleWasmTargetSpec<'_>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<OracleToolchain> {
    let base_tc = env.resolve_oracle_toolchain(tool, olang_bin, fs, runner)?;
    env.configure_oracle_wasm_target(tool, base_tc, wasm_spec, fs)
}

/// Executes [`OlangTestCommand::DiffOracle`] across host-native or `WebAssembly` targets.
///
/// # Arguments
/// * `mode` - [`OracleRunMode`] (`calibrate` or `compare`).
/// * `policy` - [`ConcurrencyOutputPolicy`] governing stdout comparison.
/// * `source_path` - Validated `.ml` source path.
/// * `olang_bin` - Optional explicit `--olang-bin` path.
/// * `wasm_spec` - Optional `WebAssembly` target triple, `wasmtime`, and `wasi-sysroot`.
/// * `env` - [`ToolDiscoveryEnv`] supplying tool paths and scratch sandboxes.
/// * `ports` - `(fs, runner)` boundary ports.
///
/// # Returns
/// `"diff-oracle: ok\n"` confirmation string.
///
/// # Errors
/// Returns [`OlangError`] on toolchain resolution or differential oracle mismatch.
fn execute_diff_oracle_cmd(
    mode: OracleRunMode,
    policy: ConcurrencyOutputPolicy,
    source_path: &OcamlSourcePath,
    olang_bin: Option<PathBuf>,
    wasm_spec: OracleWasmTargetSpec<'_>,
    env: &ToolDiscoveryEnv,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<String> {
    let (fs, runner) = ports;
    let tc =
        resolve_configured_oracle_toolchain("diff-oracle", olang_bin, wasm_spec, env, fs, runner)?;
    let sb = env.next_ephemeral_sandbox();
    let _ = run_diff_oracle(source_path, mode, policy, &tc, &sb, fs, runner)?;
    Ok(String::from("diff-oracle: ok\n"))
}

/// Resolves a version-checked [`FourWayToolchain`] (`ocamlopt.opt`, `olang`, `wasmtime`, and `olang-bc`).
///
/// # Arguments
/// * `wasm_triple` - Validated `WebAssembly` [`TargetTriple`] for the WASI leg.
/// * `olang_bin` - Optional explicit `--olang-bin` override.
/// * `wasm_spec` - Optional `wasmtime` and `wasi-sysroot` overrides.
/// * `io_ctx` - `(env, fs, runner)` tool discovery and OS boundary ports.
///
/// # Returns
/// Configured [`FourWayToolchain`].
///
/// # Errors
/// Returns [`OlangError`] if `ocamlopt.opt`, `olang`, `wasmtime`, or `olang-bc` discovery fails.
fn resolve_four_way_fuzz_toolchain(
    wasm_triple: TargetTriple,
    olang_bin: Option<&Path>,
    wasm_spec: OracleWasmTargetSpec<'_>,
    io_ctx: (&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort),
) -> OlangResult<FourWayToolchain> {
    let (env, fs, runner) = io_ctx;
    let base_tc = env.resolve_oracle_toolchain("fuzz-gen", None, fs, runner)?;
    let olang = env.resolve_binary("fuzz-gen", "olang", olang_bin, fs)?;
    let wt = env.resolve_binary("fuzz-gen", "wasmtime", wasm_spec.wasmtime_bin, fs)?;
    let bc = env.resolve_binary("fuzz-gen", "olang-bc", None, fs)?;
    Ok(
        FourWayToolchain::new(base_tc.ocamlopt_bin, olang, wasm_triple, wt, bc.clone(), bc)
            .with_wasi_sysroot(wasm_spec.wasi_sysroot.map(Path::to_path_buf)),
    )
}

/// Executes [`OlangTestCommand::FuzzGen`] across two-way or four-way (`--four-way`) differential engines.
///
/// # Arguments
/// * `seed` - Starting [`DeterministicSeed`].
/// * `count` - Number of synthesized OCaml 5 programs.
/// * `out_dir` - Output [`SandboxDirPath`] for synthesized `.ml` programs.
/// * `mode_and_scope` - Pair ([`OracleRunMode`], [`FuzzEngineScope`]).
/// * `olang_bin` - Optional explicit `--olang-bin` path.
/// * `wasm_spec` - Optional `WebAssembly` target triple, `wasmtime`, and `wasi-sysroot`.
/// * `io_ctx` - `(env, fs, runner)` tool discovery and OS boundary ports.
///
/// # Returns
/// Formatted `"fuzz-gen: <verified>/<count> ..."` summary line.
///
/// # Errors
/// Returns [`OlangError`] on toolchain resolution, synthesis, or differential oracle failure.
fn execute_fuzz_gen_cmd(
    seed: DeterministicSeed,
    count: usize,
    out_dir: &SandboxDirPath,
    mode_and_scope: (OracleRunMode, &FuzzEngineScope),
    olang_bin: Option<PathBuf>,
    wasm_spec: OracleWasmTargetSpec<'_>,
    io_ctx: (&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort),
) -> OlangResult<String> {
    let (env, fs, runner) = io_ctx;
    let (mode, scope) = mode_and_scope;
    let verified = match scope {
        FuzzEngineScope::TwoWay => {
            let tc = resolve_configured_oracle_toolchain(
                "fuzz-gen", olang_bin, wasm_spec, env, fs, runner,
            )?;
            run_fuzz_batch(seed, count, out_dir, mode, &tc, fs, runner)?
        }
        FuzzEngineScope::FourWay { wasm_triple } => {
            let tc4 = resolve_four_way_fuzz_toolchain(
                wasm_triple.clone(),
                olang_bin.as_deref(),
                wasm_spec,
                (env, fs, runner),
            )?;
            run_fuzz_batch_4way(seed, count, out_dir, &tc4, fs, runner)?
        }
    };
    Ok(format!(
        "fuzz-gen: {verified}/{count} synthesized OCaml 5 programs verified\n"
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
        OlangTestCommand::PreCommitLint { repo_root } => {
            execute_pre_commit_lint(repo_root, env, fs, runner)
        }
        OlangTestCommand::PreCommitCoverage {
            repo_root,
            target_dir,
        } => execute_pre_commit_coverage(repo_root, target_dir.as_deref(), env, fs, runner),
        OlangTestCommand::PreCommitTestShield {
            repo_root,
            target_dir,
        } => execute_pre_commit_test_shield(repo_root, target_dir.as_deref(), env, fs, runner),
        OlangTestCommand::ConfigureLit {
            repo_root,
            filecheck_bin,
        } => execute_configure_lit(repo_root, filecheck_bin.as_deref(), env, fs),
        OlangTestCommand::CheckErrors {
            mode,
            source_path,
            compiler_bin,
        } => execute_check_errors_cmd(*mode, source_path, compiler_bin.as_deref(), env, fs, runner),
        OlangTestCommand::CheckSymbols {
            source_path,
            fc1_bin,
        } => {
            let resolved =
                env.resolve_binary("check-symbols", "olang-fc1", fc1_bin.as_deref(), fs)?;
            run_check_symbols(source_path, &resolved, fs, runner)?;
            Ok(String::from("check-symbols: ok\n"))
        }
        OlangTestCommand::CheckCmi {
            source_path,
            fc1_bin,
        } => {
            let resolved = env.resolve_binary("check-cmi", "olang-fc1", fc1_bin.as_deref(), fs)?;
            run_check_cmi(source_path, &resolved, fs, runner)?;
            Ok(String::from("check-cmi: ok\n"))
        }
        OlangTestCommand::DiffOracle {
            mode,
            policy,
            source_path,
            olang_bin,
            target_triple,
            wasmtime_bin,
            wasi_sysroot,
        } => execute_diff_oracle_cmd(
            *mode,
            *policy,
            source_path,
            olang_bin.clone(),
            OracleWasmTargetSpec {
                target_triple: target_triple.as_ref(),
                wasmtime_bin: wasmtime_bin.as_deref(),
                wasi_sysroot: wasi_sysroot.as_deref(),
            },
            env,
            (fs, runner),
        ),
        OlangTestCommand::Corpus(sub) => execute_corpus_subcommand(sub, env, fs, runner, http),
        OlangTestCommand::FuzzGen {
            seed,
            count,
            out_dir,
            mode,
            scope,
            olang_bin,
            target_triple,
            wasmtime_bin,
            wasi_sysroot,
        } => execute_fuzz_gen_cmd(
            *seed,
            *count,
            out_dir,
            (*mode, scope),
            olang_bin.clone(),
            OracleWasmTargetSpec {
                target_triple: target_triple.as_ref(),
                wasmtime_bin: wasmtime_bin.as_deref(),
                wasi_sysroot: wasi_sysroot.as_deref(),
            },
            (env, fs, runner),
        ),
        OlangTestCommand::Matrix { repo_root, format } => {
            let report = compute_readiness_matrix(repo_root, fs)?;
            Ok(report.render(*format))
        }
        OlangTestCommand::Benchmark(args) => run_benchmark_suite(args, env, fs, runner),
    }
}
