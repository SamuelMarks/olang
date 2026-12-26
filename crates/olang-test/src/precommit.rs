// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Parallel cached pre-commit lint, multi-language coverage, and `README.md` shield orchestration.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_quality::{
    coverage_audit::{audit_llvm_cov_summary_json, audit_python_cov_json},
    hygiene::{STAGED_WORKSPACE_MAX_RUST_LINES, audit_cargo_lock_bans},
    shell_cov::run_workspace_shell_coverage,
    shields::{format_basis_points, update_readme_test_shield},
    workspace_scan::{
        AuditCacheMode, DocShieldUpdatePolicy, FusedAuditConfig, FusedWorkspaceAuditReport,
        run_workspace_fused_audit,
    },
};
use olang_types::{modes::TimeoutMillis, paths::SandboxDirPath};

use crate::{ToolDiscoveryEnv, run_test_shield};

/// Sentinel file written into `<cov_target>/llvm-cov-target/` after a one-time workspace clean.
const LLVM_COV_LAYOUT_SENTINEL: &str = ".olang-cov-consolidated-v1";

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

/// Resolves the effective Cargo build and coverage target directory for pre-commit hooks.
///
/// Preserves explicit `--target-dir` and `CARGO_TARGET_DIR` overrides and uses `<repo_root>/target`
/// on CI and standard local checkouts, while automatically redirecting onto `<temp_root>/olang-precommit-target`
/// when `<repo_root>/target` is a symlink onto an external macOS `/Volumes/...` mount.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `explicit_target` - Optional CLI `--target-dir` override.
/// * `env_target` - Optional `CARGO_TARGET_DIR` environment variable value.
/// * `target_symlink_dest` - Destination path if `<repo_root>/target` is a symbolic link.
/// * `temp_root` - Host fast local temporary directory (`std::env::temp_dir()`).
///
/// # Returns
/// Effective target directory [`PathBuf`] for `clippy`, `rustdoc`, and `llvm-cov`.
#[must_use]
pub fn resolve_precommit_work_target_dir(
    repo_root: &Path,
    explicit_target: Option<&Path>,
    env_target: Option<&OsStr>,
    target_symlink_dest: Option<&Path>,
    temp_root: &Path,
) -> PathBuf {
    if let Some(dir) = explicit_target {
        return dir.to_path_buf();
    }
    if let Some(raw) = env_target
        && !raw.is_empty()
    {
        return PathBuf::from(raw);
    }
    if let Some(dest) = target_symlink_dest
        && dest.starts_with("/Volumes")
    {
        return temp_root.join("olang-precommit-target");
    }
    repo_root.join("target")
}

/// Queries host environment and `<repo_root>/target` symlink metadata to resolve the active pre-commit target directory.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `explicit_target` - Optional CLI `--target-dir` override.
///
/// # Returns
/// Resolved pre-commit target directory [`PathBuf`].
fn resolve_active_precommit_target(repo_root: &Path, explicit_target: Option<&Path>) -> PathBuf {
    let env_target = std::env::var_os("CARGO_TARGET_DIR");
    let link_dest = std::fs::read_link(repo_root.join("target")).ok();
    let temp_root = std::env::temp_dir();
    resolve_precommit_work_target_dir(
        repo_root,
        explicit_target,
        env_target.as_deref(),
        link_dest.as_deref(),
        &temp_root,
    )
}

/// Runs a `cargo` or linter command inside `repo_root` via `runner` and enforces a zero exit status.
///
/// # Arguments
/// * `cargo_bin` - Resolved executable path.
/// * `repo_root` - Workspace root working directory.
/// * `args` - Ordered CLI arguments.
/// * `env` - Environment variable map passed to the subprocess.
/// * `runner` - [`ProcessPort`] executing the subprocess.
///
/// # Errors
/// Returns [`OlangError`] if `repo_root` is empty, spawning fails, or the process exits non-zero.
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
        let stderr_text = out.stderr_utf8()?;
        let stdout_lossy = String::from_utf8_lossy(&out.raw_stdout);
        return Err(OlangError::ProcessNonZeroExit {
            binary: cargo_bin.to_path_buf(),
            exit_code: out.exit_code.raw_code(),
            stderr: format!("{stdout_lossy}{stderr_text}"),
        });
    }
    Ok(())
}

/// Checks whether `path` carries a `.profraw` or `.profdata` extension requiring rotation before `--no-clean`.
///
/// # Arguments
/// * `path` - Candidate file path inside `<cov_target>/llvm-cov-target`.
///
/// # Returns
/// `true` if `path` ends in `.profraw` or `.profdata`.
fn is_stale_prof_artifact(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext == "profraw" || ext == "profdata")
}

/// Removes stale `*.profraw` and `*.profdata` files beneath `llvm_cov_dir` before an incremental `--no-clean` run.
///
/// # Arguments
/// * `llvm_cov_dir` - `<cov_target>/llvm-cov-target` directory containing previous coverage runs.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if enumerating or removing stale profile artifacts fails.
fn purge_stale_prof_artifacts(llvm_cov_dir: &Path, fs: &dyn FsPort) -> OlangResult<()> {
    for entry in fs.list_files_recursive(llvm_cov_dir)? {
        if is_stale_prof_artifact(&entry) {
            fs.remove_file(&entry)?;
        }
    }
    Ok(())
}

/// Ensures `olang-rt` static archive exists (`libolang_rt.a` or `olang_rt.lib`), rotates stale profile
/// counters incrementally (or runs a one-time `llvm-cov clean` when uninitialized), and runs `llvm-cov`.
///
/// # Arguments
/// * `cargo_bin` - Resolved `cargo` / `cargo.exe` executable path.
/// * `repo_root` - Workspace root directory.
/// * `cov_target` - Resolved target directory.
/// * `summary_json` - Destination `llvm-cov-summary.json` path.
/// * `base_env` - Inherited host environment map.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError`] if creating `cov_target`, rotating profile artifacts, or running `cargo` fails.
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
    cov_env.insert(String::from("RUST_MIN_STACK"), String::from("16777216"));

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

    let llvm_cov_dir = cov_target.join("llvm-cov-target");
    let sentinel = llvm_cov_dir.join(LLVM_COV_LAYOUT_SENTINEL);
    if fs.exists(&sentinel) {
        purge_stale_prof_artifacts(&llvm_cov_dir, fs)?;
    } else {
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
        fs.create_dir_all(&llvm_cov_dir)?;
        fs.write_bytes(&sentinel, b"consolidated-v1\n")?;
    }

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

/// Runs optional host Python static (`mypy`, `ruff`) and `100.00%` branch-coverage checks when `pyproject.toml` exists.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `cov_target` - Target directory receiving `python-cov.json`.
/// * `base_env` - Host environment map passed to tool subprocesses.
/// * `io_ctx` - Tuple `(&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort)`.
///
/// # Errors
/// Returns [`OlangError`] if `mypy`, `ruff`, `pytest`/`coverage`, or `100.00%` Python coverage audit fails.
fn run_optional_python_pre_commit_gates(
    repo_root: &Path,
    cov_target: &Path,
    base_env: &BTreeMap<String, String>,
    io_ctx: (&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort),
) -> OlangResult<()> {
    let (env, fs, runner) = io_ctx;
    if !fs.exists(&repo_root.join("pyproject.toml")) {
        return Ok(());
    }
    if let Ok(mypy_bin) = env.resolve_binary("pre-commit-lint", "mypy", None, fs) {
        run_checked_cargo(
            &mypy_bin,
            repo_root,
            vec![
                OsString::from("--config-file"),
                OsString::from("pyproject.toml"),
            ],
            base_env.clone(),
            runner,
        )?;
    }
    if let Ok(ruff_bin) = env.resolve_binary("pre-commit-lint", "ruff", None, fs) {
        run_checked_cargo(
            &ruff_bin,
            repo_root,
            vec![
                OsString::from("check"),
                OsString::from("--config"),
                OsString::from("pyproject.toml"),
            ],
            base_env.clone(),
            runner,
        )?;
    }
    if let Ok(cov_bin) = env.resolve_binary("pre-commit-lint", "coverage", None, fs) {
        let py_json = cov_target.join("python-cov.json");
        run_checked_cargo(
            &cov_bin,
            repo_root,
            vec![
                OsString::from("run"),
                OsString::from("--rcfile=pyproject.toml"),
                OsString::from("-m"),
                OsString::from("pytest"),
                OsString::from("tests/test_olang_lit_support.py"),
            ],
            base_env.clone(),
            runner,
        )?;
        run_checked_cargo(
            &cov_bin,
            repo_root,
            vec![
                OsString::from("json"),
                OsString::from("--rcfile=pyproject.toml"),
                OsString::from("-o"),
                py_json.as_os_str().to_owned(),
            ],
            base_env.clone(),
            runner,
        )?;
        let _ = audit_python_cov_json(&py_json, fs)?;
    }
    Ok(())
}

/// Runs optional host Shell static (`shellcheck`, `shfmt`) and `100.00%` branch-coverage checks when `benchmarks/*.sh` exist.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `cov_target` - Target directory receiving `shell-cov-work/` and `shell-cov.json`.
/// * `base_env` - Host environment map passed to tool subprocesses.
/// * `io_ctx` - Tuple `(&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort)`.
///
/// # Errors
/// Returns [`OlangError`] if `shellcheck`, `shfmt`, or `100.00%` Shell branch coverage fails.
fn run_optional_shell_pre_commit_gates(
    repo_root: &Path,
    cov_target: &Path,
    base_env: &BTreeMap<String, String>,
    io_ctx: (&ToolDiscoveryEnv, &dyn FsPort, &dyn ProcessPort),
) -> OlangResult<()> {
    let (env, fs, runner) = io_ctx;
    if !fs.exists(&repo_root.join("benchmarks/run_benchmarks.sh")) {
        return Ok(());
    }
    if let Ok(sc_bin) = env.resolve_binary("pre-commit-lint", "shellcheck", None, fs) {
        run_checked_cargo(
            &sc_bin,
            repo_root,
            vec![
                OsString::from("--enable=all"),
                OsString::from("--severity=style"),
                OsString::from("benchmarks/run_benchmarks.sh"),
                OsString::from("benchmarks/test_run_benchmarks.sh"),
            ],
            base_env.clone(),
            runner,
        )?;
    }
    if let Ok(shfmt_bin) = env.resolve_binary("pre-commit-lint", "shfmt", None, fs) {
        run_checked_cargo(
            &shfmt_bin,
            repo_root,
            vec![
                OsString::from("-d"),
                OsString::from("-i"),
                OsString::from("4"),
                OsString::from("-bn"),
                OsString::from("-ci"),
                OsString::from("-sr"),
                OsString::from("benchmarks/run_benchmarks.sh"),
                OsString::from("benchmarks/test_run_benchmarks.sh"),
            ],
            base_env.clone(),
            runner,
        )?;
    }
    let sh_bin = Path::new("/bin/sh");
    if fs.exists(sh_bin) {
        let work_dir = cov_target.join("shell-cov-work");
        let out_json = cov_target.join("shell-cov.json");
        let _ = run_workspace_shell_coverage(repo_root, &work_dir, &out_json, sh_bin, fs, runner)?;
    }
    Ok(())
}

/// Runs Cargo (`clippy` + `rustdoc`), fused multithreaded cached `olang-quality` audit, Python gates, and Shell gates concurrently.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `cov_target` - Target directory used for Cargo artifacts, audit cache, and script coverage outputs.
/// * `shield_policy` - Whether to atomically update the `README.md` `% doc coverage` badge during the scan.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` and optional linters.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// [`FusedWorkspaceAuditReport`] summarizing verified file and cache-hit counts.
///
/// # Errors
/// Returns [`OlangError`] if any concurrent static, doc, hygiene, Python, or Shell gate fails.
fn execute_pre_commit_static_gates(
    repo_root: &Path,
    cov_target: &Path,
    shield_policy: DocShieldUpdatePolicy,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<FusedWorkspaceAuditReport> {
    let cargo_bin = env.resolve_binary_or_fallback("cargo", fs);
    let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
    merge_essential_host_env(&mut base_env);
    base_env.insert(
        String::from("CARGO_TARGET_DIR"),
        cov_target.to_string_lossy().into_owned(),
    );
    let audit_cfg = FusedAuditConfig {
        cache_mode: AuditCacheMode::Enabled,
        cache_path: Some(cov_target.join("olang-quality-audit-cache.json")),
        max_rust_lines: STAGED_WORKSPACE_MAX_RUST_LINES,
        doc_shield_policy: shield_policy,
    };

    let mut cargo_res: OlangResult<()> = Ok(());
    let mut py_res: OlangResult<()> = Ok(());
    let mut sh_res: OlangResult<()> = Ok(());

    let audit_res = std::thread::scope(|scope| {
        let base_env_ref = &base_env;
        let cargo_bin_ref = &cargo_bin;

        scope.spawn(|| {
            let clippy_out = run_checked_cargo(
                cargo_bin_ref,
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
                base_env_ref.clone(),
                runner,
            );
            cargo_res = clippy_out.and_then(|()| {
                let mut doc_env = base_env_ref.clone();
                doc_env.insert(String::from("RUSTDOCFLAGS"), String::from("-D warnings"));
                run_checked_cargo(
                    cargo_bin_ref,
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
                let doc_dir = cov_target.join("doc");
                if fs.exists(&doc_dir) {
                    fs.remove_dir_all(&doc_dir)?;
                }
                Ok(())
            });
        });

        scope.spawn(|| {
            py_res = run_optional_python_pre_commit_gates(
                repo_root,
                cov_target,
                base_env_ref,
                (env, fs, runner),
            );
        });

        scope.spawn(|| {
            sh_res = run_optional_shell_pre_commit_gates(
                repo_root,
                cov_target,
                base_env_ref,
                (env, fs, runner),
            );
        });

        run_workspace_fused_audit(repo_root, &audit_cfg, fs).and_then(|rep| {
            audit_cargo_lock_bans(&repo_root.join("Cargo.lock"), fs)?;
            Ok(rep)
        })
    });

    cargo_res?;
    py_res?;
    sh_res?;
    audit_res
}

/// Executes `pre-commit-lint` (`cargo clippy`, `cargo doc`, parallel cached `spdx`/`docs`/`hygiene`, Python/Shell gates).
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` / `cargo.exe` and optional host linters.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Summary message reporting verified file and cache-hit counts.
///
/// # Errors
/// Returns [`OlangError`] if `clippy`, `rustdoc`, Python/Shell linters, or any in-process workspace auditor fails.
pub fn execute_pre_commit_lint(
    repo_root: &Path,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cov_target = resolve_active_precommit_target(repo_root, None);
    let rep = execute_pre_commit_static_gates(
        repo_root,
        &cov_target,
        DocShieldUpdatePolicy::ReadOnly,
        env,
        fs,
        runner,
    )?;
    Ok(format!(
        "pre-commit-lint: clippy, rustdoc, spdx ({}), docs ({}), hygiene ({}), cache_hits ({}) verified\n",
        rep.spdx_verified_files, rep.doc_verified_files, rep.hygiene_verified_files, rep.cache_hits
    ))
}

/// Executes `pre-commit-all` (concurrent static/Python/Shell gates + doc-shield + 100% branch coverage + test-shield).
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `target_dir` - Optional explicit `--target-dir` override.
/// * `env` - [`ToolDiscoveryEnv`] used to resolve `cargo` and optional host linters.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Concatenated summary message reporting static audit counts, 100.00% coverage counts, and updated shields.
///
/// # Errors
/// Returns [`OlangError`] if any static audit, linter, test, coverage audit, or `README.md` shield update fails.
pub fn execute_pre_commit_all(
    repo_root: &Path,
    target_dir: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cov_target = resolve_active_precommit_target(repo_root, target_dir);
    let static_rep = execute_pre_commit_static_gates(
        repo_root,
        &cov_target,
        DocShieldUpdatePolicy::UpdateReadmeBadge,
        env,
        fs,
        runner,
    )?;
    let cov_msg = execute_pre_commit_coverage(repo_root, target_dir, env, fs, runner)?;
    let doc_pct = format_basis_points(static_rep.doc_metrics.percent_bps);
    Ok(format!(
        "pre-commit-all: static ok (spdx={}, docs={}, hygiene={}, cache_hits={}, doc_shield={doc_pct}); {cov_msg}",
        static_rep.spdx_verified_files,
        static_rep.doc_verified_files,
        static_rep.hygiene_verified_files,
        static_rep.cache_hits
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
pub fn execute_pre_commit_coverage(
    repo_root: &Path,
    target_dir: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cargo_bin = env.resolve_binary_or_fallback("cargo", fs);
    let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
    merge_essential_host_env(&mut base_env);

    let cov_target = resolve_active_precommit_target(repo_root, target_dir);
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
pub fn execute_pre_commit_test_shield(
    repo_root: &Path,
    target_dir: Option<&Path>,
    env: &ToolDiscoveryEnv,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let cov_target = resolve_active_precommit_target(repo_root, target_dir);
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
