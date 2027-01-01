// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-language (`*.rs`, `*.py`, `*.sh`) code hygiene, `<= 2,000`-line file cap, and `Cargo.lock` crate ban auditors.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use serde::Deserialize;

/// Python (`*.py`) type-annotation, unified `OlangLitError`, and banned-pragma hygiene auditor.
pub mod python_hygiene;
/// Rust (`*.rs`) token-stream `unwrap`/`panic!`/`Box<dyn>`/weak-`Result`/unified-`OlangError` hygiene auditor.
pub mod rust_hygiene;
/// POSIX `/bin/sh` (`*.sh`) `set -eu`, quoting, `CDPATH`, and unified `die_olang_error` hygiene auditor.
pub mod shell_hygiene;
/// GitHub Actions workflow (`.github/workflows/*.{yml,yaml}`) Windows `env:` and `wasm-opt` hygiene auditor.
pub mod workflow_hygiene;

pub use python_hygiene::audit_python_hygiene;
pub use rust_hygiene::{RustHygieneMode, audit_rust_hygiene, audit_rust_hygiene_with_mode};
pub use shell_hygiene::audit_shell_hygiene;
pub use workflow_hygiene::{audit_github_workflow_hygiene, is_github_workflow_rel_path};

/// Hard maximum line count per tracked `*.rs`, `*.py`, and `*.sh` file (`2,000` lines).
pub const MAX_SOURCE_FILE_LINES: usize = 2_000;

/// Hard target maximum line count per tracked `*.rs`, `*.py`, and `*.sh` file (`2,000` lines).
pub const TARGET_MAX_FILE_LINES: usize = MAX_SOURCE_FILE_LINES;

/// Permanently locked Wave 07 workspace ceiling (`2,000` lines) for `.rs` files.
pub const STAGED_WORKSPACE_MAX_RUST_LINES: usize = MAX_SOURCE_FILE_LINES;

/// Dynamic error crates banned globally across the entire dependency graph.
const GLOBALLY_BANNED_CRATES: [&str; 6] =
    ["anyhow", "eyre", "color-eyre", "snafu", "failure", "miette"];

/// Macro/utility crates banned as direct dependencies of any first-party `olang-*` crate.
const FIRST_PARTY_BANNED_DEPS: [&str; 8] = [
    "anyhow",
    "eyre",
    "color-eyre",
    "thiserror",
    "snafu",
    "failure",
    "miette",
    "lazy_static",
];

/// Minimal representation of `Cargo.lock` used to audit workspace and transitive dependencies.
#[derive(Debug, Deserialize)]
struct CargoLockfile {
    /// Locked package entries.
    #[serde(default)]
    package: Vec<LockedPackage>,
}

/// Single `[[package]]` entry in `Cargo.lock`.
#[derive(Debug, Deserialize)]
struct LockedPackage {
    /// Crate name.
    name: String,
    /// Direct dependency entries (`"<crate>"` or `"<crate> <version>"`).
    #[serde(default)]
    dependencies: Vec<String>,
}

/// Enforces that `source` does not exceed `max_lines` physical lines.
///
/// # Arguments
/// * `path` - Audited source file path (`*.rs`, `*.py`, or `*.sh`).
/// * `source` - UTF-8 source contents.
/// * `max_lines` - Maximum allowed line count (`2,000` target).
///
/// # Errors
/// Returns [`OlangError::FileLineLimitExceeded`] when `source.lines().count() > max_lines`.
pub fn audit_file_line_limit(path: &Path, source: &str, max_lines: usize) -> OlangResult<()> {
    let line_count = source.lines().count();
    if line_count > max_lines {
        return Err(OlangError::FileLineLimitExceeded {
            file: path.to_path_buf(),
            line_count,
            max_lines,
        });
    }
    Ok(())
}

/// Verifies that `Cargo.lock` contains none of the banned error/macro crates (`anyhow`, `thiserror`, etc.).
///
/// # Arguments
/// * `cargo_lock_path` - Path to `Cargo.lock`.
/// * `fs` - [`FsPort`] used to read `Cargo.lock`.
///
/// # Errors
/// Returns [`OlangError::ManifestParse`] on invalid TOML or [`OlangError::CodeHygieneViolation`] if a banned crate is locked.
pub fn audit_cargo_lock_bans(cargo_lock_path: &Path, fs: &dyn FsPort) -> OlangResult<()> {
    let content = fs.read_to_string(cargo_lock_path)?;
    let parsed: CargoLockfile =
        toml::from_str(&content).map_err(|err| OlangError::ManifestParse {
            path: cargo_lock_path.to_path_buf(),
            message: err.to_string(),
        })?;
    for pkg in &parsed.package {
        if GLOBALLY_BANNED_CRATES.contains(&pkg.name.as_str()) {
            return Err(OlangError::CodeHygieneViolation {
                file: cargo_lock_path.to_path_buf(),
                line: 1,
                construct: format!(
                    "banned dependency crate '{}' present in Cargo.lock",
                    pkg.name
                ),
            });
        }
        if pkg.name.starts_with("olang-") {
            for dep_entry in &pkg.dependencies {
                let dep_name = dep_entry.split_whitespace().next().unwrap_or(dep_entry);
                if FIRST_PARTY_BANNED_DEPS.contains(&dep_name) {
                    return Err(OlangError::CodeHygieneViolation {
                        file: cargo_lock_path.to_path_buf(),
                        line: 1,
                        construct: format!(
                            "first-party crate '{}' depends on banned crate '{dep_name}'",
                            pkg.name
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Audits pre-loaded UTF-8 `source` for language hygiene and line-count limits when `rel_str` is `.rs`, `.py`, `.sh`, or a GitHub Actions workflow.
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
/// * `full_path` - Full path for diagnostic messages.
/// * `source` - UTF-8 source text.
/// * `max_rust_lines` - Maximum allowed line count for `.rs` files (`.py` and `.sh` always enforce [`TARGET_MAX_FILE_LINES`]).
///
/// # Returns
/// `Some(Ok(()))` or `Some(Err(...))` if `rel_str` is `.rs`, `.py`, `.sh`, or `.github/workflows/*.{yml,yaml}`; `None` for other file types.
///
/// # Errors
/// When `Some(Err(..))` is returned, the inner error is an [`OlangError`] hygiene or line-limit violation.
#[must_use]
pub fn audit_single_repo_file_hygiene_str(
    rel_str: &str,
    full_path: &Path,
    source: &str,
    max_rust_lines: usize,
) -> Option<OlangResult<()>> {
    if crate::has_ascii_ext(rel_str, "rs") {
        Some(
            audit_file_line_limit(full_path, source, max_rust_lines)
                .and_then(|()| audit_rust_hygiene(full_path, source)),
        )
    } else if crate::has_ascii_ext(rel_str, "py") {
        Some(
            audit_file_line_limit(full_path, source, TARGET_MAX_FILE_LINES)
                .and_then(|()| audit_python_hygiene(full_path, source)),
        )
    } else if crate::has_ascii_ext(rel_str, "sh") {
        Some(
            audit_file_line_limit(full_path, source, TARGET_MAX_FILE_LINES)
                .and_then(|()| audit_shell_hygiene(full_path, source)),
        )
    } else if is_github_workflow_rel_path(rel_str) {
        Some(audit_github_workflow_hygiene(full_path, source))
    } else {
        None
    }
}

/// Runs the complete workspace hygiene audit across all `.rs`, `.py`, `.sh`, and `.github/workflows/*.{yml,yaml}` files plus `Cargo.lock`.
///
/// # Arguments
/// * `repo_root` - Root directory of the `olang` workspace.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Number of `.rs`, `.py`, `.sh`, and workflow files scanned cleanly.
///
/// # Errors
/// Returns [`OlangError`] on any hygiene, line-limit, `Cargo.lock`, UTF-8, or I/O failure.
pub fn audit_workspace_hygiene(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<usize> {
    audit_cargo_lock_bans(&repo_root.join("Cargo.lock"), fs)?;

    let files = fs.list_files_recursive(repo_root)?;
    let mut audited_count: usize = 0;
    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);
        let is_hygiene_target = crate::has_ascii_ext(&rel_str, "rs")
            || crate::has_ascii_ext(&rel_str, "py")
            || crate::has_ascii_ext(&rel_str, "sh")
            || is_github_workflow_rel_path(&rel_str);
        if is_hygiene_target {
            let source = fs.read_to_string(&full_path)?;
            let _ = audit_single_repo_file_hygiene_str(
                &rel_str,
                &full_path,
                &source,
                STAGED_WORKSPACE_MAX_RUST_LINES,
            )
            .transpose()?;
            audited_count = audited_count.saturating_add(1);
        }
    }
    Ok(audited_count)
}
