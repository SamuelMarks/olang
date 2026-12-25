// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Automated repository auditors for SPDX, specs, 100% docs, 100% coverage, and hygiene.

use std::path::Path;

/// CLI parser and command dispatcher for the fast zero-LLVM `olang-audit` binary.
pub mod audit_cli;
/// `llvm-cov`, `coverage.py`, and `shell_cov` JSON parsers enforcing 100.00% function, line, and branch coverage.
pub mod coverage_audit;
/// Multi-language 100% documentation coverage auditor.
pub mod doc_audit;
/// Multi-language code hygiene, `<= 2,000`-line file cap, and `Cargo.lock` crate ban auditors.
pub mod hygiene;
/// Deterministic POSIX `/bin/sh` function, executable-line, and branch coverage instrumenter.
pub mod shell_cov;
/// `README.md` `% doc coverage` and `% test coverage` Shields.io badge measurement and updater.
pub mod shields;
/// SPDX `Apache-2.0 WITH LLVM-exception` header and clean-room `SPEC:` traceability auditor.
pub mod spdx;
/// `WebAssembly` `.mjs`/`.d.ts`, `.wat`, and `.wit` doc coverage auditors.
pub mod wasm_doc_audit;
/// Single-pass multithreaded content-addressed workspace auditor.
pub mod workspace_scan;

/// Ephemeral VCS, opam switch, and Python/linter cache directory names skipped anywhere inside a workspace tree.
const EPHEMERAL_DIR_SEGMENTS: [&str; 6] = [
    ".git",
    "_opam",
    ".ruff_cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
];

/// Strongly typed classification of a repository-relative path during workspace quality audits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkspacePathClass {
    /// First-party repository source, script, header, test, spec, or config file subject to auditing.
    AuditableSource,
    /// Ephemeral VCS, Cargo `target/`, tool-cache, OS metadata, or PGO/coverage artifact skipped by all walkers.
    EphemeralArtifact,
    /// Generated lockfile or local scratch note (`Cargo.lock`, `REPLY*`) exempt from SPDX header checks.
    SpdxExemptMetadata,
}

impl WorkspacePathClass {
    /// Reports whether this classification represents an ephemeral build, VCS, profile, or tool-cache artifact.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::EphemeralArtifact`].
    #[must_use]
    pub const fn is_ephemeral(self) -> bool {
        match self {
            Self::EphemeralArtifact => true,
            Self::AuditableSource | Self::SpdxExemptMetadata => false,
        }
    }

    /// Reports whether this classification is skipped by the workspace SPDX header and `SPEC:` auditor.
    ///
    /// # Returns
    /// `true` when `self` is [`Self::EphemeralArtifact`] or [`Self::SpdxExemptMetadata`].
    #[must_use]
    pub const fn is_spdx_ignored(self) -> bool {
        match self {
            Self::EphemeralArtifact | Self::SpdxExemptMetadata => true,
            Self::AuditableSource => false,
        }
    }
}

/// Normalizes a repository-relative [`Path`] into a canonical `'/'`-separated string.
///
/// Replaces Windows `\` directory separators with `'/'` and strips any leading `"./"` prefix so
/// repository ignore/tree predicates (`.git/`, `target/`, `stdlib/`, `tests/lit/`) match identically
/// on Windows MSVC, Linux, and macOS.
///
/// # Arguments
/// * `rel_path` - Path relative to the repository root.
///
/// # Returns
/// Canonical forward-slash repository-relative path string.
#[must_use]
pub fn normalize_repo_rel_path(rel_path: &Path) -> String {
    let replaced = rel_path.to_string_lossy().replace('\\', "/");
    replaced
        .strip_prefix("./")
        .map_or(replaced.as_str(), |rest| rest)
        .to_owned()
}

/// Checks whether `path_str` carries file extension `ext` using case-insensitive ASCII matching.
///
/// # Arguments
/// * `path_str` - Path string to inspect.
/// * `ext` - Expected extension without leading dot (e.g. `"rs"`, `"py"`, `"ps1"`, `"h"`).
///
/// # Returns
/// `true` if `path_str` ends with `.ext` (case-insensitive).
#[must_use]
pub fn has_ascii_ext(path_str: &str, ext: &str) -> bool {
    Path::new(path_str)
        .extension()
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(ext))
}

/// Classifies a repository-relative [`Path`] into [`WorkspacePathClass`] for quality auditors.
///
/// Marks `.git/`, `.ruff_cache/`, `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, root `target/`,
/// generated `tests/lit.site.cfg.py`, `.DS_Store`, and LLVM `*.profraw`/`*.profdata` profile dumps
/// as [`WorkspacePathClass::EphemeralArtifact`]; `Cargo.lock` and root `REPLY*` scratch notes as
/// [`WorkspacePathClass::SpdxExemptMetadata`]; and all other files as
/// [`WorkspacePathClass::AuditableSource`].
///
/// # Arguments
/// * `rel_path` - Path relative to the repository root (POSIX `'/'` or Windows `'\'`).
///
/// # Returns
/// [`WorkspacePathClass`] governing how workspace auditors handle `rel_path`.
#[must_use]
pub fn classify_repo_rel_path(rel_path: &Path) -> WorkspacePathClass {
    let norm = normalize_repo_rel_path(rel_path);
    let has_ephemeral_dir = norm
        .split('/')
        .any(|segment| EPHEMERAL_DIR_SEGMENTS.contains(&segment));
    let is_ephemeral_file = norm.starts_with("target/")
        || norm == "tests/lit.site.cfg.py"
        || norm == ".coverage"
        || norm.ends_with(".DS_Store")
        || has_ascii_ext(&norm, "profraw")
        || has_ascii_ext(&norm, "profdata");
    if has_ephemeral_dir || is_ephemeral_file {
        return WorkspacePathClass::EphemeralArtifact;
    }
    if norm == "Cargo.lock" || norm.starts_with("REPLY") {
        return WorkspacePathClass::SpdxExemptMetadata;
    }
    WorkspacePathClass::AuditableSource
}
