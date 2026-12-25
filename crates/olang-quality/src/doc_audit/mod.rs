// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-language 100% documentation coverage auditor (`*.rs`, `*.py`, `*.sh`, `*.ps1`, IRDL, C, OCaml `stdlib`, WASM).

use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;

/// C header, MLIR IRDL, PowerShell, and clean-room OCaml `stdlib` documentation auditors.
pub mod c_irdl_ocaml_docs;
/// Python (`*.py`) module, class (`Attributes:`), and function (`Args:`, `Returns:`, `Raises:`) doc auditor.
pub mod python_docs;
/// Rust (`*.rs`) `syn`-based 100% item, field, parameter, `# Returns`, `# Errors`, and `# Safety` doc auditor.
pub mod rust_docs;
/// POSIX `/bin/sh` (`*.sh`) `# @file` / `# @module` / `# @arg` / `# @return` / `# @error` doc auditor.
pub mod shell_docs;

pub use crate::wasm_doc_audit::{audit_js_ts_module_source, audit_wat_source, audit_wit_source};
pub use c_irdl_ocaml_docs::{
    audit_c_header_source, audit_irdl_source, audit_ocaml_unit_source, audit_powershell_source,
};
pub use python_docs::audit_python_source;
pub use rust_docs::{audit_rust_parsed_file, audit_rust_source};
pub use shell_docs::audit_shell_source;

/// Reports whether a repository-relative path is a clean-room OCaml stdlib unit (`stdlib/*.{ml,mli}`).
///
/// # Arguments
/// * `rel_str` - Repository-relative path string (forward-slash or backslash separated).
///
/// # Returns
/// `true` iff `rel_str` resides under `stdlib/` and ends in `.ml` or `.mli`.
#[must_use]
pub fn is_stdlib_ocaml_unit(rel_str: &str) -> bool {
    let norm = crate::normalize_repo_rel_path(Path::new(rel_str));
    norm.starts_with("stdlib/")
        && matches!(
            Path::new(&norm).extension().and_then(|e| e.to_str()),
            Some("ml" | "mli")
        )
}

/// Reports whether `rel_str` is a `JavaScript` or `TypeScript` file (`.mjs`, `.js`, `.d.ts`, `.ts`).
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
///
/// # Returns
/// `true` if `rel_str` ends with `.mjs`, `.js`, `.d.ts`, or `.ts`.
#[must_use]
pub fn is_js_or_ts_module(rel_str: &str) -> bool {
    crate::has_ascii_ext(rel_str, "mjs")
        || crate::has_ascii_ext(rel_str, "js")
        || crate::has_ascii_ext(rel_str, "ts")
}

/// Reports whether `rel_str` matches a file extension audited for 100% documentation coverage.
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
///
/// # Returns
/// `true` when `rel_str` is audited by [`audit_single_repo_file_docs`].
#[must_use]
pub fn is_doc_audited_rel_path(rel_str: &str) -> bool {
    crate::has_ascii_ext(rel_str, "rs")
        || crate::has_ascii_ext(rel_str, "py")
        || crate::has_ascii_ext(rel_str, "sh")
        || crate::has_ascii_ext(rel_str, "ps1")
        || rel_str.ends_with(".irdl.mlir")
        || crate::has_ascii_ext(rel_str, "h")
        || is_stdlib_ocaml_unit(rel_str)
        || is_js_or_ts_module(rel_str)
        || crate::has_ascii_ext(rel_str, "wat")
        || crate::has_ascii_ext(rel_str, "wit")
}

/// Audits pre-read UTF-8 `source` text when `rel_str` belongs to an audited documentation language.
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
/// * `full_path` - Full path used in diagnostic error payloads.
/// * `source` - Pre-loaded UTF-8 source text.
///
/// # Returns
/// `Some(audit_result)` if `rel_str` is an audited source file, or `None` if not doc-audited.
///
/// # Errors
/// When `Some(Err(..))` is returned, the inner error is [`OlangError::DocCoverageViolation`](olang_error::OlangError::DocCoverageViolation).
#[must_use]
pub fn audit_single_repo_file_docs_str(
    rel_str: &str,
    full_path: &Path,
    source: &str,
) -> Option<OlangResult<()>> {
    if crate::has_ascii_ext(rel_str, "rs") {
        Some(audit_rust_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "py") {
        Some(audit_python_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "sh") {
        Some(audit_shell_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "ps1") {
        Some(audit_powershell_source(full_path, source))
    } else if rel_str.ends_with(".irdl.mlir") {
        Some(audit_irdl_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "h") {
        Some(audit_c_header_source(full_path, source))
    } else if is_stdlib_ocaml_unit(rel_str) {
        Some(audit_ocaml_unit_source(full_path, source))
    } else if is_js_or_ts_module(rel_str) {
        Some(audit_js_ts_module_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "wat") {
        Some(audit_wat_source(full_path, source))
    } else if crate::has_ascii_ext(rel_str, "wit") {
        Some(audit_wit_source(full_path, source))
    } else {
        None
    }
}

/// Audits a single repository file when its extension matches an audited language.
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
/// * `full_path` - Full path to read via `fs`.
/// * `fs` - [`FsPort`] used to read UTF-8 source contents.
///
/// # Returns
/// `Ok(Some(audit_result))` if `rel_str` is an audited source file, or `Ok(None)` if ignored by doc audits.
///
/// # Errors
/// Returns [`OlangError::Io`](olang_error::OlangError::Io) or [`OlangError::Utf8`](olang_error::OlangError::Utf8) if reading `full_path` fails.
pub fn audit_single_repo_file_docs(
    rel_str: &str,
    full_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<Option<OlangResult<()>>> {
    if !is_doc_audited_rel_path(rel_str) {
        return Ok(None);
    }
    let src = fs.read_to_string(full_path)?;
    Ok(audit_single_repo_file_docs_str(rel_str, full_path, &src))
}

/// Audits 100% of tracked source, header, script, stdlib, and WASM files in `repo_root`.
///
/// # Arguments
/// * `repo_root` - Root path of the `olang` workspace.
/// * `fs` - [`FsPort`] used to list and read files.
///
/// # Returns
/// Number of source files verified for 100% documentation coverage.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`](olang_error::OlangError::DocCoverageViolation) or [`OlangError::Io`](olang_error::OlangError::Io) on any violation.
pub fn audit_workspace_docs(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<usize> {
    let files = fs.list_files_recursive(repo_root)?;
    let mut checked: usize = 0;
    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);
        if let Some(audit_res) = audit_single_repo_file_docs(&rel_str, &full_path, fs)? {
            audit_res?;
            checked = checked.saturating_add(1);
        }
    }
    Ok(checked)
}
