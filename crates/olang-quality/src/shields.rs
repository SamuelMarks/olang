// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `README.md` `% doc coverage` and `% test coverage` Shields.io badge measurement and updater.

use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;

use crate::{
    coverage_audit::{CoverageSummaryMetrics, compute_basis_points, measure_llvm_cov_summary_json},
    doc_audit::{
        audit_c_header_source, audit_irdl_source, audit_ocaml_unit_source, audit_powershell_source,
        audit_python_source, audit_rust_source, is_stdlib_ocaml_unit,
    },
};

/// URL prefix shared by workspace documentation coverage Shields.io badges.
const DOC_BADGE_URL_MARKER: &str = "https://img.shields.io/badge/doc_coverage-";

/// URL prefix shared by workspace test coverage Shields.io badges.
const TEST_BADGE_URL_MARKER: &str = "https://img.shields.io/badge/test_coverage-";

/// Coverage badge category managed in `README.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShieldKind {
    /// Workspace documentation coverage shield (`% doc coverage`).
    DocCoverage,
    /// Workspace test coverage shield (`% test coverage`).
    TestCoverage,
}

impl ShieldKind {
    /// Returns the human-readable Markdown image alt label for this [`ShieldKind`].
    ///
    /// # Returns
    /// `"doc coverage"` or `"test coverage"`.
    #[must_use]
    pub const fn alt_label(self) -> &'static str {
        match self {
            Self::DocCoverage => "doc coverage",
            Self::TestCoverage => "test coverage",
        }
    }

    /// Returns the Shields.io URL key segment for this [`ShieldKind`].
    ///
    /// # Returns
    /// `"doc_coverage"` or `"test_coverage"`.
    #[must_use]
    pub const fn badge_key(self) -> &'static str {
        match self {
            Self::DocCoverage => "doc_coverage",
            Self::TestCoverage => "test_coverage",
        }
    }
}

/// Summary of workspace documentation coverage across Rust, Python, and IRDL files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocCoverageMetrics {
    /// Number of source files achieving 100% item, argument, and error documentation.
    pub compliant_files: u64,
    /// Total number of audited Rust, Python, and IRDL source files.
    pub total_files: u64,
    /// Documentation coverage in integer basis points (`0..=10_000`, where `10_000 == 100%`).
    pub percent_bps: u32,
}

/// Formats integer basis points (`0..=10_000`) into a concise percentage string (`"100%"` or `"98.75%"`).
///
/// # Arguments
/// * `percent_bps` - Coverage percentage in basis points (`10_000 == 100%`).
///
/// # Returns
/// Formatted percentage string ending with `'%'`.
#[must_use]
pub fn format_basis_points(percent_bps: u32) -> String {
    let clamped = percent_bps.min(10_000);
    let whole = clamped / 100;
    let frac = clamped % 100;
    if frac == 0 {
        format!("{whole}%")
    } else {
        format!("{whole}.{frac:02}%")
    }
}

/// Selects the Shields.io semantic color name corresponding to `percent_bps`.
///
/// # Arguments
/// * `percent_bps` - Coverage percentage in basis points (`0..=10_000`).
///
/// # Returns
/// `"brightgreen"`, `"green"`, `"yellow"`, or `"red"`.
#[must_use]
pub const fn shield_color(percent_bps: u32) -> &'static str {
    if percent_bps >= 10_000 {
        "brightgreen"
    } else if percent_bps >= 9_000 {
        "green"
    } else if percent_bps >= 7_500 {
        "yellow"
    } else {
        "red"
    }
}

/// Renders a Markdown Shields.io badge (`![<label>](https://img.shields.io/badge/...)`) for `kind`.
///
/// # Arguments
/// * `kind` - [`ShieldKind::DocCoverage`] or [`ShieldKind::TestCoverage`].
/// * `percent_bps` - Coverage percentage in basis points (`0..=10_000`).
///
/// # Returns
/// Complete Markdown image badge string.
#[must_use]
pub fn render_shield_markdown(kind: ShieldKind, percent_bps: u32) -> String {
    let pct = format_basis_points(percent_bps);
    let url_pct = pct.replace('%', "%25");
    let color = shield_color(percent_bps);
    format!(
        "![{}](https://img.shields.io/badge/{}-{url_pct}-{color})",
        kind.alt_label(),
        kind.badge_key()
    )
}

/// Adds or updates a [`ShieldKind`] badge inside `markdown` text while preserving surrounding structure.
///
/// # Arguments
/// * `markdown` - Existing UTF-8 contents of `README.md`.
/// * `kind` - [`ShieldKind`] to insert or update in-place.
/// * `percent_bps` - Coverage percentage in basis points (`0..=10_000`).
///
/// # Returns
/// Updated Markdown string containing the fresh `kind` badge.
#[must_use]
pub fn upsert_shield_in_markdown(markdown: &str, kind: ShieldKind, percent_bps: u32) -> String {
    let prefix = format!(
        "![{}](https://img.shields.io/badge/{}-",
        kind.alt_label(),
        kind.badge_key()
    );
    let rendered = render_shield_markdown(kind, percent_bps);

    if let Some((before, rest)) = markdown.split_once(&prefix)
        && let Some((_, after)) = rest.split_once(')')
    {
        return format!("{before}{rendered}{after}");
    }

    let sep = String::from_utf8_lossy(&[0x0A_u8]).into_owned();
    let mut lines: Vec<String> = markdown.lines().map(ToOwned::to_owned).collect();

    if let Some(sibling_idx) = lines.iter().position(|line| {
        line.contains(DOC_BADGE_URL_MARKER) || line.contains(TEST_BADGE_URL_MARKER)
    }) {
        let insert_idx = match kind {
            ShieldKind::DocCoverage => sibling_idx,
            ShieldKind::TestCoverage => sibling_idx.saturating_add(1),
        };
        lines.insert(insert_idx, rendered);
    } else if let Some(heading_idx) = lines.iter().position(|line| line.starts_with("# ")) {
        let after_heading = heading_idx.saturating_add(1);
        lines.insert(after_heading, String::new());
        lines.insert(after_heading.saturating_add(1), rendered);
    } else {
        lines.push(rendered);
    }

    let mut joined = lines.join(&sep);
    joined.push_str(&sep);
    joined
}

/// Measures documentation coverage across all `.rs`, `.py`, and `.irdl.mlir` files in `repo_root`.
///
/// # Arguments
/// * `repo_root` - Root directory of the `olang` workspace.
/// * `fs` - [`FsPort`] used to enumerate and read repository files.
///
/// # Returns
/// [`DocCoverageMetrics`] reporting compliant file count, total file count, and basis points.
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) if listing or reading workspace files fails.
pub fn measure_workspace_doc_coverage(
    repo_root: &Path,
    fs: &dyn FsPort,
) -> OlangResult<DocCoverageMetrics> {
    let files = fs.list_files_recursive(repo_root)?;
    let mut compliant_files: u64 = 0;
    let mut total_files: u64 = 0;

    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);

        let audit_outcome = if crate::has_ascii_ext(&rel_str, "rs") {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_rust_source(&full_path, &src))
        } else if crate::has_ascii_ext(&rel_str, "py") {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_python_source(&full_path, &src))
        } else if crate::has_ascii_ext(&rel_str, "ps1") {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_powershell_source(&full_path, &src))
        } else if rel_str.ends_with(".irdl.mlir") {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_irdl_source(&full_path, &src))
        } else if crate::has_ascii_ext(&rel_str, "h") {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_c_header_source(&full_path, &src))
        } else if is_stdlib_ocaml_unit(&rel_str) {
            let src = fs.read_to_string(&full_path)?;
            Some(audit_ocaml_unit_source(&full_path, &src))
        } else {
            None
        };

        if let Some(res) = audit_outcome {
            total_files = total_files.saturating_add(1);
            if res.is_ok() {
                compliant_files = compliant_files.saturating_add(1);
            }
        }
    }

    let percent_bps = compute_basis_points(compliant_files, total_files);
    Ok(DocCoverageMetrics {
        compliant_files,
        total_files,
        percent_bps,
    })
}

/// Computes workspace documentation coverage and adds or updates the `% doc coverage` shield in `README.md`.
///
/// # Arguments
/// * `repo_root` - Root directory containing `README.md` and workspace sources.
/// * `fs` - [`FsPort`] used to read workspace files and update `README.md` when needed.
///
/// # Returns
/// Measured [`DocCoverageMetrics`].
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) if reading workspace sources or updating `README.md` fails.
pub fn update_readme_doc_shield(
    repo_root: &Path,
    fs: &dyn FsPort,
) -> OlangResult<DocCoverageMetrics> {
    let metrics = measure_workspace_doc_coverage(repo_root, fs)?;
    let readme_path = repo_root.join("README.md");
    let original = fs.read_to_string(&readme_path)?;
    let updated =
        upsert_shield_in_markdown(&original, ShieldKind::DocCoverage, metrics.percent_bps);
    if updated != original {
        fs.write_bytes(&readme_path, updated.as_bytes())?;
    }
    Ok(metrics)
}

/// Reads `summary_json_path` and adds or updates the `% test coverage` shield in `README.md`.
///
/// # Arguments
/// * `repo_root` - Root directory containing `README.md`.
/// * `summary_json_path` - Path to the `llvm-cov --json --summary-only` export file.
/// * `fs` - [`FsPort`] used to read `summary_json_path` and update `README.md` when needed.
///
/// # Returns
/// Measured [`CoverageSummaryMetrics`].
///
/// # Errors
/// Returns [`OlangError`](olang_error::OlangError) on I/O, UTF-8, or JSON parse failure.
pub fn update_readme_test_shield(
    repo_root: &Path,
    summary_json_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<CoverageSummaryMetrics> {
    let metrics = measure_llvm_cov_summary_json(summary_json_path, fs)?;
    let readme_path = repo_root.join("README.md");
    let original = fs.read_to_string(&readme_path)?;
    let updated =
        upsert_shield_in_markdown(&original, ShieldKind::TestCoverage, metrics.overall_bps);
    if updated != original {
        fs.write_bytes(&readme_path, updated.as_bytes())?;
    }
    Ok(metrics)
}
