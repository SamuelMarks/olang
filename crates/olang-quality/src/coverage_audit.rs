// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `llvm-cov` JSON summary auditor enforcing 100.00% function, line, and branch test coverage.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use serde::Deserialize;

/// Top-level `llvm.coverage.json.export` payload produced by `cargo llvm-cov --json --summary-only`.
#[derive(Debug, Deserialize)]
struct LlvmCoverageExport {
    /// Coverage data array (one entry per exported test suite run).
    data: Vec<LlvmCoverageUnit>,
}

/// Single coverage export entry containing aggregated totals.
#[derive(Debug, Deserialize)]
struct LlvmCoverageUnit {
    /// Aggregated workspace coverage totals.
    totals: LlvmCoverageTotals,
}

/// Workspace-wide function, line, and branch coverage totals.
#[derive(Debug, Deserialize)]
struct LlvmCoverageTotals {
    /// Function coverage counts.
    functions: CountSummary,
    /// Line coverage counts.
    lines: CountSummary,
    /// True branch coverage counts.
    branches: BranchSummary,
}

/// Covered vs total count pair for functions or lines.
#[derive(Clone, Copy, Debug, Deserialize)]
struct CountSummary {
    /// Total instrumented items.
    count: u64,
    /// Covered items.
    covered: u64,
}

/// Covered, uncovered, and total count triple for branches.
#[derive(Clone, Copy, Debug, Deserialize)]
struct BranchSummary {
    /// Total instrumented branch outcomes.
    count: u64,
    /// Covered branch outcomes.
    covered: u64,
    /// Explicitly uncovered branch outcomes reported by `llvm-cov`.
    notcovered: u64,
}

/// Verified 100% coverage metrics returned by [`audit_llvm_cov_summary_json`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedCoverageReport {
    /// Total covered functions (`== total functions`).
    pub covered_functions: u64,
    /// Total covered lines (`== total lines`).
    pub covered_lines: u64,
    /// Total covered branches (`== total branches`).
    pub covered_branches: u64,
}

/// Computes coverage in integer basis points (`10_000 == 100.00%`) without floating-point arithmetic.
///
/// # Arguments
/// * `covered` - Number of covered items.
/// * `total` - Total number of instrumented items.
///
/// # Returns
/// Basis points in `0..=10_000`.
fn compute_basis_points(covered: u64, total: u64) -> u32 {
    covered
        .saturating_mul(10_000)
        .checked_div(total)
        .and_then(|val| u32::try_from(val).ok())
        .unwrap_or(10_000)
}

/// Parses an `llvm-cov export --summary-only` JSON string and enforces 100% function, line, and branch coverage.
///
/// # Arguments
/// * `context_label` - Label or path identifying the JSON summary source.
/// * `json_text` - Raw JSON payload emitted by `cargo +nightly llvm-cov --branch --json --summary-only`.
///
/// # Returns
/// [`VerifiedCoverageReport`] when uncovered functions, lines, and branches are all `0`.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] on malformed JSON or [`OlangError::TestCoverageViolation`] if `< 100%`.
pub fn audit_llvm_cov_summary_str(
    context_label: &str,
    json_text: &str,
) -> OlangResult<VerifiedCoverageReport> {
    let parsed: LlvmCoverageExport =
        serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
            context: context_label.to_owned(),
            message: err.to_string(),
        })?;

    let unit = parsed.data.first().ok_or_else(|| OlangError::JsonParse {
        context: context_label.to_owned(),
        message: String::from("llvm-cov export contained empty 'data' array"),
    })?;

    let fn_uncovered = unit
        .totals
        .functions
        .count
        .saturating_sub(unit.totals.functions.covered);
    if fn_uncovered > 0 {
        return Err(OlangError::TestCoverageViolation {
            metric: "functions",
            percent_bps: compute_basis_points(
                unit.totals.functions.covered,
                unit.totals.functions.count,
            ),
            uncovered_count: fn_uncovered,
        });
    }

    let line_uncovered = unit
        .totals
        .lines
        .count
        .saturating_sub(unit.totals.lines.covered);
    if line_uncovered > 0 {
        return Err(OlangError::TestCoverageViolation {
            metric: "lines",
            percent_bps: compute_basis_points(unit.totals.lines.covered, unit.totals.lines.count),
            uncovered_count: line_uncovered,
        });
    }

    let branch_diff = unit
        .totals
        .branches
        .count
        .saturating_sub(unit.totals.branches.covered);
    let branch_uncovered = unit.totals.branches.notcovered.max(branch_diff);
    if branch_uncovered > 0 {
        return Err(OlangError::TestCoverageViolation {
            metric: "branches",
            percent_bps: compute_basis_points(
                unit.totals.branches.covered,
                unit.totals.branches.count,
            ),
            uncovered_count: branch_uncovered,
        });
    }

    Ok(VerifiedCoverageReport {
        covered_functions: unit.totals.functions.covered,
        covered_lines: unit.totals.lines.covered,
        covered_branches: unit.totals.branches.covered,
    })
}

/// Reads an `llvm-cov` JSON summary file from disk and enforces 100.00% function, line, and branch coverage.
///
/// # Arguments
/// * `summary_path` - Path to the exported `llvm-cov` summary JSON file.
/// * `fs` - [`FsPort`] used to read `summary_path`.
///
/// # Returns
/// [`VerifiedCoverageReport`] upon 100% compliance.
///
/// # Errors
/// Returns [`OlangError::Io`], [`OlangError::JsonParse`], or [`OlangError::TestCoverageViolation`].
pub fn audit_llvm_cov_summary_json(
    summary_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<VerifiedCoverageReport> {
    let text = fs.read_to_string(summary_path)?;
    audit_llvm_cov_summary_str(&summary_path.display().to_string(), &text)
}
