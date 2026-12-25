// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage JSON auditors for Rust (`llvm-cov`), Python (`coverage.py`), and POSIX Shell.
//!
//! Enforces `10,000` bps (`100.00%`) function, line, and branch test coverage across languages.

use std::collections::BTreeMap;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use serde::{Deserialize, Serialize};

/// Top-level `llvm.coverage.json.export` payload produced by `cargo llvm-cov --json`.
#[derive(Debug, Deserialize)]
struct LlvmCoverageExport {
    /// Coverage data array (one entry per exported test suite run).
    data: Vec<LlvmCoverageUnit>,
}

/// Single coverage export entry containing aggregated totals and optional per-file summaries.
#[derive(Debug, Deserialize)]
struct LlvmCoverageUnit {
    /// Per-file summary entries present when `llvm-cov` exports file-level breakdowns.
    #[serde(default)]
    files: Vec<LlvmFileCoverageEntry>,
    /// Aggregated workspace coverage totals.
    totals: LlvmCoverageTotals,
}

/// Per-file `llvm-cov` entry pairing `filename` with its `summary` totals.
#[derive(Debug, Deserialize)]
struct LlvmFileCoverageEntry {
    /// Instrumented source file path reported by `llvm-cov`.
    filename: String,
    /// Per-file function, line, and branch totals.
    summary: LlvmCoverageTotals,
}

/// Function, line, and branch coverage totals in an `llvm-cov` JSON summary.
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

/// Per-file uncovered Rust metrics extracted from an `llvm-cov --json` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UncoveredFileDiagnostic {
    /// Source file path reported by `llvm-cov`.
    pub filename: String,
    /// Uncovered function count in `filename`.
    pub uncovered_functions: u64,
    /// Uncovered line count in `filename`.
    pub uncovered_lines: u64,
    /// Uncovered branch count in `filename`.
    pub uncovered_branches: u64,
}

/// Verified 100% Rust coverage metrics returned by [`audit_llvm_cov_summary_json`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedCoverageReport {
    /// Total covered functions (`== total functions`).
    pub covered_functions: u64,
    /// Total covered lines (`== total lines`).
    pub covered_lines: u64,
    /// Total covered branches (`== total branches`).
    pub covered_branches: u64,
}

/// Verified 100% Python or Shell coverage metrics returned by [`audit_python_cov_json`] and [`audit_shell_cov_json`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedScriptCoverage {
    /// Total covered functions (`== total functions`).
    pub covered_functions: u64,
    /// Total covered executable lines/statements (`== total lines`).
    pub covered_lines: u64,
    /// Total covered branches (`== total branches`).
    pub covered_branches: u64,
}

/// Measured function, line, branch, and conservative overall test coverage in integer basis points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoverageSummaryMetrics {
    /// Function coverage in basis points (`0..=10_000`).
    pub functions_bps: u32,
    /// Line coverage in basis points (`0..=10_000`).
    pub lines_bps: u32,
    /// Branch coverage in basis points (`0..=10_000`).
    pub branches_bps: u32,
    /// Conservative overall test coverage (`min(functions_bps, lines_bps, branches_bps)`).
    pub overall_bps: u32,
}

/// Top-level `coverage.py` JSON export (`coverage json -o target/python-cov.json`).
#[derive(Debug, Deserialize)]
struct PythonCoverageExport {
    /// Per-file statement, branch, and function coverage details.
    #[serde(default)]
    files: BTreeMap<String, PythonFileCoverage>,
    /// Workspace-wide Python statement and branch totals.
    totals: PythonCoverageSummary,
}

/// Per-file `coverage.py` JSON record.
#[derive(Debug, Deserialize)]
struct PythonFileCoverage {
    /// Per-file statement and branch totals.
    summary: PythonCoverageSummary,
    /// Per-function coverage map emitted by `coverage.py` format v3 (`""` key represents module top level).
    #[serde(default)]
    functions: BTreeMap<String, PythonFunctionCoverage>,
}

/// Per-function `coverage.py` JSON record.
#[derive(Debug, Deserialize)]
struct PythonFunctionCoverage {
    /// Function-scoped statement and branch totals.
    summary: PythonCoverageSummary,
}

/// Statement and branch counts inside a `coverage.py` summary object.
#[derive(Clone, Copy, Debug, Deserialize)]
struct PythonCoverageSummary {
    /// Number of executed statement lines.
    covered_lines: u64,
    /// Total executable statement lines.
    num_statements: u64,
    /// Total branch outcomes (`0` when branchless).
    #[serde(default)]
    num_branches: u64,
    /// Number of executed branch outcomes.
    #[serde(default)]
    covered_branches: u64,
}

/// Top-level deterministic Shell coverage JSON payload emitted by [`crate::shell_cov`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellCoverageExport {
    /// Per-script function, line, and branch summaries.
    pub files: BTreeMap<String, ShellFileCoverageSummary>,
    /// Aggregated Shell coverage totals across all audited scripts.
    pub totals: ShellCoverageTotals,
}

/// Per-file Shell function, line, and branch summary in [`ShellCoverageExport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellFileCoverageSummary {
    /// Total instrumented shell functions.
    pub total_functions: u64,
    /// Executed shell functions.
    pub covered_functions: u64,
    /// Total instrumented executable shell lines.
    pub total_lines: u64,
    /// Executed shell lines.
    pub covered_lines: u64,
    /// Total instrumented two-sided shell branches and `case` arms.
    pub total_branches: u64,
    /// Executed shell branches and `case` arms.
    pub covered_branches: u64,
    /// Sorted identifiers of any uncovered probes (`FN:*`, `LN:*`, `BR:*`).
    pub uncovered_probes: Vec<String>,
}

/// Aggregated workspace Shell coverage counts in [`ShellCoverageExport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellCoverageTotals {
    /// Total instrumented shell functions.
    pub total_functions: u64,
    /// Covered shell functions.
    pub covered_functions: u64,
    /// Total instrumented executable shell lines.
    pub total_lines: u64,
    /// Covered executable shell lines.
    pub covered_lines: u64,
    /// Total instrumented shell branch arms.
    pub total_branches: u64,
    /// Covered shell branch arms.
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
#[must_use]
pub fn compute_basis_points(covered: u64, total: u64) -> u32 {
    covered
        .saturating_mul(10_000)
        .checked_div(total)
        .and_then(|val| u32::try_from(val).ok())
        .unwrap_or(10_000)
}

/// Extracts per-file uncovered function, line, and branch counts from an `llvm-cov` JSON export.
///
/// # Arguments
/// * `context_label` - Label or path identifying the JSON payload.
/// * `json_text` - Raw `llvm-cov --json` string.
///
/// # Returns
/// Ordered list of files having at least one uncovered function, line, or branch.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `json_text` is malformed or has an empty `data` array.
pub fn extract_uncovered_llvm_files_str(
    context_label: &str,
    json_text: &str,
) -> OlangResult<Vec<UncoveredFileDiagnostic>> {
    let parsed: LlvmCoverageExport =
        serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
            context: context_label.to_owned(),
            message: err.to_string(),
        })?;
    let unit = parsed.data.first().ok_or_else(|| OlangError::JsonParse {
        context: context_label.to_owned(),
        message: String::from("llvm-cov export contained empty 'data' array"),
    })?;
    let mut out = Vec::new();
    for entry in &unit.files {
        let fn_miss = entry
            .summary
            .functions
            .count
            .saturating_sub(entry.summary.functions.covered);
        let ln_miss = entry
            .summary
            .lines
            .count
            .saturating_sub(entry.summary.lines.covered);
        let br_diff = entry
            .summary
            .branches
            .count
            .saturating_sub(entry.summary.branches.covered);
        let br_miss = entry.summary.branches.notcovered.max(br_diff);
        if fn_miss > 0 || ln_miss > 0 || br_miss > 0 {
            out.push(UncoveredFileDiagnostic {
                filename: entry.filename.clone(),
                uncovered_functions: fn_miss,
                uncovered_lines: ln_miss,
                uncovered_branches: br_miss,
            });
        }
    }
    Ok(out)
}

/// Parses an `llvm-cov export --summary-only` JSON payload into [`CoverageSummaryMetrics`] without failing below 100%.
///
/// # Arguments
/// * `context_label` - Label or path identifying the JSON summary source.
/// * `json_text` - Raw JSON payload emitted by `cargo +nightly llvm-cov --branch --json --summary-only`.
///
/// # Returns
/// [`CoverageSummaryMetrics`] containing basis points (`0..=10_000`) for functions, lines, branches, and overall minimum.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] on malformed JSON or an empty `data` array.
pub fn measure_llvm_cov_summary_str(
    context_label: &str,
    json_text: &str,
) -> OlangResult<CoverageSummaryMetrics> {
    let parsed: LlvmCoverageExport =
        serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
            context: context_label.to_owned(),
            message: err.to_string(),
        })?;

    let unit = parsed.data.first().ok_or_else(|| OlangError::JsonParse {
        context: context_label.to_owned(),
        message: String::from("llvm-cov export contained empty 'data' array"),
    })?;

    let functions_bps =
        compute_basis_points(unit.totals.functions.covered, unit.totals.functions.count);
    let lines_bps = compute_basis_points(unit.totals.lines.covered, unit.totals.lines.count);

    let branch_diff = unit
        .totals
        .branches
        .count
        .saturating_sub(unit.totals.branches.covered);
    let branch_uncovered = unit.totals.branches.notcovered.max(branch_diff);
    let effective_branch_covered = unit.totals.branches.count.saturating_sub(branch_uncovered);
    let branches_bps = compute_basis_points(effective_branch_covered, unit.totals.branches.count);

    let overall_bps = functions_bps.min(lines_bps).min(branches_bps);
    Ok(CoverageSummaryMetrics {
        functions_bps,
        lines_bps,
        branches_bps,
        overall_bps,
    })
}

/// Reads an `llvm-cov` JSON summary file from disk and computes [`CoverageSummaryMetrics`].
///
/// # Arguments
/// * `summary_path` - Path to the exported `llvm-cov` summary JSON file.
/// * `fs` - [`FsPort`] used to read `summary_path`.
///
/// # Returns
/// [`CoverageSummaryMetrics`] with basis points in `0..=10_000`.
///
/// # Errors
/// Returns [`OlangError::Io`], [`OlangError::Utf8`], or [`OlangError::JsonParse`].
pub fn measure_llvm_cov_summary_json(
    summary_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<CoverageSummaryMetrics> {
    let text = fs.read_to_string(summary_path)?;
    measure_llvm_cov_summary_str(&summary_path.display().to_string(), &text)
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

/// Parses a `coverage.py` JSON export string and enforces `10,000` bps (`100.00%`) Python function, line, and branch coverage.
///
/// # Arguments
/// * `cov_path` - Coverage JSON file path for diagnostic context.
/// * `json_text` - Raw `coverage.py` JSON payload.
///
/// # Returns
/// [`VerifiedScriptCoverage`] when uncovered functions, lines, and branches are all `0`.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] on malformed JSON or [`OlangError::ScriptCoverageViolation`] if `< 100.00%`.
pub fn audit_python_cov_str(
    cov_path: &Path,
    json_text: &str,
) -> OlangResult<VerifiedScriptCoverage> {
    let parsed: PythonCoverageExport =
        serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
            context: cov_path.display().to_string(),
            message: err.to_string(),
        })?;

    let mut total_fns: u64 = 0;
    let mut covered_fns: u64 = 0;
    for (fname, fcov) in &parsed.files {
        for (fn_name, fn_entry) in &fcov.functions {
            if !fn_name.is_empty() && fn_entry.summary.num_statements > 0 {
                total_fns = total_fns.saturating_add(1);
                if fn_entry.summary.covered_lines == fn_entry.summary.num_statements {
                    covered_fns = covered_fns.saturating_add(1);
                } else {
                    return Err(OlangError::ScriptCoverageViolation {
                        language: "Python",
                        file: Path::new(fname).to_path_buf(),
                        metric: "functions",
                        percent_bps: compute_basis_points(
                            fn_entry.summary.covered_lines,
                            fn_entry.summary.num_statements,
                        ),
                        uncovered_count: 1,
                    });
                }
            }
        }
        let file_line_miss = fcov
            .summary
            .num_statements
            .saturating_sub(fcov.summary.covered_lines);
        if file_line_miss > 0 {
            return Err(OlangError::ScriptCoverageViolation {
                language: "Python",
                file: Path::new(fname).to_path_buf(),
                metric: "lines",
                percent_bps: compute_basis_points(
                    fcov.summary.covered_lines,
                    fcov.summary.num_statements,
                ),
                uncovered_count: file_line_miss,
            });
        }
        let file_br_miss = fcov
            .summary
            .num_branches
            .saturating_sub(fcov.summary.covered_branches);
        if file_br_miss > 0 {
            return Err(OlangError::ScriptCoverageViolation {
                language: "Python",
                file: Path::new(fname).to_path_buf(),
                metric: "branches",
                percent_bps: compute_basis_points(
                    fcov.summary.covered_branches,
                    fcov.summary.num_branches,
                ),
                uncovered_count: file_br_miss,
            });
        }
    }

    let line_miss = parsed
        .totals
        .num_statements
        .saturating_sub(parsed.totals.covered_lines);
    if line_miss > 0 {
        return Err(OlangError::ScriptCoverageViolation {
            language: "Python",
            file: cov_path.to_path_buf(),
            metric: "lines",
            percent_bps: compute_basis_points(
                parsed.totals.covered_lines,
                parsed.totals.num_statements,
            ),
            uncovered_count: line_miss,
        });
    }
    let br_miss = parsed
        .totals
        .num_branches
        .saturating_sub(parsed.totals.covered_branches);
    if br_miss > 0 {
        return Err(OlangError::ScriptCoverageViolation {
            language: "Python",
            file: cov_path.to_path_buf(),
            metric: "branches",
            percent_bps: compute_basis_points(
                parsed.totals.covered_branches,
                parsed.totals.num_branches,
            ),
            uncovered_count: br_miss,
        });
    }

    Ok(VerifiedScriptCoverage {
        covered_functions: covered_fns.max(total_fns),
        covered_lines: parsed.totals.covered_lines,
        covered_branches: parsed.totals.covered_branches,
    })
}

/// Reads a `coverage.py` JSON export from `fs` and enforces `10,000` bps (`100.00%`) Python coverage.
///
/// # Arguments
/// * `cov_json_path` - Path to `target/python-cov.json`.
/// * `fs` - [`FsPort`] used to read `cov_json_path`.
///
/// # Returns
/// [`VerifiedScriptCoverage`] upon 100.00% Python coverage.
///
/// # Errors
/// Returns [`OlangError::Io`], [`OlangError::JsonParse`], or [`OlangError::ScriptCoverageViolation`].
pub fn audit_python_cov_json(
    cov_json_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<VerifiedScriptCoverage> {
    let text = fs.read_to_string(cov_json_path)?;
    audit_python_cov_str(cov_json_path, &text)
}

/// Parses a [`ShellCoverageExport`] JSON payload and enforces `10,000` bps (`100.00%`) Shell function, line, and branch coverage.
///
/// # Arguments
/// * `cov_path` - Path to `target/shell-cov.json` for diagnostic context.
/// * `json_text` - Raw JSON payload produced by [`crate::shell_cov`].
///
/// # Returns
/// [`VerifiedScriptCoverage`] when uncovered functions, lines, and branches are all `0`.
///
/// # Errors
/// Returns [`OlangError::JsonParse`] on invalid JSON or [`OlangError::ScriptCoverageViolation`] if `< 100.00%`.
pub fn audit_shell_cov_str(
    cov_path: &Path,
    json_text: &str,
) -> OlangResult<VerifiedScriptCoverage> {
    let parsed: ShellCoverageExport =
        serde_json::from_str(json_text).map_err(|err| OlangError::JsonParse {
            context: cov_path.display().to_string(),
            message: err.to_string(),
        })?;

    for (fname, fsum) in &parsed.files {
        let func_missing = fsum.total_functions.saturating_sub(fsum.covered_functions);
        if func_missing > 0 {
            return Err(OlangError::ScriptCoverageViolation {
                language: "Shell",
                file: Path::new(fname).to_path_buf(),
                metric: "functions",
                percent_bps: compute_basis_points(fsum.covered_functions, fsum.total_functions),
                uncovered_count: func_missing,
            });
        }
        let line_missing = fsum.total_lines.saturating_sub(fsum.covered_lines);
        if line_missing > 0 {
            return Err(OlangError::ScriptCoverageViolation {
                language: "Shell",
                file: Path::new(fname).to_path_buf(),
                metric: "lines",
                percent_bps: compute_basis_points(fsum.covered_lines, fsum.total_lines),
                uncovered_count: line_missing,
            });
        }
        let branch_missing = fsum.total_branches.saturating_sub(fsum.covered_branches);
        if branch_missing > 0 {
            return Err(OlangError::ScriptCoverageViolation {
                language: "Shell",
                file: Path::new(fname).to_path_buf(),
                metric: "branches",
                percent_bps: compute_basis_points(fsum.covered_branches, fsum.total_branches),
                uncovered_count: branch_missing,
            });
        }
    }

    let total_func_missing = parsed
        .totals
        .total_functions
        .saturating_sub(parsed.totals.covered_functions);
    if total_func_missing > 0 {
        return Err(OlangError::ScriptCoverageViolation {
            language: "Shell",
            file: cov_path.to_path_buf(),
            metric: "functions",
            percent_bps: compute_basis_points(
                parsed.totals.covered_functions,
                parsed.totals.total_functions,
            ),
            uncovered_count: total_func_missing,
        });
    }
    let total_line_missing = parsed
        .totals
        .total_lines
        .saturating_sub(parsed.totals.covered_lines);
    if total_line_missing > 0 {
        return Err(OlangError::ScriptCoverageViolation {
            language: "Shell",
            file: cov_path.to_path_buf(),
            metric: "lines",
            percent_bps: compute_basis_points(
                parsed.totals.covered_lines,
                parsed.totals.total_lines,
            ),
            uncovered_count: total_line_missing,
        });
    }
    let total_branch_missing = parsed
        .totals
        .total_branches
        .saturating_sub(parsed.totals.covered_branches);
    if total_branch_missing > 0 {
        return Err(OlangError::ScriptCoverageViolation {
            language: "Shell",
            file: cov_path.to_path_buf(),
            metric: "branches",
            percent_bps: compute_basis_points(
                parsed.totals.covered_branches,
                parsed.totals.total_branches,
            ),
            uncovered_count: total_branch_missing,
        });
    }

    Ok(VerifiedScriptCoverage {
        covered_functions: parsed.totals.covered_functions,
        covered_lines: parsed.totals.covered_lines,
        covered_branches: parsed.totals.covered_branches,
    })
}

/// Reads a [`ShellCoverageExport`] JSON file from `fs` and enforces `10,000` bps (`100.00%`) Shell coverage.
///
/// # Arguments
/// * `cov_json_path` - Path to `target/shell-cov.json`.
/// * `fs` - [`FsPort`] used to read `cov_json_path`.
///
/// # Returns
/// [`VerifiedScriptCoverage`] upon 100.00% Shell coverage.
///
/// # Errors
/// Returns [`OlangError::Io`], [`OlangError::JsonParse`], or [`OlangError::ScriptCoverageViolation`].
pub fn audit_shell_cov_json(
    cov_json_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<VerifiedScriptCoverage> {
    let text = fs.read_to_string(cov_json_path)?;
    audit_shell_cov_str(cov_json_path, &text)
}
