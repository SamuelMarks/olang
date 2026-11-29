// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiler bring-up readiness dashboard (`olang-test matrix`) scanning `tests/lit` and `tests/conformance`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_quality::spdx::markdown_heading_slug;
use olang_types::paths::SpecCitation;
use serde_json::json;

/// Output serialization format for `olang-test matrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOutputFormat {
    /// GitHub-flavored Markdown summary table.
    Markdown,
    /// Pretty-printed JSON document.
    Json,
}

/// Aggregated readiness counters for a single test suite directory (or grand total).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteReadinessRow {
    /// Suite identifier (e.g. `"lit/HLOML"` or `"conformance/01_primitives_and_literals"`).
    pub suite_name: String,
    /// Total `.ml`, `.mli`, and `.mlir` test files in the suite.
    pub total_files: usize,
    /// Files carrying valid `SPDX-License-Identifier` and `SPEC:` heading citations.
    pub spdx_spec_compliant: usize,
    /// Files verified against the black-box OCaml 5.x reference oracle.
    pub oracle_calibrated: usize,
    /// Files executing `olang` tools (`olang-opt` / `olang-fc1`) without `XFAIL:`.
    pub olang_pass: usize,
    /// Files marked `XFAIL:` awaiting unimplemented `olang-fc1` frontend lowering phases.
    pub olang_xfail: usize,
}

/// Complete workspace readiness matrix across `tests/lit/**` and `tests/conformance/**`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadinessMatrixReport {
    /// Per-suite readiness rows in deterministic lexicographical order.
    pub suites: Vec<SuiteReadinessRow>,
    /// Summed totals across all suites.
    pub totals: SuiteReadinessRow,
}

impl ReadinessMatrixReport {
    /// Formats this [`ReadinessMatrixReport`] in the requested [`MatrixOutputFormat`].
    ///
    /// # Arguments
    /// * `format` - [`MatrixOutputFormat::Markdown`] or [`MatrixOutputFormat::Json`].
    ///
    /// # Returns
    /// Rendered Markdown table or pretty-printed JSON string.
    #[must_use]
    pub fn render(&self, format: MatrixOutputFormat) -> String {
        match format {
            MatrixOutputFormat::Markdown => self.render_markdown(),
            MatrixOutputFormat::Json => self.render_json(),
        }
    }

    /// Formats the report as a GitHub-flavored Markdown table.
    ///
    /// # Returns
    /// Multi-line Markdown string.
    fn render_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "| Suite | Total | SPDX+SPEC | Oracle Calibrated | Olang PASS | Olang XFAIL |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: |");
        for row in &self.suites {
            append_markdown_row(&mut out, row);
        }
        append_markdown_row(&mut out, &self.totals);
        out
    }

    /// Formats the report as pretty-printed JSON.
    ///
    /// # Returns
    /// Pretty-printed JSON string ending with a newline.
    fn render_json(&self) -> String {
        let suite_vals: Vec<serde_json::Value> = self.suites.iter().map(row_to_json).collect();
        let doc = json!({
            "suites": suite_vals,
            "totals": row_to_json(&self.totals),
        });
        format!(
            "{doc:#}
"
        )
    }
}

/// Appends one Markdown table row to `out`.
///
/// # Arguments
/// * `out` - Destination string buffer.
/// * `row` - [`SuiteReadinessRow`] to format.
fn append_markdown_row(out: &mut String, row: &SuiteReadinessRow) {
    let _ = writeln!(
        out,
        "| {} | {} | {} | {} | {} | {} |",
        row.suite_name,
        row.total_files,
        row.spdx_spec_compliant,
        row.oracle_calibrated,
        row.olang_pass,
        row.olang_xfail,
    );
}

/// Converts a [`SuiteReadinessRow`] into a [`serde_json::Value`] object.
///
/// # Arguments
/// * `row` - Borrowed [`SuiteReadinessRow`].
///
/// # Returns
/// JSON object value.
fn row_to_json(row: &SuiteReadinessRow) -> serde_json::Value {
    json!({
        "suite_name": row.suite_name,
        "total_files": row.total_files,
        "spdx_spec_compliant": row.spdx_spec_compliant,
        "oracle_calibrated": row.oracle_calibrated,
        "olang_pass": row.olang_pass,
        "olang_xfail": row.olang_xfail,
    })
}

/// Checks whether a test file has both the mandatory SPDX header and a valid `SPEC:` anchor.
///
/// # Arguments
/// * `repo_root` - Repository root directory containing `specs/`.
/// * `content` - Full UTF-8 contents of the test file.
/// * `fs` - [`FsPort`] used to read the cited specification Markdown document.
///
/// # Returns
/// `true` if both SPDX and `SPEC:` provenance invariants hold.
fn is_spdx_and_spec_valid(repo_root: &Path, content: &str, fs: &dyn FsPort) -> bool {
    let has_spdx = content
        .lines()
        .take(5)
        .any(|line| line.contains("SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception"));
    if !has_spdx {
        return false;
    }

    for line in content.lines() {
        if let Some((_, after_spec)) = line.split_once("SPEC:") {
            let raw = after_spec.trim().trim_end_matches("*)").trim();
            if let Ok(citation) = SpecCitation::parse(raw)
                && let Ok(spec_text) =
                    fs.read_to_string(&repo_root.join(citation.doc_path().as_path()))
            {
                return spec_text
                    .lines()
                    .filter_map(markdown_heading_slug)
                    .any(|slug| slug == citation.anchor());
            }
            return false;
        }
    }
    false
}

/// Checks whether `content` invokes `%olang_opt`, `%olang_fc1`, or standalone `%olang` (excluding `%olang_test`).
///
/// # Arguments
/// * `content` - Full UTF-8 text of the test file.
///
/// # Returns
/// `true` if `content` executes an `olang` compiler binary.
fn invokes_olang_compiler(content: &str) -> bool {
    if content.contains("%olang_opt") || content.contains("%olang_fc1") {
        return true;
    }
    let mut rest = content;
    while let Some((_, after)) = rest.split_once("%olang") {
        if !after.starts_with('_') {
            return true;
        }
        rest = after;
    }
    false
}

/// Classifies a single `.ml`, `.mli`, or `.mlir` test file into a [`SuiteReadinessRow`] increment.
///
/// # Arguments
/// * `repo_root` - Repository root directory.
/// * `content` - Full UTF-8 text of the test file.
/// * `row` - Mutable [`SuiteReadinessRow`] accumulator to update.
/// * `fs` - [`FsPort`] implementation.
fn accumulate_test_file(
    repo_root: &Path,
    content: &str,
    row: &mut SuiteReadinessRow,
    fs: &dyn FsPort,
) {
    row.total_files = row.total_files.saturating_add(1);
    if is_spdx_and_spec_valid(repo_root, content, fs) {
        row.spdx_spec_compliant = row.spdx_spec_compliant.saturating_add(1);
    }
    let has_oracle = content.contains("--mode oracle") || content.contains("--mode calibrate");
    if has_oracle {
        row.oracle_calibrated = row.oracle_calibrated.saturating_add(1);
    }
    let is_xfail = content.lines().any(|line| line.contains("XFAIL:"));
    if is_xfail {
        row.olang_xfail = row.olang_xfail.saturating_add(1);
    } else if invokes_olang_compiler(content) {
        row.olang_pass = row.olang_pass.saturating_add(1);
    }
}

/// Scans `tests/lit/**` and `tests/conformance/**` to build a [`ReadinessMatrixReport`].
///
/// # Arguments
/// * `repo_root` - Root directory of the `olang` repository.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Aggregated [`ReadinessMatrixReport`] across all discovered suites.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if listing existing test directories or reading test files fails.
pub fn compute_readiness_matrix(
    repo_root: &Path,
    fs: &dyn FsPort,
) -> OlangResult<ReadinessMatrixReport> {
    let mut suites_map: BTreeMap<String, SuiteReadinessRow> = BTreeMap::new();

    for group in ["lit", "conformance"] {
        let group_dir = repo_root.join("tests").join(group);
        if !fs.exists(&group_dir) {
            continue;
        }
        for file_path in fs.list_files_recursive(&group_dir)? {
            let rel = file_path.strip_prefix(&group_dir).unwrap_or(&file_path);
            if rel.components().any(|c| c.as_os_str() == "Inputs") {
                continue;
            }
            let is_test_ext = matches!(
                file_path.extension().and_then(|e| e.to_str()),
                Some("ml" | "mli" | "mlir")
            );
            if !is_test_ext {
                continue;
            }
            let sub_suite = rel
                .components()
                .next()
                .and_then(|c| c.as_os_str().to_str())
                .unwrap_or("root");
            let suite_key = format!("{group}/{sub_suite}");
            let content = fs.read_to_string(&file_path)?;
            let entry = suites_map
                .entry(suite_key.clone())
                .or_insert_with(|| SuiteReadinessRow {
                    suite_name: suite_key,
                    total_files: 0,
                    spdx_spec_compliant: 0,
                    oracle_calibrated: 0,
                    olang_pass: 0,
                    olang_xfail: 0,
                });
            accumulate_test_file(repo_root, &content, entry, fs);
        }
    }

    let suites: Vec<SuiteReadinessRow> = suites_map.into_values().collect();
    let mut totals = SuiteReadinessRow {
        suite_name: String::from("TOTAL"),
        total_files: 0,
        spdx_spec_compliant: 0,
        oracle_calibrated: 0,
        olang_pass: 0,
        olang_xfail: 0,
    };
    for row in &suites {
        totals.total_files = totals.total_files.saturating_add(row.total_files);
        totals.spdx_spec_compliant = totals
            .spdx_spec_compliant
            .saturating_add(row.spdx_spec_compliant);
        totals.oracle_calibrated = totals
            .oracle_calibrated
            .saturating_add(row.oracle_calibrated);
        totals.olang_pass = totals.olang_pass.saturating_add(row.olang_pass);
        totals.olang_xfail = totals.olang_xfail.saturating_add(row.olang_xfail);
    }

    Ok(ReadinessMatrixReport { suites, totals })
}
