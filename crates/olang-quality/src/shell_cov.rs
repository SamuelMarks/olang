// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic POSIX `/bin/sh` source instrumenter and trace evaluator.
//!
//! Enforces `10,000` bps (`100.00%`) function, executable-line, and two-sided branch coverage on `*.sh`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::{modes::TimeoutMillis, paths::SandboxDirPath};

use crate::coverage_audit::{
    ShellCoverageExport, ShellCoverageTotals, ShellFileCoverageSummary, VerifiedScriptCoverage,
    audit_shell_cov_str,
};

/// POSIX `/bin/sh` coverage probe helper injected once after `set -eu`.
const SHELL_COV_HELPER_LINE: &str = "__olang_cov() { if [ -n \"${OLANG_SH_COV_LOG:-}\" ]; then printf '%s\\n' \"$1\" >>\"${OLANG_SH_COV_LOG}\"; fi; }\n";

/// Instrumented POSIX `/bin/sh` script paired with its complete catalog of required probe IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstrumentedShellScript {
    /// Canonical normalized repository-relative path (e.g. `"benchmarks/run_benchmarks.sh"`).
    pub rel_path: String,
    /// Transformed POSIX `/bin/sh` script emitting trace lines to `$OLANG_SH_COV_LOG`.
    pub instrumented_source: String,
    /// Complete set of function-entry probe identifiers (`"<rel>::FN:<name>"`).
    pub function_probes: BTreeSet<String>,
    /// Complete set of executable-line probe identifiers (`"<rel>::LN:<line>"`).
    pub line_probes: BTreeSet<String>,
    /// Complete set of two-sided branch & `case`-arm probe identifiers (`"<rel>::BR:<line>:<arm>"`).
    pub branch_probes: BTreeSet<String>,
}

/// Active `if` / `elif` conditional frame on the shell instrumentation stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IfBranchFrame {
    /// 1-based line number of the most recent `if` or `elif` condition waiting for its `false` arm.
    active_cond_line: usize,
    /// Whether an explicit `else` block has already been encountered for this `if` chain.
    saw_else: ElseState,
}

/// Explicit two-variant state recording whether an `if` block encountered an `else` clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElseState {
    /// No `else` encountered yet; `fi` must synthesize `else __olang_cov "...:F"`.
    PendingElse,
    /// Explicit `else` already emitted the `:F` branch probe.
    HasExplicitElse,
}

/// Stateful line-by-line POSIX `/bin/sh` coverage instrumenter.
struct ShellInstrumenter<'a> {
    /// Normalized repository-relative script path.
    rel_path: &'a str,
    /// Output instrumented script buffer.
    out: String,
    /// Collected `FN:*` probe IDs.
    fn_probes: BTreeSet<String>,
    /// Collected `LN:*` probe IDs.
    ln_probes: BTreeSet<String>,
    /// Collected `BR:*` probe IDs.
    br_probes: BTreeSet<String>,
    /// Nested `if` / `elif` conditional stack.
    if_stack: Vec<IfBranchFrame>,
    /// Nesting depth of `case ... in` blocks.
    case_depth: usize,
    /// Whether currently inside a multi-line `IFS='...'` literal.
    in_multiline_ifs: bool,
    /// Whether the previous line ended with a trailing `\` continuation.
    prev_backslash: bool,
    /// Pending multi-line `("if" | "elif", start_line)` awaiting `; then`.
    pending_cond_kind: Option<(&'static str, usize)>,
    /// Whether `SHELL_COV_HELPER_LINE` has been injected.
    helper_injected: bool,
}

impl ShellInstrumenter<'_> {
    /// Records and emits an executable-line probe `LN:<line_no>`.
    ///
    /// # Arguments
    /// * `line_no` - 1-based line number.
    fn emit_line_probe(&mut self, line_no: usize) {
        let ln_id = format!("{}::LN:{line_no}", self.rel_path);
        let _ = self.ln_probes.insert(ln_id.clone());
        let _ = writeln!(self.out, "__olang_cov \"{ln_id}\"");
    }

    /// Registers a two-sided `T`/`F` branch pair at `cond_line` and emits the `:T` entry probe.
    ///
    /// # Arguments
    /// * `kw` - `"if"` or `"elif"`.
    /// * `cond_line` - 1-based condition start line.
    fn register_then_branch(&mut self, kw: &str, cond_line: usize) {
        if kw == "elif"
            && let Some(top) = self.if_stack.last_mut()
        {
            top.active_cond_line = cond_line;
        } else {
            self.if_stack.push(IfBranchFrame {
                active_cond_line: cond_line,
                saw_else: ElseState::PendingElse,
            });
        }
        let t_id = format!("{}::BR:{cond_line}:T", self.rel_path);
        let f_id = format!("{}::BR:{cond_line}:F", self.rel_path);
        let _ = self.br_probes.insert(t_id.clone());
        let _ = self.br_probes.insert(f_id);
        let _ = writeln!(self.out, "__olang_cov \"{t_id}\"");
    }

    /// Handles `if ...` and `elif ...` conditional lines.
    ///
    /// # Arguments
    /// * `line_no` - 1-based line number.
    /// * `raw_line` - Original untrimmed line.
    /// * `trimmed` - Trimmed line.
    fn handle_conditional_line(&mut self, line_no: usize, raw_line: &str, trimmed: &str) {
        if trimmed.starts_with("elif ") {
            if let Some(top) = self.if_stack.last() {
                let prev_f = format!("{}::BR:{}:F", self.rel_path, top.active_cond_line);
                let ln_id = format!("{}::LN:{line_no}", self.rel_path);
                let _ = self.ln_probes.insert(ln_id.clone());
                let replaced = raw_line.replacen(
                    "elif ",
                    &format!(
                        "elif {{ __olang_cov \"{ln_id}\"; __olang_cov \"{prev_f}\"; true; }} && "
                    ),
                    1,
                );
                let _ = writeln!(self.out, "{replaced}");
            } else {
                let _ = writeln!(self.out, "{raw_line}");
            }
            if trimmed.ends_with('\\') {
                self.prev_backslash = true;
                self.pending_cond_kind = Some(("elif", line_no));
            } else if trimmed.ends_with("; then") {
                self.register_then_branch("elif", line_no);
            }
            return;
        }

        self.emit_line_probe(line_no);
        let _ = writeln!(self.out, "{raw_line}");
        if trimmed.ends_with('\\') {
            self.prev_backslash = true;
            self.pending_cond_kind = Some(("if", line_no));
        } else if trimmed.ends_with("; then") {
            self.register_then_branch("if", line_no);
        }
    }

    /// Processes one physical line of the input POSIX `/bin/sh` script.
    ///
    /// # Arguments
    /// * `line_no` - 1-based line number.
    /// * `raw_line` - Raw source line.
    fn process_line(&mut self, line_no: usize, raw_line: &str) {
        let trimmed = raw_line.trim();
        if self.in_multiline_ifs {
            let _ = writeln!(self.out, "{raw_line}");
            if trimmed.ends_with('\'') {
                self.in_multiline_ifs = false;
            }
            return;
        }
        if trimmed.starts_with("IFS='")
            && !trimmed.strip_prefix("IFS='").unwrap_or("").contains('\'')
        {
            self.emit_line_probe(line_no);
            let _ = writeln!(self.out, "{raw_line}");
            self.in_multiline_ifs = true;
            return;
        }
        if self.prev_backslash {
            let _ = writeln!(self.out, "{raw_line}");
            self.prev_backslash = trimmed.ends_with('\\');
            if !self.prev_backslash
                && let Some((kw, start_ln)) = self.pending_cond_kind.take()
                && trimmed.ends_with("; then")
            {
                self.register_then_branch(kw, start_ln);
            }
            return;
        }
        if matches!(trimmed, "}" | ";;" | "done" | "") || trimmed.starts_with('#') {
            let _ = writeln!(self.out, "{raw_line}");
            return;
        }
        if trimmed == "set -eu" && !self.helper_injected {
            let _ = writeln!(self.out, "{raw_line}");
            self.out.push_str(SHELL_COV_HELPER_LINE);
            self.helper_injected = true;
            return;
        }
        if let Some(fn_name) = detect_fn_open(raw_line) {
            let fn_id = format!("{}::FN:{fn_name}", self.rel_path);
            let _ = self.fn_probes.insert(fn_id.clone());
            let _ = writeln!(self.out, "{raw_line}\n__olang_cov \"{fn_id}\"");
            return;
        }
        if trimmed == "esac" {
            self.case_depth = self.case_depth.saturating_sub(1);
            let _ = writeln!(self.out, "{raw_line}");
            return;
        }
        if trimmed == "else" {
            let _ = writeln!(self.out, "{raw_line}");
            if let Some(top) = self.if_stack.last_mut() {
                let f_id = format!("{}::BR:{}:F", self.rel_path, top.active_cond_line);
                top.saw_else = ElseState::HasExplicitElse;
                let _ = writeln!(self.out, "__olang_cov \"{f_id}\"");
            }
            return;
        }
        if trimmed == "fi" {
            if let Some(top) = self.if_stack.pop()
                && top.saw_else == ElseState::PendingElse
            {
                let f_id = format!("{}::BR:{}:F", self.rel_path, top.active_cond_line);
                let _ = writeln!(self.out, "else\n__olang_cov \"{f_id}\"");
            }
            let _ = writeln!(self.out, "{raw_line}");
            return;
        }
        if trimmed.starts_with("case ") && trimmed.ends_with(" in") {
            self.emit_line_probe(line_no);
            self.case_depth = self.case_depth.saturating_add(1);
            let _ = writeln!(self.out, "{raw_line}");
            return;
        }
        if self.case_depth > 0 && is_case_pattern_header(trimmed) {
            let _ = writeln!(self.out, "{raw_line}");
            let c_id = format!("{}::BR:{line_no}:CASE", self.rel_path);
            let _ = self.br_probes.insert(c_id.clone());
            let _ = writeln!(self.out, "__olang_cov \"{c_id}\"");
            return;
        }
        if trimmed.starts_with("if ") || trimmed.starts_with("elif ") {
            self.handle_conditional_line(line_no, raw_line, trimmed);
            return;
        }
        if (trimmed.starts_with("while ") || trimmed.starts_with("for "))
            && trimmed.ends_with("; do")
        {
            self.emit_line_probe(line_no);
            let _ = writeln!(self.out, "{raw_line}");
            let loop_id = format!("{}::BR:{line_no}:LOOP", self.rel_path);
            let _ = self.br_probes.insert(loop_id.clone());
            let _ = writeln!(self.out, "__olang_cov \"{loop_id}\"");
            return;
        }
        self.emit_line_probe(line_no);
        let _ = writeln!(self.out, "{raw_line}");
        self.prev_backslash = trimmed.ends_with('\\');
    }
}

/// Parses `<name>() {` from a column-0 shell line if present.
///
/// # Arguments
/// * `line` - Raw line from a `.sh` script.
///
/// # Returns
/// `Some(fn_name)` when `line` opens a column-0 function definition.
fn detect_fn_open(line: &str) -> Option<&str> {
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let (lhs, rhs) = line.split_once("()")?;
    let name = lhs.trim();
    let valid = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    (valid && rhs.trim() == "{").then_some(name)
}

/// Reports whether `trimmed` inside a `case ... in` block is a pattern arm header (`<pat>)`).
///
/// # Arguments
/// * `trimmed` - Trimmed non-comment shell line.
///
/// # Returns
/// `true` when `trimmed` ends with `')'` and is not a command substitution or assignment.
fn is_case_pattern_header(trimmed: &str) -> bool {
    trimmed.ends_with(')')
        && !trimmed.starts_with("if ")
        && !trimmed.starts_with("elif ")
        && !trimmed.starts_with("while ")
        && !trimmed.contains("$(")
        && !trimmed.contains('=')
}

/// Instruments a POSIX `/bin/sh` script with function, executable-line, and two-sided branch probes.
///
/// # Arguments
/// * `rel_path` - Canonical repository-relative path of the script.
/// * `source` - Raw UTF-8 POSIX `/bin/sh` source code.
///
/// # Returns
/// [`InstrumentedShellScript`] ready for execution and trace evaluation.
#[must_use]
pub fn instrument_shell_script(rel_path: &str, source: &str) -> InstrumentedShellScript {
    let mut state = ShellInstrumenter {
        rel_path,
        out: String::with_capacity(source.len().saturating_mul(2)),
        fn_probes: BTreeSet::new(),
        ln_probes: BTreeSet::new(),
        br_probes: BTreeSet::new(),
        if_stack: Vec::new(),
        case_depth: 0,
        in_multiline_ifs: false,
        prev_backslash: false,
        pending_cond_kind: None,
        helper_injected: false,
    };
    for (idx, raw_line) in source.lines().enumerate() {
        state.process_line(idx.saturating_add(1), raw_line);
    }
    InstrumentedShellScript {
        rel_path: rel_path.to_owned(),
        instrumented_source: state.out,
        function_probes: state.fn_probes,
        line_probes: state.ln_probes,
        branch_probes: state.br_probes,
    }
}

/// Evaluates an accumulated `$OLANG_SH_COV_LOG` trace buffer against `scripts` and builds [`ShellCoverageExport`].
///
/// # Arguments
/// * `scripts` - Slice of [`InstrumentedShellScript`] descriptors.
/// * `trace_log` - Newline-separated probe IDs recorded during test execution.
///
/// # Returns
/// [`ShellCoverageExport`] ready for JSON serialization and 100.00% verification.
#[must_use]
pub fn evaluate_shell_trace_log(
    scripts: &[InstrumentedShellScript],
    trace_log: &str,
) -> ShellCoverageExport {
    let hit_set: BTreeSet<&str> = trace_log
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    let mut files = BTreeMap::new();
    let mut sum_total_funcs: u64 = 0;
    let mut sum_covered_funcs: u64 = 0;
    let mut sum_total_lines: u64 = 0;
    let mut sum_covered_lines: u64 = 0;
    let mut sum_total_branches: u64 = 0;
    let mut sum_covered_branches: u64 = 0;

    for script in scripts {
        let mut uncovered = Vec::new();
        let mut func_cov: u64 = 0;
        for fp in &script.function_probes {
            if hit_set.contains(fp.as_str()) {
                func_cov = func_cov.saturating_add(1);
            } else {
                uncovered.push(fp.clone());
            }
        }
        let mut line_cov: u64 = 0;
        for lp in &script.line_probes {
            if hit_set.contains(lp.as_str()) {
                line_cov = line_cov.saturating_add(1);
            } else {
                uncovered.push(lp.clone());
            }
        }
        let mut branch_cov: u64 = 0;
        for bp in &script.branch_probes {
            if hit_set.contains(bp.as_str()) {
                branch_cov = branch_cov.saturating_add(1);
            } else {
                uncovered.push(bp.clone());
            }
        }

        let func_tot = u64::try_from(script.function_probes.len()).unwrap_or(0);
        let line_tot = u64::try_from(script.line_probes.len()).unwrap_or(0);
        let branch_tot = u64::try_from(script.branch_probes.len()).unwrap_or(0);

        sum_total_funcs = sum_total_funcs.saturating_add(func_tot);
        sum_covered_funcs = sum_covered_funcs.saturating_add(func_cov);
        sum_total_lines = sum_total_lines.saturating_add(line_tot);
        sum_covered_lines = sum_covered_lines.saturating_add(line_cov);
        sum_total_branches = sum_total_branches.saturating_add(branch_tot);
        sum_covered_branches = sum_covered_branches.saturating_add(branch_cov);

        files.insert(
            script.rel_path.clone(),
            ShellFileCoverageSummary {
                total_functions: func_tot,
                covered_functions: func_cov,
                total_lines: line_tot,
                covered_lines: line_cov,
                total_branches: branch_tot,
                covered_branches: branch_cov,
                uncovered_probes: uncovered,
            },
        );
    }

    ShellCoverageExport {
        files,
        totals: ShellCoverageTotals {
            total_functions: sum_total_funcs,
            covered_functions: sum_covered_funcs,
            total_lines: sum_total_lines,
            covered_lines: sum_covered_lines,
            total_branches: sum_total_branches,
            covered_branches: sum_covered_branches,
        },
    }
}

/// Discovers tracked production `*.sh` scripts, executes `test_*.sh` against instrumented copies,
/// writes `out_json`, and enforces `10,000` bps (`100.00%`) function, line, and branch coverage.
///
/// # Arguments
/// * `repo_root` - Workspace root directory.
/// * `work_dir` - Ephemeral directory under `target/` used for instrumented scripts and trace logs.
/// * `out_json` - Destination path for `shell-cov.json`.
/// * `sh_bin` - POSIX shell binary path (e.g. `Path::new("/bin/sh")` or `"sh"`).
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation executing `test_*.sh` suites.
///
/// # Returns
/// [`VerifiedScriptCoverage`] confirming `100.00%` Shell function, line, and branch coverage.
///
/// # Errors
/// Returns [`OlangError`] if instrumentation I/O, shell test execution, or 100.00% coverage verification fails.
pub fn run_workspace_shell_coverage(
    repo_root: &Path,
    work_dir: &Path,
    out_json: &Path,
    sh_bin: &Path,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<VerifiedScriptCoverage> {
    if fs.exists(work_dir) {
        fs.remove_dir_all(work_dir)?;
    }
    fs.create_dir_all(work_dir)?;
    if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs.create_dir_all(parent)?;
    }

    let all_files = fs.list_files_recursive(repo_root)?;
    let mut prod_scripts: Vec<(String, PathBuf)> = Vec::new();
    let mut test_scripts: Vec<PathBuf> = Vec::new();

    for full_path in all_files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);
        if !crate::has_ascii_ext(&rel_str, "sh") {
            continue;
        }
        let is_test = rel_str
            .rsplit('/')
            .next()
            .is_some_and(|name| name.starts_with("test_"));
        if is_test {
            test_scripts.push(full_path);
        } else {
            prod_scripts.push((rel_str, full_path));
        }
    }
    prod_scripts.sort();
    test_scripts.sort();

    let trace_path = work_dir.join("shell-trace.log");
    fs.write_bytes(&trace_path, b"")?;

    let mut instrumented = Vec::with_capacity(prod_scripts.len());
    let mut bench_script_override: Option<PathBuf> = None;
    for (rel_str, full_path) in &prod_scripts {
        let src = fs.read_to_string(full_path)?;
        let inst = instrument_shell_script(rel_str, &src);
        let inst_dest = work_dir.join(rel_str);
        let _ = fs.create_dir_all(inst_dest.parent().unwrap_or(work_dir));
        fs.write_bytes(&inst_dest, inst.instrumented_source.as_bytes())?;
        fs.set_executable(&inst_dest)?;
        if rel_str == "benchmarks/run_benchmarks.sh" {
            bench_script_override = Some(inst_dest);
        }
        instrumented.push(inst);
    }

    let mut base_env: BTreeMap<String, String> = std::env::vars().collect();
    merge_essential_host_env(&mut base_env);
    base_env.insert(
        String::from("OLANG_SH_COV_LOG"),
        trace_path.to_string_lossy().into_owned(),
    );
    if let Some(bench_inst) = bench_script_override {
        base_env.insert(
            String::from("OLANG_BENCH_SCRIPT"),
            bench_inst.to_string_lossy().into_owned(),
        );
    }

    let working_dir = Some(SandboxDirPath::new(repo_root)?);
    for test_sh in &test_scripts {
        let spec = CommandSpec {
            binary: sh_bin.to_path_buf(),
            args: vec![OsString::from(test_sh.as_os_str())],
            working_dir: working_dir.clone(),
            env: base_env.clone(),
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        let out = runner.run_command(&spec)?;
        if !out.exit_code.is_success() {
            return Err(OlangError::ProcessNonZeroExit {
                binary: test_sh.clone(),
                exit_code: out.exit_code.raw_code(),
                stderr: out.stderr_utf8()?,
            });
        }
    }

    let trace_text = fs.read_to_string(&trace_path)?;
    let export = evaluate_shell_trace_log(&instrumented, &trace_text);
    let json_text = serde_json::to_string_pretty(&export).unwrap_or_default();
    fs.write_bytes(out_json, json_text.as_bytes())?;
    audit_shell_cov_str(out_json, &json_text)
}
