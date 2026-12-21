// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` directive parser and runner (cf. Flang `test_errors.py`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::{
    modes::{DiagnosticKind, ErrorCheckDriverMode, TimeoutMillis},
    paths::{NonEmptyText, SandboxDirPath},
    span::LineNumber,
};

use crate::comment_lexer::extract_top_level_comments;

/// Expected black-box OCaml 5 oracle outcome derived from inline test comments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleExpectation {
    /// Source unit must type-check cleanly with zero warnings or errors.
    CleanAccept,
    /// Source unit must type-check (exit 0) while emitting at least one compiler warning.
    AcceptWithWarning,
    /// Source unit must be rejected by `ocamlc.opt` with a non-zero exit code.
    RejectWithError,
}

/// Single line-anchored diagnostic expectation (`ERROR:` or `WARNING:`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedDiagnostic {
    /// Target 1-based source line where the diagnostic must appear.
    pub target_line: LineNumber,
    /// Expected severity (`Error` or `Warning`).
    pub kind: DiagnosticKind,
    /// Substring expected inside the diagnostic message.
    pub message_substring: NonEmptyText,
}

/// Complete directive set extracted from a semantic test file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorDirectiveSuite {
    /// Ordered `ERROR` and `WARNING` expectations for `olang-fc1`.
    pub diagnostics: Vec<ExpectedDiagnostic>,
    /// Aggregated expectation for black-box `ocamlc.opt` oracle mode.
    pub oracle_expectation: OracleExpectation,
}

/// Parses an optional `@+N` or `@-N` relative line offset suffix on `ERROR` or `WARNING`.
///
/// # Arguments
/// * `file` - Source file path for syntax diagnostics.
/// * `base_line` - Line number where the comment began.
/// * `modifier` - Substring between `ERROR`/`WARNING` and `:`.
///
/// # Returns
/// Resolved target [`LineNumber`].
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] or [`OlangError::IntegerOutOfRange`] on invalid offsets.
fn resolve_directive_line(
    file: &Path,
    base_line: LineNumber,
    modifier: &str,
) -> OlangResult<LineNumber> {
    let trimmed = modifier.trim();
    if trimmed.is_empty() {
        return Ok(base_line);
    }
    let Some(offset_str) = trimmed.strip_prefix('@') else {
        return Err(OlangError::DirectiveSyntax {
            file: file.to_path_buf(),
            line: base_line.get(),
            raw_text: trimmed.to_owned(),
        });
    };
    let delta: isize = offset_str
        .parse()
        .map_err(|_| OlangError::DirectiveSyntax {
            file: file.to_path_buf(),
            line: base_line.get(),
            raw_text: trimmed.to_owned(),
        })?;
    base_line.apply_relative_offset(delta)
}

/// Parses all semantic error/warning directives from an OCaml source file.
///
/// # Arguments
/// * `file` - Source file path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// [`ErrorDirectiveSuite`] containing line-anchored diagnostics and oracle expectation.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if any comment or `ERROR`/`WARNING` tag is malformed.
pub fn parse_error_directives(file: &Path, source: &str) -> OlangResult<ErrorDirectiveSuite> {
    let comments = extract_top_level_comments(file, source)?;
    let mut diagnostics = Vec::new();
    let mut expectation = OracleExpectation::CleanAccept;

    for comment in comments {
        let trimmed = comment.body.trim();
        if trimmed == "ORACLE-REJECT" {
            expectation = OracleExpectation::RejectWithError;
            continue;
        }
        if trimmed == "ORACLE-WARN" && expectation == OracleExpectation::CleanAccept {
            expectation = OracleExpectation::AcceptWithWarning;
            continue;
        }
        let kind_and_rest = trimmed.strip_prefix("ERROR").map_or_else(
            || {
                trimmed
                    .strip_prefix("WARNING")
                    .map(|rest| (DiagnosticKind::Warning, rest))
            },
            |rest| Some((DiagnosticKind::Error, rest)),
        );

        if let Some((kind, rest)) = kind_and_rest {
            let Some((modifier, msg_raw)) = rest.split_once(':') else {
                return Err(OlangError::DirectiveSyntax {
                    file: file.to_path_buf(),
                    line: comment.start_line.get(),
                    raw_text: trimmed.to_owned(),
                });
            };
            let target_line = resolve_directive_line(file, comment.start_line, modifier)?;
            let message_substring =
                NonEmptyText::new(msg_raw.trim()).map_err(|_| OlangError::DirectiveSyntax {
                    file: file.to_path_buf(),
                    line: comment.start_line.get(),
                    raw_text: trimmed.to_owned(),
                })?;
            if kind == DiagnosticKind::Error {
                expectation = OracleExpectation::RejectWithError;
            } else if expectation == OracleExpectation::CleanAccept {
                expectation = OracleExpectation::AcceptWithWarning;
            }
            diagnostics.push(ExpectedDiagnostic {
                target_line,
                kind,
                message_substring,
            });
        }
    }

    Ok(ErrorDirectiveSuite {
        diagnostics,
        oracle_expectation: expectation,
    })
}

/// Verifies black-box `ocamlc.opt` exit status and stderr against [`OracleExpectation`].
///
/// # Arguments
/// * `file` - Source file path.
/// * `expectation` - Expected [`OracleExpectation`].
/// * `exit_ok` - Whether `ocamlc.opt` exited with code `0`.
/// * `stderr` - Captured `ocamlc.opt` standard error text.
///
/// # Errors
/// Returns [`OlangError::DirectiveMismatch`] if `ocamlc.opt` disagrees with `expectation`.
fn verify_oracle_outcome(
    file: &Path,
    expectation: OracleExpectation,
    exit_ok: bool,
    stderr: &str,
) -> OlangResult<()> {
    match expectation {
        OracleExpectation::RejectWithError => {
            if exit_ok {
                return Err(OlangError::DirectiveMismatch {
                    file: file.to_path_buf(),
                    line: 1,
                    expected: String::from("non-zero exit with compiler Error"),
                    observed: format!("exit 0; stderr: {stderr}"),
                });
            }
        }
        OracleExpectation::AcceptWithWarning => {
            if !exit_ok || !stderr.contains("Warning") {
                return Err(OlangError::DirectiveMismatch {
                    file: file.to_path_buf(),
                    line: 1,
                    expected: String::from("exit 0 with compiler Warning"),
                    observed: format!("exit_ok={exit_ok}; stderr: {stderr}"),
                });
            }
        }
        OracleExpectation::CleanAccept => {
            if !exit_ok || stderr.contains("Warning") {
                return Err(OlangError::DirectiveMismatch {
                    file: file.to_path_buf(),
                    line: 1,
                    expected: String::from("clean exit 0 with zero warnings"),
                    observed: format!("exit_ok={exit_ok}; stderr: {stderr}"),
                });
            }
        }
    }
    Ok(())
}

/// Extracts the 1-based `<line>` number from `<path>:<line>:<col>: <sev_token> <msg>`.
///
/// Parses `:<line>:<col>:` from right to left immediately preceding `sev_token` so POSIX paths
/// (`/dir/test.ml:14:9: error: ...`), Windows drive-letter paths (`C:\dir\test.ml:14:9: error: ...`),
/// and Win32 verbatim UNC paths (`\\?\D:\dir\test.ml:14:9: error: ...`) all extract `14`.
///
/// # Arguments
/// * `line` - Single diagnostic line emitted on `stderr`.
/// * `sev_token` - Severity token (`"error:"` or `"warning:"`).
///
/// # Returns
/// `Some(line_number)` when `<non_empty_path>:<line>:<col>: <sev_token>` is present, else `None`.
#[must_use]
pub fn extract_diagnostic_line_number(line: &str, sev_token: &str) -> Option<usize> {
    let (prefix, _) = line.split_once(sev_token)?;
    let coords = prefix.trim_end().strip_suffix(':')?;
    let (before_col, col_str) = coords.rsplit_once(':')?;
    let _col = col_str.trim().parse::<usize>().ok()?;
    let (file_prefix, line_str) = before_col.rsplit_once(':')?;
    if file_prefix.is_empty() {
        return None;
    }
    line_str.trim().parse::<usize>().ok()
}

/// Verifies `olang-fc1 -fsyntax-only` diagnostics (`<file>:<line>:<col>: error|warning: <msg>`).
///
/// # Arguments
/// * `file` - Source file path.
/// * `expected` - Expected line-anchored diagnostics.
/// * `exit_code` - Raw exit status of `olang-fc1`.
/// * `stderr` - Captured `olang-fc1` stderr text.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] on unimplemented stub or [`OlangError::DirectiveMismatch`].
fn verify_olang_diagnostics(
    file: &Path,
    expected: &[ExpectedDiagnostic],
    exit_code: i32,
    stderr: &str,
) -> OlangResult<()> {
    if stderr.contains("is not yet implemented") {
        return Err(OlangError::ProcessNonZeroExit {
            binary: Path::new("olang-fc1").to_path_buf(),
            exit_code,
            stderr: stderr.to_owned(),
        });
    }

    for diag in expected {
        let sev_token = match diag.kind {
            DiagnosticKind::Error => "error:",
            DiagnosticKind::Warning => "warning:",
        };
        let expected_line = diag.target_line.get();
        let matched = stderr.lines().any(|line| {
            extract_diagnostic_line_number(line, sev_token) == Some(expected_line)
                && line.contains(diag.message_substring.as_str())
        });
        if !matched {
            return Err(OlangError::DirectiveMismatch {
                file: file.to_path_buf(),
                line: diag.target_line.get(),
                expected: format!("{sev_token} {}", diag.message_substring.as_str()),
                observed: stderr.to_owned(),
            });
        }
    }

    let expects_err = expected.iter().any(|d| d.kind == DiagnosticKind::Error);
    if !expects_err && exit_code != 0 {
        return Err(OlangError::DirectiveMismatch {
            file: file.to_path_buf(),
            line: 1,
            expected: String::from("exit code 0"),
            observed: format!("exit code {exit_code}: {stderr}"),
        });
    }
    Ok(())
}

/// Executes Flang-style `check-errors` against either `ocamlc.opt` (`OracleOcamlc`) or `olang-fc1`.
///
/// # Arguments
/// * `source_path` - Path to the `.ml` or `.mli` semantic test file.
/// * `mode` - Selected [`ErrorCheckDriverMode`].
/// * `compiler_bin` - Path to `ocamlc.opt` or `olang-fc1`.
/// * `sandbox` - Isolated temporary directory for compilation artifacts.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns an [`OlangError`] on I/O, directive syntax, subprocess, or diagnostic mismatch failure.
pub fn run_check_errors(
    source_path: &Path,
    mode: ErrorCheckDriverMode,
    compiler_bin: &Path,
    sandbox: &SandboxDirPath,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let source = fs.read_to_string(source_path)?;
    let suite = parse_error_directives(source_path, &source)?;

    fs.create_dir_all(sandbox.as_path())?;
    let file_name = source_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("test.ml");
    let staged_path = sandbox.as_path().join(file_name);
    fs.write_bytes(&staged_path, source.as_bytes())?;

    let args = match mode {
        ErrorCheckDriverMode::OracleOcamlc => vec![
            OsString::from("-stop-after"),
            OsString::from("typing"),
            OsString::from("-w"),
            OsString::from("+A-4-42-70"),
            staged_path.into_os_string(),
        ],
        ErrorCheckDriverMode::OlangFc1 => vec![
            OsString::from("-fsyntax-only"),
            staged_path.into_os_string(),
        ],
    };

    let mut env = BTreeMap::new();
    env.insert(String::from("OCAMLRUNPARAM"), String::from("b=0"));
    merge_essential_host_env(&mut env);

    let spec = CommandSpec {
        binary: compiler_bin.to_path_buf(),
        args,
        working_dir: Some(sandbox.clone()),
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let output = runner.run_command(&spec)?;
    let stderr = output.stderr_utf8()?;
    let _ = fs.remove_dir_all(sandbox.as_path());

    match mode {
        ErrorCheckDriverMode::OracleOcamlc => verify_oracle_outcome(
            source_path,
            suite.oracle_expectation,
            output.exit_code.is_success(),
            &stderr,
        ),
        ErrorCheckDriverMode::OlangFc1 => verify_olang_diagnostics(
            source_path,
            &suite.diagnostics,
            output.exit_code.raw_code(),
            &stderr,
        ),
    }
}
