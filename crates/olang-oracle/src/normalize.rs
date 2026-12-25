// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exception backtrace parity modes, sandbox path/CRLF stream normalization, and inline test directives.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lit_tools::comment_lexer::extract_top_level_comments;
use olang_types::{
    modes::{ConcurrencyOutputPolicy, ProcessExitCode},
    paths::SandboxDirPath,
};

/// Exception backtrace recording and verification mode (`OCAMLRUNPARAM=b=0` vs `OCAMLRUNPARAM=b=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BacktraceParityMode {
    /// Suppress runtime exception backtraces (`OCAMLRUNPARAM=b=0`, default).
    #[default]
    Suppressed,
    /// Compile with `-g`, run with `OCAMLRUNPARAM=b=1`, and verify symbolized `.ml` file/line backtrace parity.
    Enabled,
}

impl BacktraceParityMode {
    /// Returns the `OCAMLRUNPARAM` environment value (`"b=0"` or `"b=1"`) for this mode.
    ///
    /// # Returns
    /// Static `OCAMLRUNPARAM` configuration string.
    #[must_use]
    pub const fn ocamlrunparam_value(self) -> &'static str {
        match self {
            Self::Suppressed => "b=0",
            Self::Enabled => "b=1",
        }
    }

    /// Reports whether symbolized exception backtrace parity checking is active.
    ///
    /// # Returns
    /// `true` iff `self` is [`Self::Enabled`].
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Symbolized `(file_name, line)` slot extracted from an `OCAMLRUNPARAM=b=1` exception backtrace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BacktraceFrame {
    /// Normalized `.ml` source filename basename (e.g. `"throw_demo.ml"`).
    pub file_name: String,
    /// 1-based logical source line number (`line <L>`).
    pub line: usize,
}

/// Reports whether a `stderr` line is an OCaml `Printexc` backtrace frame or debug-hint line.
///
/// # Arguments
/// * `line` - Single line from normalized `stderr`.
///
/// # Returns
/// `true` if `line` starts with a recognized `Printexc` backtrace action prefix.
#[must_use]
pub fn is_backtrace_frame_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("Raised at ")
        || trimmed.starts_with("Re-raised at ")
        || trimmed.starts_with("Raised by primitive operation at ")
        || trimmed.starts_with("Called from ")
        || trimmed.starts_with("(Program not linked with -g")
}

/// Removes `Printexc` backtrace lines from `stderr`, retaining `Fatal error: exception ...` and user `stderr`.
///
/// # Arguments
/// * `stderr` - Normalized `stderr` text stream.
///
/// # Returns
/// Filtered `stderr` containing only non-backtrace lines.
#[must_use]
pub fn strip_backtrace_lines(stderr: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    for line in stderr.lines() {
        if !is_backtrace_frame_line(line) {
            kept.push(line);
        }
    }
    if kept.is_empty() {
        String::new()
    } else if stderr.ends_with('\n') {
        let mut out = kept.join("\n");
        out.push('\n');
        out
    } else {
        kept.join("\n")
    }
}

/// Parses all symbolized `.ml` `(file_basename, line)` frames from an `OCAMLRUNPARAM=b=1` `stderr` stream.
///
/// Recognizes `Raised at ...`, `Re-raised at ...`, `Raised by primitive operation at ...`, and
/// `Called from ...` lines (with `(inlined)` appearing either before or after `, line <L>`),
/// normalizing quoted file paths across POSIX `/` and Windows `\` / `\\` separators to basenames.
///
/// # Arguments
/// * `stderr` - Captured `stderr` text from an execution with `OCAMLRUNPARAM=b=1`.
///
/// # Returns
/// Ordered vector of [`BacktraceFrame`] entries referencing `.ml` source files.
#[must_use]
pub fn extract_backtrace_file_line_frames(stderr: &str) -> Vec<BacktraceFrame> {
    let mut frames = Vec::new();
    for line in stderr.lines() {
        if !is_backtrace_frame_line(line) {
            continue;
        }
        let Some((_, after_file_kw)) = line.split_once("file \"") else {
            continue;
        };
        let Some((raw_file, after_quote)) = after_file_kw.split_once('"') else {
            continue;
        };
        let normalized_sep = raw_file.replace("\\\\", "/").replace('\\', "/");
        let base_name = match normalized_sep.rsplit_once('/') {
            Some((_, tail)) => tail,
            None => normalized_sep.as_str(),
        };
        if !Path::new(base_name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ml"))
        {
            continue;
        }
        let Some((_, after_line_kw)) = after_quote.split_once("line ") else {
            continue;
        };
        let digits: String = after_line_kw
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(line_num) = digits.parse::<usize>()
            && line_num > 0
        {
            frames.push(BacktraceFrame {
                file_name: base_name.to_owned(),
                line: line_num,
            });
        }
    }
    frames
}

/// Filters `frames` to staged user `.ml` unit basenames (when non-empty) and collapses adjacent duplicates.
///
/// # Arguments
/// * `frames` - Raw extracted [`BacktraceFrame`] sequence.
/// * `user_ml_units` - Staged user `.ml` filenames (empty retains all `.ml` frames).
///
/// # Returns
/// Deduplicated user-unit [`BacktraceFrame`] sequence.
#[must_use]
pub fn filter_user_backtrace_frames(
    frames: &[BacktraceFrame],
    user_ml_units: &[String],
) -> Vec<BacktraceFrame> {
    let mut filtered: Vec<BacktraceFrame> = Vec::new();
    for frame in frames {
        let keep = user_ml_units.is_empty()
            || user_ml_units
                .iter()
                .any(|u| u.eq_ignore_ascii_case(&frame.file_name));
        if keep && filtered.last() != Some(frame) {
            filtered.push(frame.clone());
        }
    }
    filtered
}

/// Normalized execution outcome of a compiled OCaml test program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizedExecution {
    /// Process exit status code.
    pub exit_code: ProcessExitCode,
    /// Sandbox-stripped, LF-normalized standard output.
    pub stdout: String,
    /// Sandbox-stripped, LF-normalized standard error.
    pub stderr: String,
}

/// Replaces exact, forward-slash, and backslash forms of `path` in `text` with `<sandbox>`.
///
/// # Arguments
/// * `text` - Input text to scrub.
/// * `path` - Sandbox directory path to redact.
///
/// # Returns
/// Scrubbed string.
pub(crate) fn scrub_path_variants(text: &str, path: &Path) -> String {
    let sb_str = path.display().to_string();
    let sb_fwd = sb_str.replace('\\', "/");
    let sb_back = sb_str.replace('/', "\\");
    text.replace(&sb_str, "<sandbox>")
        .replace(&sb_fwd, "<sandbox>")
        .replace(&sb_back, "<sandbox>")
}

/// Normalizes CRLF line endings to LF and replaces forward-slash and backslash `sandbox` paths with `<sandbox>`.
///
/// # Arguments
/// * `raw` - Raw captured text stream.
/// * `sandbox` - Sandbox directory whose ephemeral path prefix is scrubbed.
///
/// # Returns
/// Deterministic normalized text string.
#[must_use]
pub fn normalize_stream(raw: &str, sandbox: &SandboxDirPath) -> String {
    let crlf = String::from_utf8_lossy(&[0x0D_u8, 0x0A_u8]);
    let lf = String::from_utf8_lossy(&[0x0A_u8]);
    let lf_norm = raw.replace(crlf.as_ref(), lf.as_ref());
    scrub_path_variants(&lf_norm, sandbox.as_path())
}

/// Resolves `dir` against `cwd` when `dir` is unrooted so child `current_dir` execution paths stay valid.
///
/// Treats both OS-native absolute paths (`C:\...`, `/...`) and rooted virtual filesystem paths (`/cal/...`)
/// as already anchored via [`Path::has_root`].
///
/// # Arguments
/// * `dir` - Directory path (rooted/absolute or relative).
/// * `cwd` - Host working directory used as base for relative paths.
///
/// # Returns
/// Anchored [`PathBuf`].
#[must_use]
pub fn absolutize_dir_with_cwd(dir: &Path, cwd: &Path) -> PathBuf {
    if dir.has_root() {
        dir.to_path_buf()
    } else {
        cwd.join(dir)
    }
}

/// Resolves multi-component unrooted executable paths against `cwd` while preserving bare `PATH` tool names.
///
/// # Arguments
/// * `binary` - Executable path or bare command name (such as `"ocamlopt.opt"` or `"./target/release/olang"`).
/// * `cwd` - Host working directory used as base for multi-component relative paths.
///
/// # Returns
/// Resolved executable [`PathBuf`].
#[must_use]
pub fn absolutize_binary_with_cwd(binary: &Path, cwd: &Path) -> PathBuf {
    if !binary.has_root() && binary.components().count() > 1 {
        cwd.join(binary)
    } else {
        binary.to_path_buf()
    }
}

/// Compares two [`NormalizedExecution`] records according to `policy`.
///
/// # Arguments
/// * `policy` - [`ConcurrencyOutputPolicy`] governing stdout comparison.
/// * `left` - First execution outcome.
/// * `right` - Second execution outcome.
///
/// # Returns
/// `true` if `left` and `right` are equivalent under `policy`.
#[must_use]
pub fn executions_equivalent(
    policy: ConcurrencyOutputPolicy,
    left: &NormalizedExecution,
    right: &NormalizedExecution,
) -> bool {
    if left.exit_code != right.exit_code {
        return false;
    }
    match policy {
        ConcurrencyOutputPolicy::ExitStatusOnly => true,
        ConcurrencyOutputPolicy::DeterministicExact => {
            left.stdout == right.stdout && left.stderr == right.stderr
        }
        ConcurrencyOutputPolicy::UnorderedLineMultiset => {
            let mut l_lines: Vec<&str> = left.stdout.lines().collect();
            let mut r_lines: Vec<&str> = right.stdout.lines().collect();
            l_lines.sort_unstable();
            r_lines.sort_unstable();
            l_lines == r_lines && left.stderr == right.stderr
        }
    }
}

/// Clones `exec` with `Printexc` backtrace frame lines stripped from `stderr`.
///
/// # Arguments
/// * `exec` - Source [`NormalizedExecution`].
///
/// # Returns
/// [`NormalizedExecution`] retaining `exit_code`, `stdout`, and non-backtrace `stderr`.
#[must_use]
pub fn strip_execution_backtraces(exec: &NormalizedExecution) -> NormalizedExecution {
    NormalizedExecution {
        exit_code: exec.exit_code,
        stdout: exec.stdout.clone(),
        stderr: strip_backtrace_lines(&exec.stderr),
    }
}

/// Compares two [`NormalizedExecution`] records honoring `policy` and `backtrace_mode`.
///
/// Under [`BacktraceParityMode::Enabled`], compares non-backtrace `stderr` lines (`Fatal error: exception ...`)
/// via `policy` and verifies that extracted user-unit `.ml` `(file_name, line)` frames match (requiring
/// non-empty frames whenever an uncaught exception was reported).
///
/// # Arguments
/// * `policy` - [`ConcurrencyOutputPolicy`] governing `stdout` comparison.
/// * `backtrace_mode` - [`BacktraceParityMode`] (`Suppressed` or `Enabled`).
/// * `user_ml_units` - Staged user `.ml` unit basenames used to filter stdlib internal frames.
/// * `candidate` - Candidate (`olang` or `ocamlc.opt`) execution outcome.
/// * `reference` - Reference (`ocamlopt.opt`) execution outcome.
///
/// # Returns
/// `true` if `candidate` and `reference` match on exit status, `stdout`, non-backtrace `stderr`, and `.ml` frames.
#[must_use]
pub fn executions_equivalent_with_backtrace(
    policy: ConcurrencyOutputPolicy,
    backtrace_mode: BacktraceParityMode,
    user_ml_units: &[String],
    candidate: &NormalizedExecution,
    reference: &NormalizedExecution,
) -> bool {
    match backtrace_mode {
        BacktraceParityMode::Suppressed => executions_equivalent(policy, candidate, reference),
        BacktraceParityMode::Enabled => {
            let cand_stripped = strip_execution_backtraces(candidate);
            let ref_stripped = strip_execution_backtraces(reference);
            if !executions_equivalent(policy, &cand_stripped, &ref_stripped) {
                return false;
            }
            let cand_frames = filter_user_backtrace_frames(
                &extract_backtrace_file_line_frames(&candidate.stderr),
                user_ml_units,
            );
            let ref_frames = filter_user_backtrace_frames(
                &extract_backtrace_file_line_frames(&reference.stderr),
                user_ml_units,
            );
            let is_throwing = !reference.exit_code.is_success()
                && reference.stderr.contains("Fatal error: exception");
            if is_throwing && cand_frames.is_empty() {
                return false;
            }
            cand_frames == ref_frames
        }
    }
}

/// Inline test metadata extracted from `(* C-STUBS: ... *)`, `(* EXTRA-UNITS: ... *)`, `(* EXPECT-EXIT: ... *)`, etc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestHeaderDirectives {
    /// Relative paths (from test parent dir) to C FFI `.c` source files to compile & link.
    pub c_stubs: Vec<PathBuf>,
    /// Relative paths (from test parent dir) to preceding `.mli` / `.ml` compilation units (`(* EXTRA-UNITS: ... *)`).
    pub extra_units: Vec<PathBuf>,
    /// Optional inline `(* BACKTRACE-PARITY: enabled|suppressed *)` mode override.
    pub backtrace_override: Option<BacktraceParityMode>,
    /// Expected process exit status code (defaults to `0`).
    pub expected_exit: ProcessExitCode,
    /// Required substrings that must appear in normalized stdout.
    pub expected_stdout_substrings: Vec<String>,
    /// Optional command-line arguments passed to the compiled test binary (`(* RUN-ARGS: ... *)`).
    pub run_args: Vec<String>,
}

/// Extracts `C-STUBS:`, `EXTRA-UNITS:`, `BACKTRACE-PARITY:`, `EXPECT-EXIT:`, `EXPECT-STDOUT:`, and `RUN-ARGS:` directives.
///
/// # Arguments
/// * `file` - Test `.ml` path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Parsed [`TestHeaderDirectives`].
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] on malformed comments, invalid `EXPECT-EXIT`, or unknown `BACKTRACE-PARITY`.
pub fn parse_test_directives(file: &Path, source: &str) -> OlangResult<TestHeaderDirectives> {
    let comments = extract_top_level_comments(file, source)?;
    let mut c_stubs = Vec::new();
    let mut extra_units = Vec::new();
    let mut backtrace_override = None;
    let mut expected_exit = ProcessExitCode::new(0);
    let mut expected_stdout_substrings = Vec::new();
    let mut run_args = Vec::new();

    for comment in comments {
        let trimmed = comment.body.trim();
        if let Some(stubs_raw) = trimmed.strip_prefix("C-STUBS:") {
            for entry in stubs_raw.split_whitespace() {
                c_stubs.push(PathBuf::from(entry));
            }
        } else if let Some(units_raw) = trimmed.strip_prefix("EXTRA-UNITS:") {
            for entry in units_raw.split_whitespace() {
                extra_units.push(PathBuf::from(entry));
            }
        } else if let Some(bt_raw) = trimmed.strip_prefix("BACKTRACE-PARITY:") {
            backtrace_override = match bt_raw.trim() {
                "enabled" => Some(BacktraceParityMode::Enabled),
                "suppressed" => Some(BacktraceParityMode::Suppressed),
                _ => {
                    return Err(OlangError::DirectiveSyntax {
                        file: file.to_path_buf(),
                        line: comment.start_line.get(),
                        raw_text: trimmed.to_owned(),
                    });
                }
            };
        } else if let Some(exit_raw) = trimmed.strip_prefix("EXPECT-EXIT:") {
            let code: i32 = exit_raw
                .trim()
                .parse()
                .map_err(|_| OlangError::DirectiveSyntax {
                    file: file.to_path_buf(),
                    line: comment.start_line.get(),
                    raw_text: trimmed.to_owned(),
                })?;
            expected_exit = ProcessExitCode::new(code);
        } else if let Some(out_raw) = trimmed.strip_prefix("EXPECT-STDOUT:") {
            expected_stdout_substrings.push(out_raw.trim().to_owned());
        } else if let Some(args_raw) = trimmed.strip_prefix("RUN-ARGS:") {
            for arg in args_raw.split_whitespace() {
                run_args.push(arg.to_owned());
            }
        }
    }

    Ok(TestHeaderDirectives {
        c_stubs,
        extra_units,
        backtrace_override,
        expected_exit,
        expected_stdout_substrings,
        run_args,
    })
}
