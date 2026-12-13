// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5.2 source preprocessor (`-E`): BOM/CRLF/shebang normalization, `-pp` filtering, and `#line` validation.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::process::{CommandSpec, ProcessPort, merge_essential_host_env};
use olang_types::{modes::TimeoutMillis, span::LineNumber};

use crate::source_map::SourceMap;

/// Configuration options for the `olang-fc1 -E` preprocessing stage.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreprocessConfig {
    /// Optional external `-pp` command (`[program, arg1, ...]`) invoked before `#line` scanning.
    pub external_pp: Option<Vec<String>>,
}

/// Output produced by [`preprocess_source`]: normalized UTF-8 text and its populated [`SourceMap`].
#[derive(Clone, Debug)]
pub struct PreprocessedUnit {
    /// UTF-8 BOM-stripped, LF-normalized OCaml source text.
    pub text: String,
    /// [`SourceMap`] containing physical line starts and validated `# <line> "<file>"` anchors.
    pub source_map: SourceMap,
}

/// Parses a single column-1 line to check if it is an OCaml `# <digits> "<filename>"` line directive.
///
/// Lines that do not begin with `#` followed by horizontal whitespace (`' '` or `'\t'`) at column 1
/// are treated as ordinary OCaml source lines (such as `#poly_var` patterns) and return `Ok(None)`.
///
/// # Arguments
/// * `file` - Source file path for error reporting.
/// * `phys_line` - 1-based physical line number of `line_text`.
/// * `line_text` - Single LF-stripped source line.
///
/// # Returns
/// `Ok(Some((logical_line, logical_path)))` for valid `#line` directives, or `Ok(None)` for ordinary lines.
///
/// # Errors
/// Returns [`OlangError::Preprocess`] if `# ` at column 1 has an invalid/zero line number or malformed quotes.
pub fn parse_line_directive(
    file: &Path,
    phys_line: LineNumber,
    line_text: &str,
) -> OlangResult<Option<(LineNumber, PathBuf)>> {
    let rest = if let Some(after_space) = line_text.strip_prefix("# ") {
        after_space.trim()
    } else if let Some(after_tab) = line_text.strip_prefix("#\t") {
        after_tab.trim()
    } else {
        return Ok(None);
    };

    let digits_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return Err(OlangError::Preprocess {
            file: file.to_path_buf(),
            line: phys_line.get(),
            message: String::from("expected positive decimal line number after '#' at column 1"),
        });
    }

    let digits_slice = rest.get(..digits_len).unwrap_or_default();
    let parsed_num: usize = digits_slice.parse().map_err(|_| OlangError::Preprocess {
        file: file.to_path_buf(),
        line: phys_line.get(),
        message: format!("line directive number '{digits_slice}' overflowed usize"),
    })?;
    let logical_line = LineNumber::new(parsed_num).map_err(|_| OlangError::Preprocess {
        file: file.to_path_buf(),
        line: phys_line.get(),
        message: String::from("line directive number must be >= 1"),
    })?;

    let tail = rest.get(digits_len..).unwrap_or_default().trim();
    if tail.is_empty() {
        return Ok(Some((logical_line, file.to_path_buf())));
    }

    let Some(unquoted) = tail.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(OlangError::Preprocess {
            file: file.to_path_buf(),
            line: phys_line.get(),
            message: format!("expected quoted filename in #line directive, got '{tail}'"),
        });
    };
    if unquoted.is_empty() || unquoted.contains('"') {
        return Err(OlangError::Preprocess {
            file: file.to_path_buf(),
            line: phys_line.get(),
            message: String::from("#line directive filename must be non-empty and unescaped"),
        });
    }

    Ok(Some((logical_line, PathBuf::from(unquoted))))
}

/// Runs an external `-pp` command on `file` via `runner`, returning its UTF-8 standard output.
///
/// # Arguments
/// * `file` - Input `.ml` or `.mli` file passed as the final argument to the `-pp` command.
/// * `pp_argv` - Non-empty `-pp` command and flags slice.
/// * `runner` - [`ProcessPort`] implementation executing the subprocess.
///
/// # Returns
/// UTF-8 stdout emitted by the external preprocessor.
///
/// # Errors
/// Returns [`OlangError::Preprocess`], [`OlangError::ProcessNonZeroExit`], or [`OlangError::Utf8`] on failure.
fn run_external_pp(
    file: &Path,
    pp_argv: &[String],
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let Some((prog, extra)) = pp_argv.split_first() else {
        return Err(OlangError::Preprocess {
            file: file.to_path_buf(),
            line: 1,
            message: String::from("-pp preprocessor command list must not be empty"),
        });
    };
    let mut args: Vec<OsString> = extra.iter().map(OsString::from).collect();
    args.push(file.as_os_str().to_owned());
    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: PathBuf::from(prog),
        args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::TEN_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: PathBuf::from(prog),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    out.stdout_utf8()
}

/// Extracts a leading `#!...` interpreter shebang line at byte 0 (after optional UTF-8 BOM `\u{FEFF}`).
///
/// # Arguments
/// * `raw_source` - Raw UTF-8 source text.
///
/// # Returns
/// `Some(shebang_line)` (without trailing `\r` or `\n`) if `raw_source` starts with `#!`, or `None`.
#[must_use]
pub fn extract_leading_shebang(raw_source: &str) -> Option<&str> {
    let without_bom = raw_source.strip_prefix('\u{FEFF}').unwrap_or(raw_source);
    if !without_bom.starts_with("#!") {
        return None;
    }
    let first_line = without_bom.split('\n').next().unwrap_or(without_bom);
    Some(first_line.strip_suffix('\r').unwrap_or(first_line))
}

/// Strips a leading `#!...` shebang line from LF-normalized text while keeping its `\n` so line numbers stay aligned.
///
/// # Arguments
/// * `lf_source` - BOM-stripped, LF-normalized source text.
///
/// # Returns
/// Source text with any leading `#!...` characters before `\n` replaced by an empty first line.
fn strip_leading_shebang(lf_source: &str) -> String {
    if lf_source.starts_with("#!") {
        lf_source.find('\n').map_or_else(String::new, |nl_idx| {
            lf_source.get(nl_idx..).unwrap_or_default().to_owned()
        })
    } else {
        lf_source.to_owned()
    }
}

/// Normalizes `raw_source` (BOM + CRLF + `#!` shebang), optionally runs `-pp`, validates `#line` directives, and builds [`SourceMap`].
///
/// # Arguments
/// * `file` - Source `.ml` or `.mli` path.
/// * `raw_source` - Raw UTF-8 text read from `file`.
/// * `config` - [`PreprocessConfig`] controlling optional `-pp` invocation.
/// * `runner` - Optional [`ProcessPort`] required when `config.external_pp.is_some()`.
///
/// # Returns
/// Validated [`PreprocessedUnit`].
///
/// # Errors
/// Returns [`OlangError::Preprocess`] or subprocess errors on malformed `#line` directives or `-pp` failures.
pub fn preprocess_source(
    file: &Path,
    raw_source: &str,
    config: &PreprocessConfig,
    runner: Option<&dyn ProcessPort>,
) -> OlangResult<PreprocessedUnit> {
    let filtered = if let Some(pp_cmd) = &config.external_pp {
        let Some(proc_port) = runner else {
            return Err(OlangError::Preprocess {
                file: file.to_path_buf(),
                line: 1,
                message: String::from(
                    "ProcessPort required when external -pp filter is configured",
                ),
            });
        };
        run_external_pp(file, pp_cmd, proc_port)?
    } else {
        raw_source.to_owned()
    };

    let without_bom = filtered.strip_prefix('\u{FEFF}').unwrap_or(&filtered);
    let crlf = String::from_utf8_lossy(&[0x0D_u8, 0x0A_u8]);
    let lf = String::from_utf8_lossy(&[0x0A_u8]);
    let lf_normalized = without_bom.replace(crlf.as_ref(), lf.as_ref());
    let normalized = strip_leading_shebang(&lf_normalized);

    let mut source_map = SourceMap::new(file, &normalized);
    let mut phys_line = LineNumber::ONE;
    for line_text in normalized.split('\n') {
        if let Some((logical_line, logical_file)) =
            parse_line_directive(file, phys_line, line_text)?
        {
            source_map.register_line_directive(phys_line, logical_line, logical_file);
        }
        phys_line = phys_line.increment();
    }

    Ok(PreprocessedUnit {
        text: normalized,
        source_map,
    })
}
