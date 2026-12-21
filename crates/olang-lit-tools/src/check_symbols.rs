// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Symbol resolution dump verifier (`check-symbols`, cf. LLVM Flang `test_symbols.py`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::{modes::TimeoutMillis, paths::NonEmptyText};

use crate::comment_lexer::extract_top_level_comments;

/// Expected symbol definition or reference record parsed from `(* DEF: ... *)` or `(* REF: ... *)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolExpectation {
    /// Symbol label or coordinate key used in error reporting.
    pub label: NonEmptyText,
    /// Expected canonical substring in `olang-fc1 -fdebug-dump-symbols` output.
    pub expected_entry: NonEmptyText,
}

/// Extracts `(* DEF: ... *)` and `(* REF: ... *)` symbol expectations from an OCaml source file.
///
/// # Arguments
/// * `file` - Source file path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Ordered list of [`SymbolExpectation`] records.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if a `DEF:` or `REF:` comment has an empty payload.
pub fn parse_symbol_expectations(file: &Path, source: &str) -> OlangResult<Vec<SymbolExpectation>> {
    let comments = extract_top_level_comments(file, source)?;
    let mut out = Vec::new();

    for comment in comments {
        let trimmed = comment.body.trim();
        let payload_opt = trimmed
            .strip_prefix("DEF:")
            .or_else(|| trimmed.strip_prefix("REF:"));
        if let Some(payload) = payload_opt {
            let entry =
                NonEmptyText::new(payload.trim()).map_err(|_| OlangError::DirectiveSyntax {
                    file: file.to_path_buf(),
                    line: comment.start_line.get(),
                    raw_text: trimmed.to_owned(),
                })?;
            let key_raw = entry
                .as_str()
                .split(':')
                .next()
                .map_or(entry.as_str(), str::trim);
            let label = NonEmptyText::new(key_raw)?;
            out.push(SymbolExpectation {
                label,
                expected_entry: entry,
            });
        }
    }
    Ok(out)
}

/// Runs `olang-fc1 -fdebug-dump-symbols` and checks all `DEF:` / `REF:` expectations.
///
/// # Arguments
/// * `source_path` - Path to the `.ml` or `.mli` file under test.
/// * `olang_fc1_bin` - Path to the `olang-fc1` executable.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] or [`OlangError::SymbolDumpMismatch`] on failure.
pub fn run_check_symbols(
    source_path: &Path,
    olang_fc1_bin: &Path,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let source = fs.read_to_string(source_path)?;
    let expectations = parse_symbol_expectations(source_path, &source)?;

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: olang_fc1_bin.to_path_buf(),
        args: vec![
            OsString::from("-fdebug-dump-symbols"),
            source_path.as_os_str().to_owned(),
        ],
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let output = runner.run_command(&spec)?;
    if !output.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: olang_fc1_bin.to_path_buf(),
            exit_code: output.exit_code.raw_code(),
            stderr: output.stderr_utf8()?,
        });
    }

    let stdout = output.stdout_utf8()?;
    for item in &expectations {
        if !stdout.contains(item.expected_entry.as_str()) {
            return Err(OlangError::SymbolDumpMismatch {
                file: source_path.to_path_buf(),
                symbol: item.label.as_str().to_owned(),
                expected: item.expected_entry.as_str().to_owned(),
                actual: stdout,
            });
        }
    }
    Ok(())
}
