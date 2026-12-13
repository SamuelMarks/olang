// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comment-preserving canonical OCaml 5.5 formatter tool (`olang-fmt`).
//!
//! Wraps [`olang_syntax::format_ocaml_source_preserving_comments`] behind `--check`, `--write`,
//! and standard-output formatting modes over hexagonal [`olang_ports::fs::FsPort`] filesystems.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_syntax::format_ocaml_source_preserving_comments;

/// Execution mode of `olang-fmt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FmtMode {
    /// Emit canonically formatted OCaml source to `stdout`.
    #[default]
    EmitStdout,
    /// Rewrite input files in place on `fs` whenever formatting changes them (`--write`).
    WriteInPlace,
    /// Verify that all input files are already canonically formatted (`--check`).
    CheckFormatted,
}

/// Formats an in-memory OCaml `.ml` or `.mli` buffer while preserving `#!` shebangs and comments.
///
/// # Arguments
/// * `path` - Logical file path (`.mli` selects interface grammar, otherwise `.ml`).
/// * `source` - Raw UTF-8 OCaml source text.
///
/// # Returns
/// Canonically formatted OCaml text.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn format_ocaml_buffer(path: &Path, source: &str) -> OlangResult<String> {
    format_ocaml_source_preserving_comments(path, source)
}

/// Runs `olang-fmt` over `files` (or `stdin_fallback` when `files` is empty in `EmitStdout` mode).
///
/// # Arguments
/// * `mode` - [`FmtMode`] (`EmitStdout`, `WriteInPlace`, or `CheckFormatted`).
/// * `files` - Input `.ml` / `.mli` paths.
/// * `stdin_fallback` - Fallback buffer formatted as `<stdin>.ml` when `files.is_empty()`.
/// * `fs` - Hexagonal [`FsPort`].
///
/// # Returns
/// Formatted `stdout` text (empty for `WriteInPlace` and passing `CheckFormatted`).
///
/// # Errors
/// Returns [`OlangError::ToolGeneration`] if `--check` detects unformatted files, [`OlangError::CliUsage`]
/// if `--write`/`--check` has zero files, or [`OlangError`] on I/O or syntax errors.
pub fn execute_fmt(
    mode: FmtMode,
    files: &[PathBuf],
    stdin_fallback: &str,
    fs: &dyn FsPort,
) -> OlangResult<String> {
    if files.is_empty() {
        if mode != FmtMode::EmitStdout {
            return Err(OlangError::CliUsage {
                tool: "olang-fmt",
                message: String::from("--check and --write require at least one input file"),
            });
        }
        return format_ocaml_buffer(Path::new("<stdin>.ml"), stdin_fallback);
    }

    let mut stdout = String::new();
    for path in files {
        let raw = fs.read_to_string(path)?;
        let formatted = format_ocaml_buffer(path, &raw)?;
        match mode {
            FmtMode::EmitStdout => {
                stdout.push_str(&formatted);
            }
            FmtMode::WriteInPlace => {
                if formatted != raw {
                    fs.write_bytes(path, formatted.as_bytes())?;
                }
            }
            FmtMode::CheckFormatted => {
                if formatted != raw {
                    return Err(OlangError::ToolGeneration {
                        tool: "olang-fmt",
                        path: path.clone(),
                        line: 1,
                        column: 1,
                        reason: String::from("file is not canonically formatted (--check)"),
                    });
                }
            }
        }
    }
    Ok(stdout)
}
