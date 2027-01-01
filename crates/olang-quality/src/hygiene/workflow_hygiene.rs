// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! GitHub Actions workflow (`.github/workflows/*.{yml,yaml}`) hygiene auditor.
//!
//! Prevents two classes of cross-platform release CI failures:
//! 1. `Binaryen` `wasm-opt --all-features` / `-all` / `--enable-compact-imports`, which rewrites
//!    `WebAssembly` Section 2 (`IMPORT`) with unstandardized `0x7E`/`0x7F` compact-import groups
//!    rejected by default in `Wasmtime` and `V8`.
//! 2. Uppercase GitHub Actions `env:` keys (`PLATFORM`, `PATH`, `SYSTEMROOT`, etc.) that collide
//!    case-insensitively with mixed-case Windows OS or `vcvarsall.bat` (`ilammy/msvc-dev-cmd`)
//!    environment keys (`Platform`, `Path`, `SystemRoot`), preserving the mixed-case key in the
//!    Win32 environment block and triggering `unbound variable` errors under Git Bash `set -u`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Uppercase `env:` keys paired with the mixed-case Windows/MSVC environment keys they collide with.
const WINDOWS_CASE_COLLIDING_ENV_KEYS: [(&str, &str); 8] = [
    ("PLATFORM", "Platform"),
    ("PATH", "Path"),
    ("SYSTEMROOT", "SystemRoot"),
    ("SYSTEMDRIVE", "SystemDrive"),
    ("COMSPEC", "ComSpec"),
    ("WINDIR", "windir"),
    ("PROGRAMDATA", "ProgramData"),
    ("COMMANDPROMPTTYPE", "CommandPromptType"),
];

/// `Binaryen` `wasm-opt` CLI flags forbidden in CI workflows because they emit unstandardized `0x7E`/`0x7F` compact imports.
const FORBIDDEN_WASM_OPT_FLAGS: [&str; 3] = ["--all-features", "-all", "--enable-compact-imports"];

/// Checks whether a normalized repository-relative path points to a `.github/workflows/*.{yml,yaml}` file.
///
/// # Arguments
/// * `rel_str` - Forward-slash repository-relative path string.
///
/// # Returns
/// `true` if `rel_str` starts with `".github/workflows/"` and ends in `.yml` or `.yaml`.
#[must_use]
pub fn is_github_workflow_rel_path(rel_str: &str) -> bool {
    if !rel_str.starts_with(".github/workflows/") {
        return false;
    }
    crate::has_ascii_ext(rel_str, "yml") || crate::has_ascii_ext(rel_str, "yaml")
}

/// Splits a trimmed workflow line into whitespace- and punctuation-delimited CLI tokens.
///
/// # Arguments
/// * `trimmed` - Trimmed non-comment line from a workflow file.
///
/// # Returns
/// Iterator over non-empty CLI tokens stripped of quotes, brackets, commas, and parentheses.
fn split_workflow_tokens(trimmed: &str) -> impl Iterator<Item = &str> {
    trimmed
        .split(|c: char| {
            c.is_ascii_whitespace() || matches!(c, '"' | '\'' | ',' | '[' | ']' | '(' | ')')
        })
        .filter(|tok| !tok.is_empty())
}

/// Reports whether `trimmed` invokes `wasm-opt` directly or via a `<dir>/wasm-opt` path.
///
/// # Arguments
/// * `trimmed` - Trimmed non-comment workflow line.
///
/// # Returns
/// `true` if any token names `wasm-opt` or contains `"/wasm-opt"`.
fn contains_wasm_opt_token(trimmed: &str) -> bool {
    split_workflow_tokens(trimmed).any(|tok| tok == "wasm-opt" || tok.contains("/wasm-opt"))
}

/// Rejects forbidden `Binaryen` `wasm-opt` feature flags on a workflow command line.
///
/// # Arguments
/// * `path` - Workflow file path for diagnostics.
/// * `line_no` - 1-based physical line number.
/// * `trimmed` - Trimmed workflow command line.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] if `trimmed` contains `--all-features`, `-all`, or `--enable-compact-imports`.
fn check_wasm_opt_tokens(path: &Path, line_no: usize, trimmed: &str) -> OlangResult<()> {
    for tok in split_workflow_tokens(trimmed) {
        if FORBIDDEN_WASM_OPT_FLAGS.contains(&tok) {
            return Err(OlangError::CodeHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: format!(
                    "forbidden Binaryen wasm-opt flag '{tok}'; pass explicit Wasm 3.0 '--enable-*' flags with '--disable-compact-imports' so Section 2 imports remain Wasmtime/V8-compatible"
                ),
            });
        }
    }
    Ok(())
}

/// Audits a GitHub Actions `.yml`/`.yaml` workflow for Windows `env:` case collisions and `wasm-opt` compact-import flags.
///
/// # Arguments
/// * `path` - Path to the `.github/workflows/*.{yml,yaml}` file.
/// * `source` - UTF-8 YAML workflow contents.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on any case-colliding Windows/MSVC `env:` key or forbidden `wasm-opt` flag.
pub fn audit_github_workflow_hygiene(path: &Path, source: &str) -> OlangResult<()> {
    let mut env_block_indent: Option<usize> = None;
    let mut in_wasm_opt_cmd = false;

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if let Some(env_indent) = env_block_indent {
            if indent <= env_indent {
                env_block_indent = None;
            } else if let Some((raw_key, _)) = trimmed.split_once(':') {
                let key = raw_key.trim();
                if let Some(&(bad_key, win_key)) = WINDOWS_CASE_COLLIDING_ENV_KEYS
                    .iter()
                    .find(|&&(bad, _)| bad == key)
                {
                    return Err(OlangError::CodeHygieneViolation {
                        file: path.to_path_buf(),
                        line: line_no,
                        construct: format!(
                            "GitHub Actions env key '{bad_key}' collides case-insensitively with Windows/MSVC '{win_key}' and triggers unbound-variable errors under bash 'set -u'; use an 'OLANG_*' key"
                        ),
                    });
                }
            }
        }

        if trimmed == "env:" {
            env_block_indent = Some(indent);
        }

        let mentions_wasm_opt = contains_wasm_opt_token(trimmed);
        if in_wasm_opt_cmd || mentions_wasm_opt {
            check_wasm_opt_tokens(path, line_no, trimmed)?;
            in_wasm_opt_cmd = trimmed.ends_with('\\');
        }
    }
    Ok(())
}
