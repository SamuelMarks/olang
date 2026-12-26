// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% documentation coverage auditor for POSIX `/bin/sh` (`*.sh`) scripts.
//!
//! Enforces `# @file` / `# @module` / `# @description` headers, `# @arg` / `# @noargs` / `# @return` /
//! `# @error` function tags, and zero stray top-level imperative statements.

use std::collections::BTreeSet;
use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Strips single-quoted `'...'` spans and `#` comments from a single shell code line for positional-arg scanning.
///
/// # Arguments
/// * `line` - Raw shell line inside a function body.
///
/// # Returns
/// Sanitized code string with single-quoted literals and trailing `#` comments removed.
fn strip_single_quotes_and_comments(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_single = false;
    let mut in_double = false;
    for ch in line.chars() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
            out.push(ch);
        } else if ch == '#' && !in_single && !in_double {
            break;
        } else if !in_single {
            out.push(ch);
        }
    }
    out
}

/// Scans a shell function body (skipping single-quoted here-docs `<<'EOF'`) for referenced positional params.
///
/// # Arguments
/// * `body_lines` - Slice of raw lines inside `<fn_name>() { ... }`.
///
/// # Returns
/// Pair `(referenced_arg_tokens, calls_die_olang_error)` where tokens are `"$1"`..`"$9"` or `"$@"`.
fn scan_shell_fn_body_usage(body_lines: &[&str]) -> (BTreeSet<String>, bool) {
    let mut args = BTreeSet::new();
    let mut calls_die = false;
    let mut heredoc_end: Option<String> = None;

    for &raw in body_lines {
        let trimmed = raw.trim();
        if let Some(delim) = &heredoc_end {
            if trimmed == delim {
                heredoc_end = None;
            }
            continue;
        }
        if let Some((_, after_hd)) = trimmed
            .split_once("<<'")
            .or_else(|| trimmed.split_once("<< '"))
            && let Some((delim, _)) = after_hd.split_once('\'')
        {
            heredoc_end = Some(delim.to_owned());
        }
        let code = strip_single_quotes_and_comments(trimmed);
        if code.contains("die_olang_error") {
            calls_die = true;
        }
        let bytes = code.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b != b'$' {
                continue;
            }
            if let Some(&next) = bytes.get(i.saturating_add(1)) {
                if next.is_ascii_digit() && next != b'0' {
                    args.insert(format!("${}", char::from(next)));
                } else if next == b'@' || next == b'*' {
                    args.insert(String::from("$@"));
                } else if next == b'{'
                    && let Some(&d) = bytes.get(i.saturating_add(2))
                    && d.is_ascii_digit()
                    && d != b'0'
                    && bytes.get(i.saturating_add(3)) == Some(&b'}')
                {
                    args.insert(format!("${}", char::from(d)));
                }
            }
        }
    }
    (args, calls_die)
}

/// Parses `<name>() {` from a column-0 shell line if present.
///
/// # Arguments
/// * `line` - Raw line from a `.sh` script.
///
/// # Returns
/// `Some(fn_name)` when `line` declares a column-0 POSIX shell function `<name>() {`.
fn parse_shell_fn_header(line: &str) -> Option<&str> {
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let (before_parens, after_parens) = line.split_once("()")?;
    let name = before_parens.trim();
    let valid_name =
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if valid_name && after_parens.trim() == "{" {
        Some(name)
    } else {
        None
    }
}

/// Validates a shell function's preceding `#` documentation block against its body usage.
///
/// # Arguments
/// * `path` - Shell script path.
/// * `fn_name` - Function identifier.
/// * `doc_lines` - Contiguous preceding `#` comment lines.
/// * `body_lines` - Lines inside `<fn_name>() { ... }`.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if prose, `@arg`/`@noargs`, `@return`/`@stdout`, or `@error` is missing.
fn verify_shell_fn_doc(
    path: &Path,
    fn_name: &str,
    doc_lines: &[&str],
    body_lines: &[&str],
) -> OlangResult<()> {
    if doc_lines.is_empty() {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name.to_owned(),
            missing_element: String::from("shell function missing preceding '#' doc block"),
        });
    }
    let has_summary_prose = doc_lines.iter().any(|l| {
        let body = l.trim().trim_start_matches('#').trim();
        !body.is_empty() && !body.starts_with('@') && !body.starts_with("SPDX-")
    });
    if !has_summary_prose {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name.to_owned(),
            missing_element: String::from("shell function doc block missing summary prose"),
        });
    }

    let doc_joined = doc_lines.join("\n");
    let (used_args, calls_die) = scan_shell_fn_body_usage(body_lines);
    if used_args.is_empty() {
        if !doc_joined.contains("@noargs") {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "argument",
                item_name: fn_name.to_owned(),
                missing_element: String::from(
                    "parameterless shell function missing '# @noargs' tag",
                ),
            });
        }
    } else {
        for arg_tok in &used_args {
            let needle = format!("@arg {arg_tok}");
            if !doc_joined.contains(&needle) {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "argument",
                    item_name: fn_name.to_owned(),
                    missing_element: format!(
                        "shell positional argument `{arg_tok}` missing '# {needle}' doc entry"
                    ),
                });
            }
        }
    }

    if !doc_joined.contains("@return") && !doc_joined.contains("@stdout") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "return",
            item_name: fn_name.to_owned(),
            missing_element: String::from("shell function missing '# @return' or '# @stdout' tag"),
        });
    }

    if calls_die && !doc_joined.contains("@error") && fn_name != "die_olang_error" {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name.to_owned(),
            missing_element: String::from(
                "fallible shell function calling die_olang_error missing '# @error' tag",
            ),
        });
    }
    Ok(())
}

/// Checks whether a top-level (outside function) shell line is an allowed declaration or entrypoint guard.
///
/// # Arguments
/// * `trimmed` - Trimmed top-level line.
///
/// # Returns
/// `true` if allowed at top level of a modular `.sh` script.
fn is_allowed_toplevel_shell_line(trimmed: &str) -> bool {
    if trimmed.is_empty()
        || trimmed == "set -eu"
        || trimmed == "fi"
        || trimmed == "main \"$@\""
        || trimmed.starts_with("if [ \"${OLANG_SH_SOURCE_ONLY:-0}\"")
    {
        return true;
    }
    if let Some((lhs, _)) = trimmed.split_once('=') {
        return !lhs.is_empty()
            && lhs
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    }
    false
}

/// Audits a POSIX `/bin/sh` script (`*.sh`) for 100% file, module, function, argument, return, and error docs.
///
/// # Arguments
/// * `path` - Path of the `.sh` file.
/// * `source` - UTF-8 shell script source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on missing module headers, function tags, or stray top-level code.
pub fn audit_shell_source(path: &Path, source: &str) -> OlangResult<()> {
    let lines: Vec<&str> = source.lines().collect();
    let header_window: String = lines
        .iter()
        .take(15)
        .copied()
        .collect::<Vec<&str>>()
        .join("\n");
    for required_tag in ["@file", "@module", "@description"] {
        if !header_window.contains(required_tag) {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "file",
                item_name: path.display().to_string(),
                missing_element: format!(
                    "shell script missing '# {required_tag}' banner tag within first 15 lines"
                ),
            });
        }
    }

    let mut pending_docs: Vec<&str> = Vec::new();
    let mut in_multiline_ifs = false;
    let mut idx: usize = 0;
    while let Some(&line) = lines.get(idx) {
        let trimmed = line.trim();
        if in_multiline_ifs {
            if trimmed.ends_with('\'') {
                in_multiline_ifs = false;
            }
            idx = idx.saturating_add(1);
            continue;
        }
        if trimmed.starts_with("IFS='")
            && !trimmed.strip_prefix("IFS='").unwrap_or("").contains('\'')
        {
            in_multiline_ifs = true;
            pending_docs.clear();
            idx = idx.saturating_add(1);
            continue;
        }
        if trimmed.starts_with('#') {
            pending_docs.push(trimmed);
            idx = idx.saturating_add(1);
            continue;
        }
        if let Some(fn_name) = parse_shell_fn_header(line) {
            let body_start = idx.saturating_add(1);
            let mut end_idx = body_start;
            let mut found_close = false;
            while let Some(&bline) = lines.get(end_idx) {
                if bline == "}" {
                    found_close = true;
                    break;
                }
                end_idx = end_idx.saturating_add(1);
            }
            if !found_close {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "function",
                    item_name: fn_name.to_owned(),
                    missing_element: String::from(
                        "unclosed shell function body (missing column-0 '}')",
                    ),
                });
            }
            let body_slice = lines.get(body_start..end_idx).unwrap_or(&[]);
            verify_shell_fn_doc(path, fn_name, &pending_docs, body_slice)?;
            pending_docs.clear();
            idx = end_idx.saturating_add(1);
            continue;
        }
        pending_docs.clear();
        if !is_allowed_toplevel_shell_line(trimmed) {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "module",
                item_name: path.display().to_string(),
                missing_element: format!(
                    "top-level imperative shell statement '{trimmed}' must reside inside a documented function"
                ),
            });
        }
        idx = idx.saturating_add(1);
    }
    Ok(())
}
