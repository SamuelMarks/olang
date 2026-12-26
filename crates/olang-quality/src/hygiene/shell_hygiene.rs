// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! POSIX `/bin/sh` (`*.sh`) hygiene auditor.
//!
//! Enforces `#!/bin/sh`, `set -eu`, quoted `"${var}"` expansions, `CDPATH='' cd --`,
//! zero `eval` / backticks, and unified `die_olang_error` dispatch.

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Checks a single shell code line (outside here-docs) for backticks, unquoted `$`, `eval`, or bare `cd`.
///
/// # Arguments
/// * `path` - Shell script path.
/// * `line_no` - 1-based line number.
/// * `line` - Raw line text.
/// * `in_die_fn` - Whether this line resides inside `die_olang_error()`.
///
/// # Errors
/// Returns [`OlangError::ShellHygieneViolation`] on any forbidden construct.
fn audit_shell_code_line(
    path: &Path,
    line_no: usize,
    line: &str,
    in_die_fn: bool,
) -> OlangResult<()> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut unquoted_code = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut idx: usize = 0;

    while let Some(&ch) = chars.get(idx) {
        if escaped {
            escaped = false;
            idx = idx.saturating_add(1);
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            idx = idx.saturating_add(1);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            idx = idx.saturating_add(1);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            idx = idx.saturating_add(1);
            continue;
        }
        if ch == '#' && !in_single && !in_double {
            break;
        }
        if ch == '`' && !in_single {
            return Err(OlangError::ShellHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: String::from(
                    "forbidden backtick command substitution '`...`'; use $(...)",
                ),
            });
        }
        if ch == '$' && !in_single && !in_double {
            let next_ch = chars.get(idx.saturating_add(1)).copied();
            if next_ch != Some('(') {
                return Err(OlangError::ShellHygieneViolation {
                    file: path.to_path_buf(),
                    line: line_no,
                    construct: String::from(
                        "unquoted '$' parameter/variable expansion; wrap in double quotes",
                    ),
                });
            }
        }
        if !in_single && !in_double {
            unquoted_code.push(ch);
        }
        idx = idx.saturating_add(1);
    }

    let trimmed = unquoted_code.trim();
    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_ascii_whitespace() || c == ';' || c == '(' || c == ')')
        .filter(|s| !s.is_empty())
        .collect();

    if tokens.contains(&"eval") {
        return Err(OlangError::ShellHygieneViolation {
            file: path.to_path_buf(),
            line: line_no,
            construct: String::from("forbidden 'eval' command"),
        });
    }

    for (ti, &tok) in tokens.iter().enumerate() {
        if tok == "cd" {
            let has_cdpath = ti
                .checked_sub(1)
                .and_then(|p| tokens.get(p))
                .is_some_and(|prev| prev.starts_with("CDPATH="));
            let has_double_dash = tokens.get(ti.saturating_add(1)) == Some(&"--");
            if !has_cdpath || !has_double_dash {
                return Err(OlangError::ShellHygieneViolation {
                    file: path.to_path_buf(),
                    line: line_no,
                    construct: String::from("bare 'cd' forbidden; use \"CDPATH='' cd -- <dir>\""),
                });
            }
        }
        if tok == "exit" && !in_die_fn {
            let arg = tokens.get(ti.saturating_add(1)).copied().unwrap_or("");
            if arg != "0" {
                return Err(OlangError::ShellHygieneViolation {
                    file: path.to_path_buf(),
                    line: line_no,
                    construct: String::from(
                        "raw non-zero 'exit' outside die_olang_error; route failures via die_olang_error",
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Audits a POSIX `/bin/sh` script (`*.sh`) for strict safety, quoting, and unified error handling.
///
/// # Arguments
/// * `path` - Path of the `.sh` file.
/// * `source` - UTF-8 shell script source text.
///
/// # Errors
/// Returns [`OlangError::ShellHygieneViolation`] on missing `#!/bin/sh`, missing `set -eu`, or banned constructs.
pub fn audit_shell_hygiene(path: &Path, source: &str) -> OlangResult<()> {
    let lines: Vec<&str> = source.lines().collect();
    let first_line = lines.first().copied().unwrap_or("").trim();
    if first_line != "#!/bin/sh" && first_line != "#!/usr/bin/env sh" {
        return Err(OlangError::ShellHygieneViolation {
            file: path.to_path_buf(),
            line: 1,
            construct: String::from(
                "shell script must start with '#!/bin/sh' or '#!/usr/bin/env sh'",
            ),
        });
    }

    let has_set_eu = lines.iter().any(|l| l.trim() == "set -eu");
    if !has_set_eu {
        return Err(OlangError::ShellHygieneViolation {
            file: path.to_path_buf(),
            line: 1,
            construct: String::from("shell script missing top-level 'set -eu'"),
        });
    }

    let mut heredoc_end: Option<String> = None;
    let mut in_multiline_ifs = false;
    let mut in_die_fn = false;

    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx.saturating_add(1);
        let trimmed = raw_line.trim();

        if let Some(delim) = &heredoc_end {
            if trimmed == delim {
                heredoc_end = None;
            }
            continue;
        }
        if in_multiline_ifs {
            if trimmed.ends_with('\'') {
                in_multiline_ifs = false;
            }
            continue;
        }
        if trimmed.starts_with("IFS='")
            && !trimmed.strip_prefix("IFS='").unwrap_or("").contains('\'')
        {
            in_multiline_ifs = true;
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if raw_line.starts_with("die_olang_error()") {
            in_die_fn = true;
            continue;
        }
        if raw_line == "}" {
            in_die_fn = false;
            continue;
        }

        if let Some((before_hd, after_hd)) = raw_line
            .split_once("<<'")
            .or_else(|| raw_line.split_once("<< '"))
            && let Some((delim, _)) = after_hd.split_once('\'')
        {
            heredoc_end = Some(delim.to_owned());
            audit_shell_code_line(path, line_no, before_hd, in_die_fn)?;
            continue;
        }

        audit_shell_code_line(path, line_no, raw_line, in_die_fn)?;
    }
    Ok(())
}
