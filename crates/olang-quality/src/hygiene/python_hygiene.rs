// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Python (`*.py`) strong-typing, unified-`OlangLitError`, and zero-pragma hygiene auditor.
//!
//! Enforces `from __future__ import annotations`, full parameter/return typing, zero `Any`,
//! zero suppression pragmas, and single-error `OlangLitError` raising.

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Reports whether `path` is a `pytest` `test_*.py` module allowed to use `assert` statements.
///
/// # Arguments
/// * `path` - Python file path.
///
/// # Returns
/// `true` iff the file basename starts with `"test_"` and ends with `".py"`.
fn is_python_pytest_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.starts_with("test_") && crate::has_ascii_ext(name, "py"))
}

/// Collects a single-line or multi-line Python `def` / `async def` signature header.
///
/// # Arguments
/// * `lines` - Full Python file lines.
/// * `start_idx` - 0-based line index of `def` / `async def`.
///
/// # Returns
/// Combined single-line header string without `#` comments.
fn collect_py_fn_header(lines: &[&str], start_idx: usize) -> String {
    let mut combined = String::new();
    let mut depth: i32 = 0;
    let mut cur = start_idx;
    while let Some(&raw) = lines.get(cur) {
        let code = raw.split('#').next().unwrap_or("").trim();
        if !combined.is_empty() {
            combined.push(' ');
        }
        combined.push_str(code);
        for b in code.bytes() {
            if b == b'(' || b == b'[' {
                depth = depth.saturating_add(1);
            } else if b == b')' || b == b']' {
                depth = depth.saturating_sub(1);
            }
        }
        if depth <= 0 && code.ends_with(':') {
            break;
        }
        cur = cur.saturating_add(1);
    }
    combined
}

/// Verifies that every non-`self`/`cls` parameter in `params_src` carries a `: Type` annotation
/// and none uses `Any`.
///
/// # Arguments
/// * `path` - Python file path.
/// * `line_no` - 1-based line number of `def`.
/// * `fn_name` - Function identifier.
/// * `params_src` - Substring inside `def name(...):`.
///
/// # Errors
/// Returns [`OlangError::PythonHygieneViolation`] on missing parameter annotations or `Any`.
fn verify_py_param_annotations(
    path: &Path,
    line_no: usize,
    fn_name: &str,
    params_src: &str,
) -> OlangResult<()> {
    let mut chunks = Vec::new();
    let mut depth: i32 = 0;
    let mut start: usize = 0;
    for (idx, ch) in params_src.char_indices() {
        if ch == '(' || ch == '[' {
            depth = depth.saturating_add(1);
        } else if ch == ')' || ch == ']' {
            depth = depth.saturating_sub(1);
        } else if ch == ',' && depth == 0 {
            chunks.push(params_src.get(start..idx).unwrap_or(""));
            start = idx.saturating_add(1);
        }
    }
    chunks.push(params_src.get(start..).unwrap_or(""));

    for raw in chunks {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "*" || trimmed == "/" {
            continue;
        }
        let no_default = trimmed.split('=').next().unwrap_or("").trim();
        if no_default == "self" || no_default == "cls" {
            continue;
        }
        let Some((param_lhs, param_ty)) = no_default.split_once(':') else {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: format!(
                    "parameter '{no_default}' in function '{fn_name}' lacks a ': Type' annotation"
                ),
            });
        };
        if param_ty
            .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
            .any(|tok| tok == "Any")
        {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: format!(
                    "parameter '{}' in function '{fn_name}' uses banned type 'Any'",
                    param_lhs.trim()
                ),
            });
        }
    }
    Ok(())
}

/// Verifies a Python `def` / `async def` signature at `idx` for full parameter and return typing.
///
/// # Arguments
/// * `path` - Python file path.
/// * `lines` - Full Python file lines.
/// * `idx` - 0-based line index of `def` / `async def`.
///
/// # Errors
/// Returns [`OlangError::PythonHygieneViolation`] if `-> ReturnType` or `: ParamType` is missing or uses `Any`.
fn audit_py_def_signature_hygiene(path: &Path, lines: &[&str], idx: usize) -> OlangResult<()> {
    let line_no = idx.saturating_add(1);
    let header = collect_py_fn_header(lines, idx);
    let after_kw = header
        .strip_prefix("async def ")
        .or_else(|| header.strip_prefix("def "))
        .unwrap_or(&header);
    let Some((raw_name, after_open)) = after_kw.split_once('(') else {
        return Err(OlangError::PythonHygieneViolation {
            file: path.to_path_buf(),
            line: line_no,
            construct: String::from("malformed Python def header"),
        });
    };
    let fn_name = raw_name.trim();
    let Some((params_src, after_close)) = after_open.rsplit_once(')') else {
        return Err(OlangError::PythonHygieneViolation {
            file: path.to_path_buf(),
            line: line_no,
            construct: format!("unclosed parameter list in function '{fn_name}'"),
        });
    };
    verify_py_param_annotations(path, line_no, fn_name, params_src)?;

    let Some((_, ret_raw)) = after_close.split_once("->") else {
        return Err(OlangError::PythonHygieneViolation {
            file: path.to_path_buf(),
            line: line_no,
            construct: format!("function '{fn_name}' lacks an explicit '-> ReturnType' annotation"),
        });
    };
    let ret_ty = ret_raw.trim().trim_end_matches(':').trim();
    let uses_any = ret_ty
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .any(|tok| tok == "Any");
    if ret_ty.is_empty() || uses_any {
        return Err(OlangError::PythonHygieneViolation {
            file: path.to_path_buf(),
            line: line_no,
            construct: format!("function '{fn_name}' return annotation uses empty or banned 'Any'"),
        });
    }
    Ok(())
}

/// Audits a Python source file (`*.py`) for strict typing, unified `OlangLitError`, and zero pragma overrides.
///
/// # Arguments
/// * `path` - Path of the `.py` file.
/// * `source` - UTF-8 Python source text.
///
/// # Errors
/// Returns [`OlangError::PythonHygieneViolation`] on any hygiene or strong-typing violation.
pub fn audit_python_hygiene(path: &Path, source: &str) -> OlangResult<()> {
    let lines: Vec<&str> = source.lines().collect();
    let has_future_annot = lines
        .iter()
        .any(|line| line.trim() == "from __future__ import annotations");
    if !has_future_annot {
        return Err(OlangError::PythonHygieneViolation {
            file: path.to_path_buf(),
            line: 1,
            construct: String::from("missing 'from __future__ import annotations'"),
        });
    }

    let is_test = is_python_pytest_file(path);
    let mut in_docstring = false;

    for (idx, &raw_line) in lines.iter().enumerate() {
        let line_no = idx.saturating_add(1);
        let trimmed = raw_line.trim();

        for (pragma, desc) in [
            ("# type: ignore", "banned '# type: ignore' suppression"),
            (
                "# pragma: no cover",
                "banned '# pragma: no cover' exclusion",
            ),
            ("# noqa", "banned '# noqa' lint suppression"),
        ] {
            if raw_line.contains(pragma) {
                return Err(OlangError::PythonHygieneViolation {
                    file: path.to_path_buf(),
                    line: line_no,
                    construct: String::from(desc),
                });
            }
        }

        let triple_count = trimmed.matches(r#""""#).count();
        if triple_count % 2 == 1 {
            in_docstring = !in_docstring;
            continue;
        }
        if in_docstring || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let code = trimmed.split('#').next().unwrap_or("").trim();
        if code == "except:" || code.starts_with("except :") {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: String::from("banned bare 'except:' clause"),
            });
        }
        if !is_test && (code.starts_with("assert ") || code.starts_with("assert(")) {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: String::from("runtime 'assert' forbidden outside test_*.py"),
            });
        }
        if let Some(after_raise) = code.strip_prefix("raise ")
            && !after_raise.trim().starts_with("OlangLitError")
        {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: format!(
                    "non-unified exception raised ('{code}'); raise OlangLitError instead"
                ),
            });
        }
        if code.contains("cast(Any") || code.contains(": Any") || code.contains("typing.Any") {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: String::from("banned dynamic 'Any' type annotation"),
            });
        }
        if code.starts_with("class ")
            && code.contains("(Exception)")
            && !code.starts_with("class OlangLitError(")
        {
            return Err(OlangError::PythonHygieneViolation {
                file: path.to_path_buf(),
                line: line_no,
                construct: String::from(
                    "competing Python Exception subclass; use unified OlangLitError",
                ),
            });
        }
        if code.starts_with("def ") || code.starts_with("async def ") {
            audit_py_def_signature_hygiene(path, &lines, idx)?;
        }
    }
    Ok(())
}
