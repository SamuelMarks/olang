// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% documentation coverage auditor for Python (`*.py`) modules, classes, and functions.
//!
//! Enforces module docstrings, `class` docstrings (`Attributes:`), and `def` docstrings
//! (`Args:`, `Returns:` / `Yields:`, and `Raises:`).

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Triple-quote delimiter required at the start and end of Python docstrings.
const PY_DOCSTRING_DELIM: &str = r#""""#;

/// Counts leading ASCII spaces on `line`.
///
/// # Arguments
/// * `line` - Raw line slice.
///
/// # Returns
/// Number of leading `' '` bytes.
fn leading_indent(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

/// Checks whether `doc` mentions `ident` on ASCII identifier boundaries.
///
/// # Arguments
/// * `doc` - Extracted docstring body.
/// * `ident` - Parameter identifier expected in `Args:`.
///
/// # Returns
/// `true` iff `ident` appears as a whole identifier token in `doc`.
fn py_doc_mentions_ident(doc: &str, ident: &str) -> bool {
    doc.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .any(|tok| tok == ident)
}

/// Collects a single-line or multi-line `class` / `def` header starting at `start_idx`.
///
/// # Arguments
/// * `lines` - Full Python file lines.
/// * `start_idx` - 0-based line index of `class ` / `def ` / `async def `.
///
/// # Returns
/// Pair `(combined_header, last_header_line_idx)`.
fn collect_py_decl_header(lines: &[&str], start_idx: usize) -> (String, usize) {
    let mut combined = String::new();
    let mut paren_depth: i32 = 0;
    let mut cur = start_idx;
    while let Some(&raw) = lines.get(cur) {
        let code_part = raw.split('#').next().unwrap_or("").trim();
        if !combined.is_empty() {
            combined.push(' ');
        }
        combined.push_str(code_part);
        for b in code_part.bytes() {
            if b == b'(' || b == b'[' {
                paren_depth = paren_depth.saturating_add(1);
            } else if b == b')' || b == b']' {
                paren_depth = paren_depth.saturating_sub(1);
            }
        }
        if paren_depth <= 0 && code_part.ends_with(':') {
            return (combined, cur);
        }
        cur = cur.saturating_add(1);
    }
    (combined, lines.len().saturating_sub(1))
}

/// Extracts a triple-quoted docstring immediately following `header_end_idx`.
///
/// # Arguments
/// * `path` - Python file path for diagnostics.
/// * `item_kind` - `"class"` or `"function"`.
/// * `item_name` - Declaration identifier or header summary.
/// * `lines` - Full Python file lines.
/// * `header_end_idx` - 0-based index of the final line of the `class`/`def` header.
///
/// # Returns
/// Pair `(docstring_text, docstring_end_line_idx)`.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if no triple-quoted docstring immediately follows.
fn extract_following_py_docstring(
    path: &Path,
    item_kind: &'static str,
    item_name: &str,
    lines: &[&str],
    header_end_idx: usize,
) -> OlangResult<(String, usize)> {
    let first_idx = header_end_idx.saturating_add(1);
    let Some(&first_raw) = lines.get(first_idx) else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind,
            item_name: item_name.to_owned(),
            missing_element: format!("Python {item_kind} must begin with a docstring"),
        });
    };
    let trimmed = first_raw.trim();
    let Some(after_open) = trimmed.strip_prefix(PY_DOCSTRING_DELIM) else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind,
            item_name: item_name.to_owned(),
            missing_element: format!("Python {item_kind} must begin with a docstring"),
        });
    };
    if let Some((single_body, _)) = after_open.split_once(PY_DOCSTRING_DELIM) {
        return Ok((single_body.to_owned(), first_idx));
    }
    let mut buf = after_open.to_owned();
    let mut cur = first_idx.saturating_add(1);
    while let Some(&line) = lines.get(cur) {
        let t = line.trim();
        if let Some((before_close, _)) = t.split_once(PY_DOCSTRING_DELIM) {
            buf.push('\n');
            buf.push_str(before_close);
            return Ok((buf, cur));
        }
        buf.push('\n');
        buf.push_str(t);
        cur = cur.saturating_add(1);
    }
    Err(OlangError::DocCoverageViolation {
        file: path.to_path_buf(),
        item_kind,
        item_name: item_name.to_owned(),
        missing_element: String::from("unterminated triple-quoted Python docstring"),
    })
}

/// Splits top-level comma-separated Python parameter chunks while respecting nested `(...)`/`[...]`.
///
/// # Arguments
/// * `params_src` - Text inside `def name(...):` parentheses.
///
/// # Returns
/// Vector of non-`_` / non-`self` / non-`cls` parameter identifier strings.
fn parse_py_required_param_names(params_src: &str) -> Vec<String> {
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

    let mut names = Vec::new();
    for raw in chunks {
        let no_default = raw.split('=').next().unwrap_or("").trim();
        let no_type = no_default.split(':').next().unwrap_or("").trim();
        let clean = no_type.trim_start_matches('*').trim();
        if !clean.is_empty()
            && clean != "/"
            && clean != "self"
            && clean != "cls"
            && !clean.starts_with('_')
        {
            names.push(clean.to_owned());
        }
    }
    names
}

/// Collects lines belonging to an indented Python block starting after `doc_end_idx`.
///
/// # Arguments
/// * `lines` - Full Python file lines.
/// * `decl_indent` - Leading space count of the `class` or `def` keyword.
/// * `doc_end_idx` - 0-based index of the closing docstring line.
///
/// # Returns
/// Slice of body lines indented deeper than `decl_indent`.
fn collect_indented_body<'a>(
    lines: &[&'a str],
    decl_indent: usize,
    doc_end_idx: usize,
) -> Vec<(usize, &'a str)> {
    let mut body = Vec::new();
    let mut cur = doc_end_idx.saturating_add(1);
    while let Some(&raw) = lines.get(cur) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            cur = cur.saturating_add(1);
            continue;
        }
        let ind = leading_indent(raw);
        if ind <= decl_indent {
            break;
        }
        body.push((ind, trimmed));
        cur = cur.saturating_add(1);
    }
    body
}

/// Audits a Python `class` declaration for docstring presence and `Attributes:` when fields exist.
///
/// # Arguments
/// * `path` - Python file path.
/// * `lines` - Full Python file lines.
/// * `decl_idx` - Line index of `class ...`.
/// * `decl_indent` - Indentation column of `class`.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the docstring or `Attributes:` section is missing.
fn audit_py_class(
    path: &Path,
    lines: &[&str],
    decl_idx: usize,
    decl_indent: usize,
) -> OlangResult<()> {
    let (header, end_idx) = collect_py_decl_header(lines, decl_idx);
    let after_kw = header.strip_prefix("class ").unwrap_or(&header);
    let cls_name = after_kw
        .split(['(', ':'])
        .next()
        .unwrap_or("class")
        .trim()
        .to_owned();
    let (doc, doc_end) = extract_following_py_docstring(path, "class", &cls_name, lines, end_idx)?;
    let body = collect_indented_body(lines, decl_indent, doc_end);
    let direct_indent = decl_indent.saturating_add(4);
    let has_public_attr = body.iter().any(|&(ind, stmt)| {
        if ind == direct_indent
            && !stmt.starts_with("def ")
            && !stmt.starts_with("async def ")
            && !stmt.starts_with("class ")
            && !stmt.starts_with('@')
            && let Some((lhs, _)) = stmt.split_once(':')
        {
            let attr = lhs.trim();
            return !attr.is_empty()
                && !attr.starts_with('_')
                && attr.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        }
        if let Some(after_self) = stmt.strip_prefix("self.")
            && let Some((attr, _)) = after_self.split_once('=')
        {
            let name = attr.trim();
            return !name.is_empty()
                && !name.starts_with('_')
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        }
        false
    });
    if has_public_attr && !doc.contains("Attributes:") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "class",
            item_name: cls_name,
            missing_element: String::from(
                "Python class with public attributes missing 'Attributes:' section",
            ),
        });
    }
    Ok(())
}

/// Audits a Python `def` / `async def` declaration for `Args:`, `Returns:`/`Yields:`, and `Raises:`.
///
/// # Arguments
/// * `path` - Python file path.
/// * `lines` - Full Python file lines.
/// * `decl_idx` - Line index of `def` / `async def`.
/// * `decl_indent` - Indentation column of `def` / `async def`.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if required docstring sections or arguments are missing.
fn audit_py_function(
    path: &Path,
    lines: &[&str],
    decl_idx: usize,
    decl_indent: usize,
) -> OlangResult<()> {
    let (header, end_idx) = collect_py_decl_header(lines, decl_idx);
    let after_def = header
        .strip_prefix("async def ")
        .or_else(|| header.strip_prefix("def "))
        .unwrap_or(&header);
    let Some((fn_name_raw, after_open)) = after_def.split_once('(') else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: header,
            missing_element: String::from("malformed Python def header missing '('"),
        });
    };
    let fn_name = fn_name_raw.trim().to_owned();
    let Some((params_src, after_close)) = after_open.rsplit_once(')') else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name,
            missing_element: String::from("malformed Python def header missing ')'"),
        });
    };
    let (doc, doc_end) =
        extract_following_py_docstring(path, "function", &fn_name, lines, end_idx)?;

    let required_params = parse_py_required_param_names(params_src);
    if !required_params.is_empty() {
        if !doc.contains("Args:") {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "argument",
                item_name: fn_name,
                missing_element: String::from("Python function missing 'Args:' section"),
            });
        }
        for pname in &required_params {
            if !py_doc_mentions_ident(&doc, pname) {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "argument",
                    item_name: fn_name,
                    missing_element: format!(
                        "Python parameter `{pname}` not documented in 'Args:'"
                    ),
                });
            }
        }
    }

    if let Some((_, ret_part)) = after_close.split_once("->") {
        let ret_ty = ret_part.trim().trim_end_matches(':').trim();
        if ret_ty != "None" && !doc.contains("Returns:") && !doc.contains("Yields:") {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "return",
                item_name: fn_name,
                missing_element: String::from(
                    "non-None Python function missing 'Returns:' or 'Yields:' section",
                ),
            });
        }
    }

    let body = collect_indented_body(lines, decl_indent, doc_end);
    let direct_raise = body.iter().any(|&(_, stmt)| stmt.starts_with("raise "));
    if direct_raise && !doc.contains("Raises:") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name,
            missing_element: String::from("raising Python function missing 'Raises:' section"),
        });
    }
    Ok(())
}

/// Audits a Python script (`*.py`) for top-level module docstring and 100% class/function/arg/return/raise docs.
///
/// # Arguments
/// * `path` - Path of the `.py` file.
/// * `source` - UTF-8 Python source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the module or any `class`/`def` lacks complete docstrings.
pub fn audit_python_source(path: &Path, source: &str) -> OlangResult<()> {
    let non_comment_first = source
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'));
    if !non_comment_first.is_some_and(|line| line.starts_with(PY_DOCSTRING_DELIM)) {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "Python file must start with a triple-quoted module docstring",
            ),
        });
    }

    let lines: Vec<&str> = source.lines().collect();
    for (idx, &raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        let indent = leading_indent(raw_line);
        if trimmed.starts_with("class ") {
            audit_py_class(path, &lines, idx, indent)?;
        } else if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
            audit_py_function(path, &lines, idx, indent)?;
        }
    }
    Ok(())
}
