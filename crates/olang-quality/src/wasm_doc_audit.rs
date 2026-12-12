// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% doc coverage auditors for `.mjs`/`.js`/`.d.ts`/`.ts`, `.wat`, and `.wit` files.

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Checks whether `jsdoc` contains a `@param` entry referencing `param_name`.
///
/// # Arguments
/// * `jsdoc` - Full `/** ... */` `JSDoc`/`TSDoc` comment block text.
/// * `param_name` - Parameter identifier expected in a `@param` tag.
///
/// # Returns
/// `true` if `jsdoc` documents `param_name` under `@param`.
fn jsdoc_documents_param(jsdoc: &str, param_name: &str) -> bool {
    for segment in jsdoc.split("@param").skip(1) {
        let first_line = segment.lines().next().unwrap_or("");
        let has_token = first_line
            .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_' && ch != '$')
            .any(|tok| tok == param_name);
        if has_token {
            return true;
        }
    }
    false
}

/// Splits a JS/TS parameter list into non-underscore parameter identifiers.
///
/// # Arguments
/// * `raw_params` - Raw text inside the top-level `(...)` of a function signature.
///
/// # Returns
/// Ordered list of non-underscore-prefixed parameter names.
fn extract_js_ts_param_names(raw_params: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut depth: usize = 0;
    for ch in raw_params.chars() {
        match ch {
            '(' | '<' | '{' | '[' => {
                depth = depth.saturating_add(1);
                current.push(ch);
            }
            ')' | '>' | '}' | ']' => {
                depth = depth.saturating_sub(1);
                current.push(ch);
            }
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    parts.push(current);

    let mut names = Vec::new();
    for seg in parts {
        let trimmed = seg.trim().trim_start_matches("...").trim();
        let ident: String = trimmed
            .chars()
            .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '$')
            .collect();
        if !ident.is_empty() && ident != "this" && !ident.starts_with('_') {
            names.push(ident);
        }
    }
    names
}

/// Reports whether `header` contains an opening `(` whose matching top-level `)` has closed.
///
/// # Arguments
/// * `header` - Accumulated function header text after `function `.
///
/// # Returns
/// `true` once the outer parameter list `(...)` is balanced and closed.
fn has_closed_outer_paren_list(header: &str) -> bool {
    let Some((_, from_open)) = header.split_once('(') else {
        return false;
    };
    let mut depth: usize = 1;
    for ch in from_open.chars() {
        if ch == '(' {
            depth = depth.saturating_add(1);
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return true;
            }
        }
    }
    false
}

/// Parses `(fn_name, param_list, suffix, end_idx)` for an exported JS/TS function.
///
/// # Arguments
/// * `lines` - Full file lines slice.
/// * `start_idx` - Line index of `export ... function ...`.
/// * `after_fn_kw` - Substring following the `function` keyword on `start_idx`.
///
/// # Returns
/// `Some((fn_name, params, suffix, end_idx))` when balanced `(...)` is found, or `None` on malformed syntax.
fn parse_js_ts_fn_header(
    lines: &[&str],
    start_idx: usize,
    after_fn_kw: &str,
) -> Option<(String, String, String, usize)> {
    let mut combined = after_fn_kw.trim().to_owned();
    let mut end_idx = start_idx;
    while !has_closed_outer_paren_list(&combined) {
        let next_idx = end_idx.saturating_add(1);
        let next_line = lines.get(next_idx)?;
        combined.push(' ');
        combined.push_str(next_line.trim());
        end_idx = next_idx;
    }

    let (before_open, from_open) = combined.split_once('(').unwrap_or(("", ""));
    let fn_name: String = before_open
        .trim()
        .trim_start_matches('*')
        .trim()
        .chars()
        .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '$')
        .collect();
    if fn_name.is_empty() {
        return None;
    }

    let mut params = String::new();
    let mut paren_depth: usize = 1;
    let mut chars = from_open.chars();
    for ch in chars.by_ref() {
        if ch == '(' {
            paren_depth = paren_depth.saturating_add(1);
        } else if ch == ')' {
            paren_depth = paren_depth.saturating_sub(1);
            if paren_depth == 0 {
                break;
            }
        }
        params.push(ch);
    }
    let suffix = chars.collect::<String>().trim().to_owned();
    Some((fn_name, params, suffix, end_idx))
}

/// Determines whether an exported JS/TS function requires a `@returns` / `@return` `JSDoc` tag.
///
/// # Arguments
/// * `lines` - Full file lines slice.
/// * `header_end_idx` - Line index where the function's parameter list closed.
/// * `suffix` - Trimmed text following `)` on `header_end_idx`.
///
/// # Returns
/// `true` if the TypeScript return type is non-`void` or the JavaScript body returns a value.
fn js_ts_fn_requires_returns_doc(lines: &[&str], header_end_idx: usize, suffix: &str) -> bool {
    if let Some(after_colon) = suffix.strip_prefix(':') {
        let ret_ty = after_colon.split(['{', ';']).next().unwrap_or("").trim();
        return !matches!(ret_ty, "void" | "Promise<void>");
    }
    let mut brace_depth: usize = usize::from(suffix.contains('{'));
    for line in lines.iter().skip(header_end_idx.saturating_add(1)) {
        let trimmed = line.trim();
        if brace_depth == 0 && trimmed.starts_with("export ") {
            break;
        }
        for ch in trimmed.chars() {
            if ch == '{' {
                brace_depth = brace_depth.saturating_add(1);
            } else if ch == '}' {
                brace_depth = brace_depth.saturating_sub(1);
            }
        }
        if trimmed.starts_with("return ") && trimmed != "return ;" {
            return true;
        }
        if brace_depth == 0 && trimmed.ends_with('}') {
            break;
        }
    }
    false
}

/// Validates an exported JS/TS function's `JSDoc` block for `@param` and `@returns` tags.
///
/// # Arguments
/// * `path` - Source file path for error reporting.
/// * `lines` - Full file lines slice.
/// * `idx` - Line index of the `export ... function` declaration.
/// * `after_fn_kw` - Substring after `function `.
/// * `jsdoc` - Immediately preceding `/** ... */` `JSDoc` comment text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on malformed headers or missing `@param`/`@returns`.
fn audit_exported_js_ts_function(
    path: &Path,
    lines: &[&str],
    idx: usize,
    after_fn_kw: &str,
    jsdoc: &str,
) -> OlangResult<()> {
    let Some((fn_name, raw_params, suffix, end_idx)) =
        parse_js_ts_fn_header(lines, idx, after_fn_kw)
    else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: after_fn_kw.trim().to_owned(),
            missing_element: String::from("malformed exported JS/TS function signature"),
        });
    };
    for pname in extract_js_ts_param_names(&raw_params) {
        if !jsdoc_documents_param(jsdoc, &pname) {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "argument",
                item_name: fn_name,
                missing_element: format!("parameter `{pname}` missing '@param {pname}' in JSDoc"),
            });
        }
    }
    if js_ts_fn_requires_returns_doc(lines, end_idx, &suffix) && !jsdoc.contains("@return") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "return",
            item_name: fn_name,
            missing_element: String::from("non-void exported JS/TS function missing '@returns'"),
        });
    }
    Ok(())
}

/// Classifies a trimmed JS/TS line into an audited `export` declaration.
///
/// # Arguments
/// * `trimmed` - Trimmed source line.
///
/// # Returns
/// `Some((kind, optional_fn_rest))` for audited exports, or `None`.
fn classify_js_ts_export_line(trimmed: &str) -> Option<(&'static str, Option<&str>)> {
    let after_export = trimmed.strip_prefix("export ")?.trim_start();
    let after_decl = after_export
        .strip_prefix("declare ")
        .map_or(after_export, str::trim_start);
    let after_async = after_decl
        .strip_prefix("async ")
        .map_or(after_decl, str::trim_start);
    if let Some(rest) = after_async.strip_prefix("function ") {
        return Some(("function", Some(rest)));
    }
    if after_decl.starts_with("class ") {
        Some(("class", None))
    } else if after_decl.starts_with("interface ") {
        Some(("interface", None))
    } else if after_decl.starts_with("type ") {
        Some(("type", None))
    } else if after_decl.starts_with("const ") {
        Some(("const", None))
    } else {
        None
    }
}

/// Audits an ES module or `TypeScript` file (`.mjs`, `.js`, `.d.ts`, `.ts`) for `JSDoc` coverage.
///
/// Requires a top-of-file `/** ... */` module block within the first 10 lines, an immediately
/// preceding `/** ... */` block on every exported `function`, `class`, `interface`, `type`, and
/// `const`, plus `@param <name>` and `@returns` tags on exported functions.
///
/// # Arguments
/// * `path` - Path of the `.mjs`, `.js`, `.d.ts`, or `.ts` file.
/// * `source` - UTF-8 source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if module or export `JSDoc` coverage is incomplete.
pub fn audit_js_ts_module_source(path: &Path, source: &str) -> OlangResult<()> {
    let lines: Vec<&str> = source.lines().collect();
    let has_top_jsdoc = lines
        .iter()
        .take(10)
        .any(|line| line.trim_start().starts_with("/**"));
    if !has_top_jsdoc {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "JS/TS module must contain a top-of-file '/** ... */' JSDoc block in its first 10 lines",
            ),
        });
    }

    let mut module_doc_consumed = false;
    let mut in_jsdoc: Option<String> = None;
    let mut pending_jsdoc: Option<String> = None;

    for (idx, &raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if let Some(mut buf) = in_jsdoc.take() {
            buf.push('\n');
            buf.push_str(trimmed);
            if trimmed.contains("*/") {
                if module_doc_consumed {
                    pending_jsdoc = Some(buf);
                } else {
                    module_doc_consumed = true;
                }
            } else {
                in_jsdoc = Some(buf);
            }
            continue;
        }
        if trimmed.starts_with("/**") {
            if trimmed.contains("*/") {
                if module_doc_consumed {
                    pending_jsdoc = Some(trimmed.to_owned());
                } else {
                    module_doc_consumed = true;
                }
            } else {
                in_jsdoc = Some(trimmed.to_owned());
            }
            continue;
        }
        if let Some((kind, fn_rest)) = classify_js_ts_export_line(trimmed) {
            let Some(jsdoc) = pending_jsdoc.take() else {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: kind,
                    item_name: trimmed.to_owned(),
                    missing_element: format!(
                        "exported JS/TS {kind} must be immediately preceded by a '/** ... */' JSDoc comment"
                    ),
                });
            };
            if let Some(after_fn) = fn_rest {
                audit_exported_js_ts_function(path, &lines, idx, after_fn, &jsdoc)?;
            }
        } else {
            pending_jsdoc = None;
        }
    }
    Ok(())
}

/// Audits a `WebAssembly` Text file (`*.wat`) for a `;;===---` banner and `;;` item docs.
///
/// # Arguments
/// * `path` - Path of the `.wat` file.
/// * `source` - UTF-8 `WebAssembly` Text source.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the file banner or `;;` item comments are missing.
pub fn audit_wat_source(path: &Path, source: &str) -> OlangResult<()> {
    if !source.contains(";;===---") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "WAT file must contain a ';;===---' documentation banner",
            ),
        });
    }
    let lines: Vec<&str> = source.lines().collect();
    for (idx, &raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        let is_module = trimmed.starts_with("(module");
        let is_exported_func = trimmed.starts_with("(func") && trimmed.contains("(export ");
        if is_module || is_exported_func {
            let prev_is_doc = idx
                .checked_sub(1)
                .and_then(|prev| lines.get(prev))
                .is_some_and(|prev_line| prev_line.trim().starts_with(";;"));
            if !prev_is_doc {
                let item_kind = if is_module { "module" } else { "function" };
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind,
                    item_name: trimmed.to_owned(),
                    missing_element: format!(
                        "WAT {item_kind} must be immediately preceded by a ';;' documentation comment"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Checks a WIT function declaration (`name: func(...) [-> ...]`) against its preceding `///` doc block.
///
/// # Arguments
/// * `path` - Path of the `.wit` file.
/// * `before_func` - WIT identifier prefix before `: func(`.
/// * `after_func` - WIT signature suffix after `: func(`.
/// * `doc_block` - Concatenated `///` documentation lines preceding the declaration.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if parameter names or return values are undocumented.
fn audit_wit_func_signature(
    path: &Path,
    before_func: &str,
    after_func: &str,
    doc_block: &str,
) -> OlangResult<()> {
    let fn_name = before_func
        .trim()
        .trim_start_matches("export ")
        .trim_start_matches("import ")
        .trim();
    let Some((params_part, after_close)) = after_func.split_once(')') else {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "function",
            item_name: fn_name.to_owned(),
            missing_element: String::from("malformed WIT func(...) parameter list"),
        });
    };
    for raw_param in params_part.split(',') {
        let p_trimmed = raw_param.trim();
        if let Some((pname, _)) = p_trimmed.split_once(':') {
            let clean_name = pname.trim();
            if !clean_name.is_empty() && !doc_block.contains(clean_name) {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "argument",
                    item_name: fn_name.to_owned(),
                    missing_element: format!(
                        "WIT parameter `{clean_name}` not documented in preceding '///' comments"
                    ),
                });
            }
        }
    }
    if after_close.contains("->") {
        let lower = doc_block.to_ascii_lowercase();
        if !lower.contains("return") && !doc_block.contains("->") {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "return",
                item_name: fn_name.to_owned(),
                missing_element: String::from(
                    "WIT function with '->' result must document its return value in '///' comments",
                ),
            });
        }
    }
    Ok(())
}

/// Classifies a trimmed WIT line into an audited item category.
///
/// # Arguments
/// * `trimmed` - Trimmed source line from a `.wit` file.
///
/// # Returns
/// `Some((kind, optional_func_parts))` when `trimmed` begins an audited WIT item, or `None`.
fn classify_wit_item_line(trimmed: &str) -> Option<(&'static str, Option<(&str, &str)>)> {
    if let Some(func_parts) = trimmed.split_once(": func(") {
        return Some(("function", Some(func_parts)));
    }
    if trimmed.starts_with("package ") {
        Some(("file", None))
    } else if trimmed.starts_with("interface ") || trimmed.starts_with("export interface ") {
        Some(("interface", None))
    } else if trimmed.starts_with("world ") {
        Some(("world", None))
    } else if trimmed.starts_with("record ")
        || trimmed.starts_with("enum ")
        || trimmed.starts_with("variant ")
    {
        Some(("type", None))
    } else {
        None
    }
}

/// Audits a WASI Preview 2 Component Model file (`*.wit`) for `///` doc coverage.
///
/// Requires `package` declaration and `///` doc comments immediately preceding `package`, every
/// `interface`, `world`, `record`, `enum`, `variant`, and `func(...)` signature (including argument
/// names and return semantics).
///
/// # Arguments
/// * `path` - Path of the `.wit` file.
/// * `source` - UTF-8 WIT source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if `package` or any WIT declaration lacks `///` docs.
pub fn audit_wit_source(path: &Path, source: &str) -> OlangResult<()> {
    let mut saw_package = false;
    let mut doc_lines: Vec<&str> = Vec::new();
    for raw_line in source.lines() {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            doc_lines.push(rest.trim());
            continue;
        }
        if let Some((kind, func_parts)) = classify_wit_item_line(trimmed) {
            if kind == "file" {
                saw_package = true;
            }
            if doc_lines.is_empty() {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: kind,
                    item_name: trimmed.to_owned(),
                    missing_element: format!(
                        "WIT {kind} declaration must be immediately preceded by '///' doc comments"
                    ),
                });
            }
            let joined_doc = doc_lines.join("\n");
            doc_lines.clear();
            if let Some((before_func, after_func)) = func_parts {
                audit_wit_func_signature(path, before_func, after_func, &joined_doc)?;
            }
        } else {
            doc_lines.clear();
        }
    }
    if !saw_package {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "WIT file must declare a documented 'package <ns>:<pkg>;' header",
            ),
        });
    }
    Ok(())
}
