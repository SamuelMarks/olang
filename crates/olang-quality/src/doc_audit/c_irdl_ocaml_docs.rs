// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Documentation coverage auditors for IRDL, C FFI headers, OCaml `stdlib`, and PowerShell.

use std::path::Path;

use olang_error::{OlangError, OlangResult};

/// Audits an MLIR IRDL file (`*.irdl.mlir`) for file banner and dialect/type/op doc comments.
///
/// # Arguments
/// * `path` - Path of the `.irdl.mlir` file.
/// * `source` - UTF-8 IRDL source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if file header or item `///` comment is missing.
pub fn audit_irdl_source(path: &Path, source: &str) -> OlangResult<()> {
    if !source.contains("//===---") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "IRDL file must contain a '//===---' documentation banner",
            ),
        });
    }
    let lines: Vec<&str> = source.lines().collect();
    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let is_irdl_entity = trimmed.starts_with("irdl.dialect @")
            || trimmed.starts_with("irdl.type @")
            || trimmed.starts_with("irdl.operation @");
        if is_irdl_entity {
            let prev_is_doc = idx
                .checked_sub(1)
                .and_then(|prev| lines.get(prev))
                .is_some_and(|prev_line| prev_line.trim().starts_with("///"));
            if !prev_is_doc {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "module",
                    item_name: trimmed.to_owned(),
                    missing_element: String::from(
                        "IRDL dialect/type/operation must be preceded by '///' doc comment",
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Checks whether `doc` mentions identifier token `ident` on ASCII word boundaries.
///
/// # Arguments
/// * `doc` - Comment prose text.
/// * `ident` - Parameter identifier expected in `doc`.
///
/// # Returns
/// `true` iff `ident` appears as a whole identifier token in `doc`.
fn doc_mentions_ident(doc: &str, ident: &str) -> bool {
    doc.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .any(|tok| tok == ident)
}

/// Validates parameter names of a C `#define Name(p1, ...)` macro against `doc`.
///
/// # Arguments
/// * `path` - Header file path for error reporting.
/// * `macro_name` - Parsed macro identifier.
/// * `after_define` - Trimmed text following `#define `.
/// * `doc` - Preceding `/** ... */` or `///` comment text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if any non-underscore macro parameter is undocumented.
fn audit_c_macro_params(
    path: &Path,
    macro_name: &str,
    after_define: &str,
    doc: &str,
) -> OlangResult<()> {
    let after_name = after_define.strip_prefix(macro_name).unwrap_or("");
    if let Some((params_str, _)) = after_name.strip_prefix('(').and_then(|s| s.split_once(')')) {
        for raw_p in params_str.split(',') {
            let pname = raw_p.trim().trim_start_matches('.');
            if !pname.is_empty() && !pname.starts_with('_') && !doc_mentions_ident(doc, pname) {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "argument",
                    item_name: macro_name.to_owned(),
                    missing_element: format!(
                        "C macro parameter `{pname}` not documented in preceding comment"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Validates parameter names of a `CAMLextern` C function prototype against `doc`.
///
/// # Arguments
/// * `path` - Header file path for error reporting.
/// * `proto` - Combined declaration text following `CAMLextern `.
/// * `doc` - Preceding `/** ... */` or `///` comment text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if any non-underscore parameter is undocumented.
fn audit_c_extern_params(path: &Path, proto: &str, doc: &str) -> OlangResult<()> {
    if let Some((before_open, after_open)) = proto.split_once('(')
        && let Some((inside, _)) = after_open.rsplit_once(')')
    {
        let fn_name = before_open
            .rsplit(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
            .find(|s| !s.is_empty())
            .unwrap_or("CAMLextern");
        let inside_trimmed = inside.trim();
        if !inside_trimmed.is_empty() && inside_trimmed != "void" {
            for raw_p in inside_trimmed.split(',') {
                let no_arr = raw_p.trim().split('[').next().unwrap_or("").trim();
                let pname = no_arr
                    .rsplit(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                    .next()
                    .unwrap_or("");
                if !pname.is_empty() && !pname.starts_with('_') && !doc_mentions_ident(doc, pname) {
                    return Err(OlangError::DocCoverageViolation {
                        file: path.to_path_buf(),
                        item_kind: "argument",
                        item_name: fn_name.to_owned(),
                        missing_element: format!(
                            "C prototype parameter `{pname}` not documented in preceding comment"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Audits one non-comment line inside [`audit_c_header_source`] for column-0 C declarations.
///
/// # Arguments
/// * `path` - Header file path.
/// * `lines` - Full file lines slice.
/// * `idx` - Current line cursor (advanced across multi-line `CAMLextern` prototypes).
/// * `line` - Raw current line text.
/// * `last_doc` - Preceding doc comment accumulator.
/// * `prev_ifndef` - Preceding `#ifndef` macro identifier (for header-guard exemption).
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on undocumented declarations or parameters.
fn audit_c_header_decl_line<'a>(
    path: &Path,
    lines: &[&'a str],
    idx: &mut usize,
    line: &'a str,
    last_doc: &mut Option<String>,
    prev_ifndef: &mut Option<&'a str>,
) -> OlangResult<()> {
    if let Some(rest) = line.strip_prefix("#define ") {
        let trimmed_rest = rest.trim_start();
        let head = trimmed_rest.split_whitespace().next().unwrap_or("");
        let macro_name = head.split('(').next().unwrap_or("");
        if *prev_ifndef == Some(macro_name) {
            *prev_ifndef = None;
            return Ok(());
        }
        *prev_ifndef = None;
        let doc = last_doc
            .take()
            .ok_or_else(|| OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "macro",
                item_name: macro_name.to_owned(),
                missing_element: String::from("C '#define' missing preceding doc comment"),
            })?;
        audit_c_macro_params(path, macro_name, trimmed_rest, &doc)?;
    } else if line.starts_with("typedef ") || line.starts_with("struct ") {
        *prev_ifndef = None;
        if last_doc.take().is_none() {
            return Err(OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "type",
                item_name: line.trim().to_owned(),
                missing_element: String::from("C typedef/struct missing preceding doc comment"),
            });
        }
    } else if let Some(first_proto) = line.strip_prefix("CAMLextern ") {
        *prev_ifndef = None;
        let doc = last_doc
            .take()
            .ok_or_else(|| OlangError::DocCoverageViolation {
                file: path.to_path_buf(),
                item_kind: "function",
                item_name: first_proto.trim().to_owned(),
                missing_element: String::from(
                    "CAMLextern declaration missing preceding doc comment",
                ),
            })?;
        let mut combined = first_proto.trim().to_owned();
        while !combined.contains(';') {
            let Some(&next_line) = lines.get(idx.saturating_add(1)) else {
                break;
            };
            *idx = idx.saturating_add(1);
            combined.push(' ');
            combined.push_str(next_line.trim());
        }
        audit_c_extern_params(path, &combined, &doc)?;
    } else {
        *prev_ifndef = None;
        *last_doc = None;
    }
    Ok(())
}

/// Audits a C FFI header file (`*.h`) for file banner, item docs (`typedef`/`struct`/`#define`/`CAMLextern`), and parameter docs.
///
/// # Arguments
/// * `path` - Path of the `.h` header file.
/// * `source` - UTF-8 C header source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the file banner, any item doc, or any parameter doc is missing.
pub fn audit_c_header_source(path: &Path, source: &str) -> OlangResult<()> {
    if !source.contains("//===---") && !source.contains("/**") {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "C header file must contain a '//===---' or '/**' documentation comment",
            ),
        });
    }
    let lines: Vec<&str> = source.lines().collect();
    let mut in_block_doc: Option<String> = None;
    let mut last_doc: Option<String> = None;
    let mut prev_ifndef: Option<&str> = None;
    let mut idx: usize = 0;
    while let Some(&line) = lines.get(idx) {
        let trimmed = line.trim();
        if let Some(mut acc) = in_block_doc.take() {
            acc.push('\n');
            acc.push_str(trimmed);
            if trimmed.contains("*/") {
                last_doc = Some(acc);
            } else {
                in_block_doc = Some(acc);
            }
        } else if let Some(after_open) = trimmed.strip_prefix("/**") {
            if after_open.contains("*/") {
                last_doc = Some(trimmed.to_owned());
            } else {
                in_block_doc = Some(trimmed.to_owned());
            }
        } else if trimmed.starts_with("///") {
            let mut acc = last_doc.take().unwrap_or_default();
            acc.push('\n');
            acc.push_str(trimmed);
            last_doc = Some(acc);
        } else if let Some(guard_rest) = trimmed.strip_prefix("#ifndef ") {
            prev_ifndef = guard_rest.split_whitespace().next();
            last_doc = None;
        } else if !trimmed.is_empty() && !trimmed.starts_with("//") && !trimmed.starts_with("/*") {
            audit_c_header_decl_line(
                path,
                &lines,
                &mut idx,
                line,
                &mut last_doc,
                &mut prev_ifndef,
            )?;
        }
        idx = idx.saturating_add(1);
    }
    Ok(())
}

/// Extracts labeled and optional parameter names (`lbl:ty`, `~lbl:ty`, `?opt:ty`) from an OCaml type signature.
///
/// # Arguments
/// * `ty_part` - Substring following the first `:` of an OCaml `val` or `external` declaration.
///
/// # Returns
/// Ordered parameter names requiring mention in the item's `(** ... *)` doc comment.
fn extract_ocaml_labeled_params(ty_part: &str) -> Vec<String> {
    let bytes = ty_part.as_bytes();
    let mut params = Vec::new();
    for (idx, &b) in bytes.iter().enumerate() {
        let next_is_colon = bytes.get(idx.saturating_add(1)) == Some(&b':');
        let prev_is_colon = idx
            .checked_sub(1)
            .is_some_and(|p| bytes.get(p) == Some(&b':'));
        if b != b':' || next_is_colon || prev_is_colon {
            continue;
        }
        let mut start = idx;
        while let Some(prev_idx) = start.checked_sub(1) {
            let ch = bytes.get(prev_idx).copied().unwrap_or(b' ');
            if ch.is_ascii_alphanumeric() || ch == b'_' {
                start = prev_idx;
            } else {
                break;
            }
        }
        let prefix_byte = start
            .checked_sub(1)
            .and_then(|p| bytes.get(p).copied())
            .unwrap_or(b' ');
        let slice = ty_part.get(start..idx).unwrap_or("");
        if slice.as_bytes().first().is_some_and(u8::is_ascii_lowercase) && prefix_byte != b'.' {
            params.push(slice.to_owned());
        }
    }
    params
}

/// Audits one non-comment line inside [`audit_ocaml_mli_declarations`] for column-0 `.mli` items.
///
/// # Arguments
/// * `path` - Path of the `.mli` file.
/// * `lines` - Full file lines slice.
/// * `idx` - Current line cursor (advanced across indented continuation lines).
/// * `line` - Raw current line text.
/// * `last_doc` - Preceding `(** ... *)` doc comment accumulator.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on undocumented `.mli` declarations or labeled parameters.
fn audit_ocaml_mli_decl_line(
    path: &Path,
    lines: &[&str],
    idx: &mut usize,
    line: &str,
    last_doc: &mut Option<String>,
) -> OlangResult<()> {
    let is_decl = [
        "val ",
        "external ",
        "type ",
        "exception ",
        "module ",
        "class ",
    ]
    .iter()
    .any(|kw| line.starts_with(kw));
    if !is_decl {
        return Ok(());
    }
    let doc = last_doc
        .take()
        .ok_or_else(|| OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "declaration",
            item_name: line.trim().to_owned(),
            missing_element: String::from(
                "OCaml .mli declaration missing preceding '(** ... *)' doc comment",
            ),
        })?;
    if line.starts_with("val ") || line.starts_with("external ") {
        let mut sig = line.to_owned();
        while lines
            .get(idx.saturating_add(1))
            .is_some_and(|next| next.starts_with(' '))
        {
            *idx = idx.saturating_add(1);
            sig.push(' ');
            sig.push_str(lines.get(*idx).copied().unwrap_or("").trim());
        }
        if let Some((before_colon, ty_part)) = sig.split_once(':') {
            let item_name = before_colon.trim().to_owned();
            for pname in extract_ocaml_labeled_params(ty_part) {
                if !doc_mentions_ident(&doc, &pname) {
                    return Err(OlangError::DocCoverageViolation {
                        file: path.to_path_buf(),
                        item_kind: "argument",
                        item_name,
                        missing_element: format!(
                            "OCaml labeled parameter `{pname}` not documented in '(** ... *)'"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Audits column-0 declarations and labeled parameters in an OCaml `.mli` interface file.
///
/// # Arguments
/// * `path` - Path of the `.mli` interface file.
/// * `source` - UTF-8 `.mli` source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if any declaration or labeled parameter lacks documentation.
fn audit_ocaml_mli_declarations(path: &Path, source: &str) -> OlangResult<()> {
    let lines: Vec<&str> = source.lines().collect();
    let mut in_doc: Option<String> = None;
    let mut in_plain_comment = false;
    let mut module_doc_consumed = false;
    let mut last_doc: Option<String> = None;
    let mut idx: usize = 0;
    while let Some(&line) = lines.get(idx) {
        let trimmed = line.trim();
        if let Some(mut acc) = in_doc.take() {
            acc.push('\n');
            acc.push_str(trimmed);
            if trimmed.contains("*)") {
                if module_doc_consumed {
                    last_doc = Some(acc);
                } else {
                    module_doc_consumed = true;
                }
            } else {
                in_doc = Some(acc);
            }
        } else if in_plain_comment {
            if trimmed.contains("*)") {
                in_plain_comment = false;
            }
        } else if let Some(after_open) = trimmed.strip_prefix("(**") {
            if after_open.contains("*)") {
                if module_doc_consumed {
                    last_doc = Some(trimmed.to_owned());
                } else {
                    module_doc_consumed = true;
                }
            } else {
                in_doc = Some(trimmed.to_owned());
            }
        } else if let Some(after_open) = trimmed.strip_prefix("(*") {
            if !after_open.contains("*)") {
                in_plain_comment = true;
            }
        } else if !trimmed.is_empty() {
            audit_ocaml_mli_decl_line(path, &lines, &mut idx, line, &mut last_doc)?;
        }
        idx = idx.saturating_add(1);
    }
    Ok(())
}

/// Audits a clean-room OCaml stdlib unit (`stdlib/*.ml` or `stdlib/*.mli`) for module and `.mli` item/parameter docs.
///
/// # Arguments
/// * `path` - Path of the `.ml` or `.mli` unit.
/// * `source` - UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the module or any `.mli` item/parameter lacks `(** ... *)` docs.
pub fn audit_ocaml_unit_source(path: &Path, source: &str) -> OlangResult<()> {
    let has_top_doc = source
        .lines()
        .take(10)
        .any(|line| line.trim_start().starts_with("(**"));
    if !has_top_doc {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "OCaml stdlib unit must contain a '(** ... *)' doc comment in its first 10 lines",
            ),
        });
    }
    if crate::has_ascii_ext(&path.to_string_lossy(), "mli") {
        audit_ocaml_mli_declarations(path, source)?;
    }
    Ok(())
}

/// Audits a PowerShell script (`*.ps1`) for a top-of-file documentation comment.
///
/// # Arguments
/// * `path` - Path of the `.ps1` script.
/// * `source` - UTF-8 PowerShell script source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if no descriptive comment line appears in the first 10 lines.
pub fn audit_powershell_source(path: &Path, source: &str) -> OlangResult<()> {
    let has_doc = source.lines().take(10).any(|line| {
        let trimmed = line.trim();
        if trimmed.starts_with("<#") {
            return true;
        }
        trimmed.starts_with('#')
            && !trimmed.starts_with("#!")
            && !trimmed.contains("SPDX-License-Identifier:")
            && trimmed.trim_start_matches('#').trim().len() >= 3
    });
    if !has_doc {
        return Err(OlangError::DocCoverageViolation {
            file: path.to_path_buf(),
            item_kind: "file",
            item_name: path.display().to_string(),
            missing_element: String::from(
                "PowerShell script must contain a descriptive '#' or '<#' doc comment in its first 10 lines",
            ),
        });
    }
    Ok(())
}
