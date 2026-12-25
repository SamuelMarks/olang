// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Token-stream Rust (`*.rs`) hygiene auditor.
//!
//! Enforces zero `unwrap`, zero `Box<dyn>`, zero `Result<_, String>` / `Result<_, ()>`,
//! zero competing `*Error` / `*Fault` enums outside `olang-error`, and domain-enum parameters.

use std::path::Path;
use std::str::FromStr;

use olang_error::{OlangError, OlangResult};
use proc_macro2::{Delimiter, TokenStream, TokenTree};

/// Strictness tier for Rust token-stream hygiene verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RustHygieneMode {
    /// Workspace-wide active token-stream and unified-error hygiene checks.
    WorkspaceDefault,
    /// Full Wave 07 strictness adding private `fn` raw `bool` and `// SAFETY:` block checks.
    StrictAllFunctionsAndSafety,
}

/// Kind-letter discriminators of counterfeit OCaml binary magic headers (`"Caml1999"` + letter, excluding PPX `'M'`/`'N'`).
const COUNTERFEIT_OCAML_MAGIC_LETTERS: &[u8] = b"XIOAYZDT";

/// Forbidden unwrapping method names on `Option` and `Result`.
const BANNED_UNWRAP_METHODS: [&str; 5] = [
    "unwrap",
    "expect",
    "unwrap_err",
    "expect_err",
    "unwrap_unchecked",
];

/// Reports whether literal token text `text` embeds a counterfeit `"Caml1999<K>"` binary magic header.
///
/// # Arguments
/// * `text` - Raw `proc_macro2::Literal` token text.
///
/// # Returns
/// `true` if `text` is a string literal containing `"Caml1999"` followed by a banned artifact letter.
fn contains_counterfeit_magic_literal(text: &str) -> bool {
    if !text.contains('"') {
        return false;
    }
    for seg in text.split("Caml1999").skip(1) {
        if seg
            .as_bytes()
            .first()
            .is_some_and(|b| COUNTERFEIT_OCAML_MAGIC_LETTERS.contains(b))
        {
            return true;
        }
    }
    false
}

/// Reports whether `file` resides inside `crates/olang-error/` (the single permitted error-enum crate).
///
/// # Arguments
/// * `file` - Audited Rust source path.
///
/// # Returns
/// `true` when `file` belongs to `crates/olang-error/`.
fn is_olang_error_crate_path(file: &Path) -> bool {
    let norm = crate::normalize_repo_rel_path(file);
    norm.starts_with("crates/olang-error/") || norm.contains("/crates/olang-error/")
}

/// Reports whether a parenthesized parameter token stream contains a raw `: bool` parameter type.
///
/// # Arguments
/// * `params` - Tokens inside a `fn` parameter list `(...)`.
///
/// # Returns
/// `true` if any parameter has bare type `bool`.
fn params_have_raw_bool_type(params: TokenStream) -> bool {
    let ptoks: Vec<TokenTree> = params.into_iter().collect();
    for (idx, tok) in ptoks.iter().enumerate() {
        let is_single_colon = matches!(tok, TokenTree::Punct(p) if p.as_char() == ':')
            && !matches!(
                idx.checked_sub(1).and_then(|prev| ptoks.get(prev)),
                Some(TokenTree::Punct(prev_p)) if prev_p.as_char() == ':'
            );
        let is_followed_by_raw_bool = matches!(
            ptoks.get(idx.saturating_add(1)),
            Some(TokenTree::Ident(ty_ident)) if ty_ident == "bool"
        ) && match ptoks.get(idx.saturating_add(2)) {
            None => true,
            Some(TokenTree::Punct(next_p)) => next_p.as_char() == ',',
            Some(_) => false,
        };
        if is_single_colon && is_followed_by_raw_bool {
            return true;
        }
    }
    false
}

/// Checks a `fn` token at `fn_idx` for forbidden raw `: bool` parameters.
///
/// # Arguments
/// * `file` - Source file path.
/// * `tokens` - Enclosing token slice.
/// * `fn_idx` - Index of the `fn` keyword token.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] if a non-`from_bool*` / `from_binary_flag*` function takes raw `bool`.
fn check_fn_raw_bool_at(file: &Path, tokens: &[TokenTree], fn_idx: usize) -> OlangResult<()> {
    let Some(TokenTree::Ident(fn_ident)) = tokens.get(fn_idx.saturating_add(1)) else {
        return Ok(());
    };
    let fn_name = fn_ident.to_string();
    if fn_name.starts_with("from_bool") || fn_name.starts_with("from_binary_flag") {
        return Ok(());
    }
    let mut scan = fn_idx.saturating_add(2);
    while let Some(tok) = tokens.get(scan) {
        if let TokenTree::Group(grp) = tok
            && grp.delimiter() == Delimiter::Parenthesis
        {
            if params_have_raw_bool_type(grp.stream()) {
                return Err(OlangError::CodeHygieneViolation {
                    file: file.to_path_buf(),
                    line: fn_ident.span().start().line,
                    construct: format!(
                        "function '{fn_name}' takes a raw 'bool' parameter; use a domain enum"
                    ),
                });
            }
            return Ok(());
        }
        scan = scan.saturating_add(1);
    }
    Ok(())
}

/// Checks a `pub` token position for a `pub ... fn` declaration taking a raw `: bool` parameter.
///
/// # Arguments
/// * `file` - Source file path.
/// * `tokens` - Enclosing token slice.
/// * `pub_idx` - Index of the `pub` identifier token.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] if a non-conversion `pub fn` takes a raw `bool`.
fn check_pub_fn_raw_bool(file: &Path, tokens: &[TokenTree], pub_idx: usize) -> OlangResult<()> {
    let mut cur = pub_idx.saturating_add(1);
    while let Some(TokenTree::Ident(qual)) = tokens.get(cur) {
        if matches!(qual.to_string().as_str(), "const" | "async" | "unsafe") {
            cur = cur.saturating_add(1);
        } else {
            break;
        }
    }
    if matches!(tokens.get(cur), Some(TokenTree::Ident(kw)) if kw == "fn") {
        check_fn_raw_bool_at(file, tokens, cur)?;
    }
    Ok(())
}

/// Inspects a bracketed attribute token stream for forbidden `#[allow(...)]` or `#[coverage(off)]`.
///
/// # Arguments
/// * `file` - Source file path.
/// * `line` - 1-based line number of the attribute.
/// * `inner` - Tokens inside `[...]`.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] if `allow` or `coverage` is used.
fn check_attribute_group(file: &Path, line: usize, inner: TokenStream) -> OlangResult<()> {
    let mut iter = inner.into_iter();
    if let Some(TokenTree::Ident(first)) = iter.next() {
        let name = first.to_string();
        if name == "allow" || name == "coverage" {
            return Err(OlangError::CodeHygieneViolation {
                file: file.to_path_buf(),
                line,
                construct: format!("forbidden attribute '#[{name}(...)]'"),
            });
        }
    }
    Ok(())
}

/// Checks `Result < T , E >` starting at `Result` (`res_idx`) for forbidden `String` or `()` error types.
///
/// # Arguments
/// * `file` - Source file path.
/// * `tokens` - Enclosing token slice.
/// * `res_idx` - Index of the `Result` identifier token.
/// * `line` - 1-based line number of `Result`.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] if `Result<..., String>` or `Result<..., ()>` is used.
fn check_weak_result_error_type(
    file: &Path,
    tokens: &[TokenTree],
    res_idx: usize,
    line: usize,
) -> OlangResult<()> {
    let Some(TokenTree::Punct(open_lt)) = tokens.get(res_idx.saturating_add(1)) else {
        return Ok(());
    };
    if open_lt.as_char() != '<' {
        return Ok(());
    }
    let mut depth: i32 = 1;
    let mut top_comma_idx: Option<usize> = None;
    let mut cur = res_idx.saturating_add(2);
    while let Some(tok) = tokens.get(cur) {
        match tok {
            TokenTree::Punct(p) if p.as_char() == '<' => depth = depth.saturating_add(1),
            TokenTree::Punct(p) if p.as_char() == '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
            TokenTree::Punct(p) if p.as_char() == ',' && depth == 1 && top_comma_idx.is_none() => {
                top_comma_idx = Some(cur);
            }
            TokenTree::Group(_)
            | TokenTree::Ident(_)
            | TokenTree::Punct(_)
            | TokenTree::Literal(_) => {}
        }
        cur = cur.saturating_add(1);
    }
    if depth == 0
        && let Some(comma) = top_comma_idx
    {
        let err_slice = tokens.get(comma.saturating_add(1)..cur).unwrap_or(&[]);
        let is_bare_string = matches!(
            err_slice,
            [TokenTree::Ident(id)] if id == "String"
        );
        let is_unit_err = matches!(
            err_slice,
            [TokenTree::Group(g)] if g.delimiter() == Delimiter::Parenthesis && g.stream().is_empty()
        );
        if is_bare_string || is_unit_err {
            return Err(OlangError::CodeHygieneViolation {
                file: file.to_path_buf(),
                line,
                construct: String::from(
                    "forbidden weak 'Result<_, String>' or 'Result<_, ()>'; use OlangResult<T>",
                ),
            });
        }
    }
    Ok(())
}

/// Checks `Ident` token transitions (`panic!`, `Option::unwrap`, `Result<_, String>`, `enum *Error`, `unsafe { ... }`).
///
/// # Arguments
/// * `file` - Source file path.
/// * `source_lines` - Raw source lines (used under strict mode to verify `// SAFETY:`).
/// * `tokens` - Current group's token slice.
/// * `idx` - Index of `ident` inside `tokens`.
/// * `ident` - Current identifier token.
/// * `mode` - Active [`RustHygieneMode`].
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on any forbidden construct.
fn check_ident_hygiene(
    file: &Path,
    source_lines: &[&str],
    tokens: &[TokenTree],
    idx: usize,
    ident: &proc_macro2::Ident,
    mode: RustHygieneMode,
) -> OlangResult<()> {
    let name = ident.to_string();
    let line = ident.span().start().line;
    let next1 = tokens.get(idx.saturating_add(1));
    let next2 = tokens.get(idx.saturating_add(2));
    let next3 = tokens.get(idx.saturating_add(3));

    if matches!(
        name.as_str(),
        "panic" | "todo" | "unimplemented" | "unreachable" | "dbg"
    ) && matches!(next1, Some(TokenTree::Punct(b)) if b.as_char() == '!')
    {
        return Err(OlangError::CodeHygieneViolation {
            file: file.to_path_buf(),
            line,
            construct: format!("forbidden panicking/debug macro '{name}!'"),
        });
    }

    if (name == "Option" || name == "Result")
        && matches!(next1, Some(TokenTree::Punct(c1)) if c1.as_char() == ':')
        && matches!(next2, Some(TokenTree::Punct(c2)) if c2.as_char() == ':')
        && let Some(TokenTree::Ident(ufcs_fn)) = next3
    {
        let ufcs_name = ufcs_fn.to_string();
        if BANNED_UNWRAP_METHODS.contains(&ufcs_name.as_str()) {
            return Err(OlangError::CodeHygieneViolation {
                file: file.to_path_buf(),
                line,
                construct: format!("forbidden UFCS unwrap call '{name}::{ufcs_name}'"),
            });
        }
    }

    if name == "Result" {
        check_weak_result_error_type(file, tokens, idx, line)?;
    }

    if name == "enum"
        && !is_olang_error_crate_path(file)
        && let Some(TokenTree::Ident(enum_ident)) = next1
    {
        let ename = enum_ident.to_string();
        if ename.ends_with("Error") || ename.ends_with("Fault") {
            return Err(OlangError::CodeHygieneViolation {
                file: file.to_path_buf(),
                line,
                construct: format!(
                    "competing error/fault enum '{ename}' outside crates/olang-error/; extend OlangError instead"
                ),
            });
        }
    }

    if name == "pub" {
        check_pub_fn_raw_bool(file, tokens, idx)?;
    }
    if mode == RustHygieneMode::StrictAllFunctionsAndSafety && name == "fn" {
        check_fn_raw_bool_at(file, tokens, idx)?;
    }
    if mode == RustHygieneMode::StrictAllFunctionsAndSafety
        && name == "unsafe"
        && matches!(next1, Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace)
    {
        let start_idx = line.saturating_sub(4);
        let end_idx = line.min(source_lines.len());
        let has_safety = source_lines
            .get(start_idx..end_idx)
            .unwrap_or(&[])
            .iter()
            .any(|l| l.contains("// SAFETY:"));
        if !has_safety {
            return Err(OlangError::CodeHygieneViolation {
                file: file.to_path_buf(),
                line,
                construct: String::from("unsafe block missing preceding '// SAFETY:' comment"),
            });
        }
    }
    if name == "Box"
        && matches!(next1, Some(TokenTree::Punct(lt)) if lt.as_char() == '<')
        && matches!(next2, Some(TokenTree::Ident(dyn_kw)) if dyn_kw == "dyn")
    {
        return Err(OlangError::CodeHygieneViolation {
            file: file.to_path_buf(),
            line,
            construct: String::from("forbidden dynamic trait object 'Box<dyn ...>'"),
        });
    }
    Ok(())
}

/// Recursively scans a `proc_macro2::TokenStream` for forbidden constructs.
///
/// # Arguments
/// * `file` - Source file path for diagnostics.
/// * `source_lines` - Raw UTF-8 lines of `file`.
/// * `stream` - Parsed token stream.
/// * `mode` - Active [`RustHygieneMode`].
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on the first forbidden construct encountered.
fn scan_token_stream(
    file: &Path,
    source_lines: &[&str],
    stream: TokenStream,
    mode: RustHygieneMode,
) -> OlangResult<()> {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    for (idx, tt) in tokens.iter().enumerate() {
        match tt {
            TokenTree::Group(group) => {
                scan_token_stream(file, source_lines, group.stream(), mode)?;
            }
            TokenTree::Punct(punct) if punct.as_char() == '#' => {
                let next1 = tokens.get(idx.saturating_add(1));
                let next2 = tokens.get(idx.saturating_add(2));
                if let Some(TokenTree::Group(grp)) = next1
                    && grp.delimiter() == Delimiter::Bracket
                {
                    check_attribute_group(file, punct.span().start().line, grp.stream())?;
                } else if let Some(TokenTree::Punct(bang)) = next1
                    && bang.as_char() == '!'
                    && let Some(TokenTree::Group(grp)) = next2
                    && grp.delimiter() == Delimiter::Bracket
                {
                    check_attribute_group(file, punct.span().start().line, grp.stream())?;
                }
            }
            TokenTree::Punct(punct) if punct.as_char() == '.' => {
                if let Some(TokenTree::Ident(method)) = tokens.get(idx.saturating_add(1))
                    && let Some(TokenTree::Group(call_grp)) = tokens.get(idx.saturating_add(2))
                    && call_grp.delimiter() == Delimiter::Parenthesis
                {
                    let mname = method.to_string();
                    if BANNED_UNWRAP_METHODS.contains(&mname.as_str()) {
                        return Err(OlangError::CodeHygieneViolation {
                            file: file.to_path_buf(),
                            line: method.span().start().line,
                            construct: format!("forbidden method call '.{mname}()'"),
                        });
                    }
                }
            }
            TokenTree::Ident(ident) => {
                check_ident_hygiene(file, source_lines, &tokens, idx, ident, mode)?;
            }
            TokenTree::Literal(lit) => {
                let text = lit.to_string();
                if contains_counterfeit_magic_literal(&text) {
                    return Err(OlangError::CodeHygieneViolation {
                        file: file.to_path_buf(),
                        line: lit.span().start().line,
                        construct: format!("counterfeit OCaml binary magic literal {text}"),
                    });
                }
            }
            TokenTree::Punct(_) => {}
        }
    }
    Ok(())
}

/// Audits a single Rust source string under the specified [`RustHygieneMode`].
///
/// # Arguments
/// * `path` - File path for error reporting.
/// * `source` - Raw UTF-8 Rust source code.
/// * `mode` - [`RustHygieneMode`] strictness tier.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on lexical errors or forbidden constructs.
pub fn audit_rust_hygiene_with_mode(
    path: &Path,
    source: &str,
    mode: RustHygieneMode,
) -> OlangResult<()> {
    let stream = TokenStream::from_str(source).map_err(|err| OlangError::CodeHygieneViolation {
        file: path.to_path_buf(),
        line: 1,
        construct: format!("lexical error: {err}"),
    })?;
    let source_lines: Vec<&str> = source.lines().collect();
    scan_token_stream(path, &source_lines, stream, mode)
}

/// Audits a single Rust source string under [`RustHygieneMode::WorkspaceDefault`].
///
/// # Arguments
/// * `path` - File path for error reporting.
/// * `source` - Raw UTF-8 Rust source code.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on lexical errors or forbidden constructs.
pub fn audit_rust_hygiene(path: &Path, source: &str) -> OlangResult<()> {
    audit_rust_hygiene_with_mode(path, source, RustHygieneMode::WorkspaceDefault)
}
