// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Token-stream Rust hygiene auditor and `Cargo.lock` crate ban auditor.

use std::path::Path;
use std::str::FromStr;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use serde::Deserialize;

/// Kind-letter discriminators of counterfeit OCaml binary magic headers (`"Caml1999"` + letter, excluding PPX `'M'`/`'N'`).
const COUNTERFEIT_OCAML_MAGIC_LETTERS: &[u8] = b"XIOAYZDT";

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

/// Dynamic error crates banned globally across the entire dependency graph.
const GLOBALLY_BANNED_CRATES: [&str; 6] =
    ["anyhow", "eyre", "color-eyre", "snafu", "failure", "miette"];

/// Macro/utility crates banned as direct dependencies of any first-party `olang-*` crate.
const FIRST_PARTY_BANNED_DEPS: [&str; 8] = [
    "anyhow",
    "eyre",
    "color-eyre",
    "thiserror",
    "snafu",
    "failure",
    "miette",
    "lazy_static",
];

/// Minimal representation of `Cargo.lock` used to audit workspace and transitive dependencies.
#[derive(Debug, Deserialize)]
struct CargoLockfile {
    /// Locked package entries.
    #[serde(default)]
    package: Vec<LockedPackage>,
}

/// Single `[[package]]` entry in `Cargo.lock`.
#[derive(Debug, Deserialize)]
struct LockedPackage {
    /// Crate name.
    name: String,
    /// Direct dependency entries (`"<crate>"` or `"<crate> <version>"`).
    #[serde(default)]
    dependencies: Vec<String>,
}

/// Reports whether a parenthesized parameter token stream contains a raw `: bool` parameter type.
///
/// # Arguments
/// * `params` - Tokens inside a `pub fn` parameter list `(...)`.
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

/// Checks a `pub` token position for a `pub ... fn` declaration taking a raw `: bool` parameter.
///
/// Explicit boolean-value conversion constructors (`from_bool*`, `from_binary_flag*`) are allowed.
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
    let Some(TokenTree::Ident(fn_kw)) = tokens.get(cur) else {
        return Ok(());
    };
    if fn_kw != "fn" {
        return Ok(());
    }
    let Some(TokenTree::Ident(fn_ident)) = tokens.get(cur.saturating_add(1)) else {
        return Ok(());
    };
    let fn_name = fn_ident.to_string();
    if fn_name.starts_with("from_bool") || fn_name.starts_with("from_binary_flag") {
        return Ok(());
    }
    let mut scan = cur.saturating_add(2);
    while let Some(tok) = tokens.get(scan) {
        if let TokenTree::Group(grp) = tok
            && grp.delimiter() == Delimiter::Parenthesis
        {
            if params_have_raw_bool_type(grp.stream()) {
                return Err(OlangError::CodeHygieneViolation {
                    file: file.to_path_buf(),
                    line: fn_ident.span().start().line,
                    construct: format!(
                        "public function '{fn_name}' takes a raw 'bool' parameter; use a domain enum"
                    ),
                });
            }
            return Ok(());
        }
        scan = scan.saturating_add(1);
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

/// Recursively scans a `proc_macro2::TokenStream` for panicking calls, `#[allow]`, and `Box<dyn ...>`.
///
/// # Arguments
/// * `file` - Source file path for diagnostics.
/// * `stream` - Parsed token stream (string literals are atomic `Literal` tokens and never false-positive).
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on the first forbidden construct encountered.
fn scan_token_stream(file: &Path, stream: TokenStream) -> OlangResult<()> {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    for (idx, tt) in tokens.iter().enumerate() {
        match tt {
            TokenTree::Group(group) => {
                scan_token_stream(file, group.stream())?;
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
                    if mname == "unwrap" || mname == "expect" {
                        return Err(OlangError::CodeHygieneViolation {
                            file: file.to_path_buf(),
                            line: method.span().start().line,
                            construct: format!("forbidden method call '.{mname}()'"),
                        });
                    }
                }
            }
            TokenTree::Ident(ident) => {
                let name = ident.to_string();
                let next1 = tokens.get(idx.saturating_add(1));
                let next2 = tokens.get(idx.saturating_add(2));
                let is_panic_macro = matches!(
                    name.as_str(),
                    "panic" | "todo" | "unimplemented" | "unreachable" | "dbg"
                );
                if is_panic_macro
                    && let Some(TokenTree::Punct(bang)) = next1
                    && bang.as_char() == '!'
                {
                    return Err(OlangError::CodeHygieneViolation {
                        file: file.to_path_buf(),
                        line: ident.span().start().line,
                        construct: format!("forbidden panicking/debug macro '{name}!'"),
                    });
                }
                if name == "pub" {
                    check_pub_fn_raw_bool(file, &tokens, idx)?;
                }
                if name == "Box"
                    && let Some(TokenTree::Punct(lt)) = next1
                    && lt.as_char() == '<'
                    && let Some(TokenTree::Ident(dyn_kw)) = next2
                    && dyn_kw == "dyn"
                {
                    return Err(OlangError::CodeHygieneViolation {
                        file: file.to_path_buf(),
                        line: ident.span().start().line,
                        construct: String::from("forbidden dynamic trait object 'Box<dyn ...>'"),
                    });
                }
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

/// Audits a single Rust source string for forbidden `unwrap`, `expect`, panic macros, `Box<dyn>`, and `#[allow]`.
///
/// # Arguments
/// * `path` - File path for error reporting.
/// * `source` - Raw UTF-8 Rust source code.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] on lexical errors or forbidden constructs.
pub fn audit_rust_hygiene(path: &Path, source: &str) -> OlangResult<()> {
    let stream = TokenStream::from_str(source).map_err(|err| OlangError::CodeHygieneViolation {
        file: path.to_path_buf(),
        line: 1,
        construct: format!("lexical error: {err}"),
    })?;
    scan_token_stream(path, stream)
}

/// Verifies that `Cargo.lock` contains none of the banned error/macro crates (`anyhow`, `thiserror`, etc.).
///
/// # Arguments
/// * `cargo_lock_path` - Path to `Cargo.lock`.
/// * `fs` - [`FsPort`] used to read `Cargo.lock`.
///
/// # Errors
/// Returns [`OlangError::ManifestParse`] on invalid TOML or [`OlangError::CodeHygieneViolation`] if a banned crate is locked.
pub fn audit_cargo_lock_bans(cargo_lock_path: &Path, fs: &dyn FsPort) -> OlangResult<()> {
    let content = fs.read_to_string(cargo_lock_path)?;
    let parsed: CargoLockfile =
        toml::from_str(&content).map_err(|err| OlangError::ManifestParse {
            path: cargo_lock_path.to_path_buf(),
            message: err.to_string(),
        })?;
    for pkg in &parsed.package {
        if GLOBALLY_BANNED_CRATES.contains(&pkg.name.as_str()) {
            return Err(OlangError::CodeHygieneViolation {
                file: cargo_lock_path.to_path_buf(),
                line: 1,
                construct: format!(
                    "banned dependency crate '{}' present in Cargo.lock",
                    pkg.name
                ),
            });
        }
        if pkg.name.starts_with("olang-") {
            for dep_entry in &pkg.dependencies {
                let dep_name = dep_entry.split_whitespace().next().unwrap_or(dep_entry);
                if FIRST_PARTY_BANNED_DEPS.contains(&dep_name) {
                    return Err(OlangError::CodeHygieneViolation {
                        file: cargo_lock_path.to_path_buf(),
                        line: 1,
                        construct: format!(
                            "first-party crate '{}' depends on banned crate '{dep_name}'",
                            pkg.name
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Runs the complete workspace hygiene audit across all `.rs` files and `Cargo.lock`.
///
/// # Arguments
/// * `repo_root` - Root directory of the `olang` workspace.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Number of `.rs` files scanned cleanly.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`], [`OlangError::ManifestParse`], or [`OlangError::Io`].
pub fn audit_workspace_hygiene(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<usize> {
    audit_cargo_lock_bans(&repo_root.join("Cargo.lock"), fs)?;

    let files = fs.list_files_recursive(repo_root)?;
    let mut rs_count: usize = 0;
    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);
        if crate::has_ascii_ext(&rel_str, "rs") {
            let source = fs.read_to_string(&full_path)?;
            audit_rust_hygiene(&full_path, &source)?;
            rs_count = rs_count.saturating_add(1);
        }
    }
    Ok(rs_count)
}
