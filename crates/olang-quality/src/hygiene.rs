// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Token-stream Rust hygiene auditor, `Cargo.lock` crate ban auditor, and `pre-push` hook checker.

use std::path::Path;
use std::str::FromStr;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use serde::Deserialize;

/// Dynamic error crates banned globally across the entire dependency graph.
const GLOBALLY_BANNED_CRATES: [&str; 6] = [
    "anyhow",
    "eyre",
    "color-eyre",
    "snafu",
    "failure",
    "miette",
];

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
                    "panic" | "todo" | "unimplemented" | "unreachable"
                );
                if is_panic_macro
                    && let Some(TokenTree::Punct(bang)) = next1
                    && bang.as_char() == '!'
                {
                    return Err(OlangError::CodeHygieneViolation {
                        file: file.to_path_buf(),
                        line: ident.span().start().line,
                        construct: format!("forbidden panicking macro '{name}!'"),
                    });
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
            TokenTree::Punct(_) | TokenTree::Literal(_) => {}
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
                construct: format!("banned dependency crate '{}' present in Cargo.lock", pkg.name),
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

/// Verifies that `.git/hooks/pre-push` exists, is executable, and terminates with `exit 1`.
///
/// # Arguments
/// * `repo_root` - Root path of the `olang` workspace.
/// * `fs` - [`FsPort`] used to inspect `.git/hooks/pre-push`.
///
/// # Errors
/// Returns [`OlangError::CodeHygieneViolation`] or [`OlangError::Io`] if the hook is missing, non-executable, or permissive.
pub fn verify_pre_push_blocker(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<()> {
    let hook_path = repo_root.join(".git").join("hooks").join("pre-push");
    if !fs.exists(&hook_path) || !fs.is_executable(&hook_path) {
        return Err(OlangError::CodeHygieneViolation {
            file: hook_path,
            line: 1,
            construct: String::from(".git/hooks/pre-push must exist and be executable"),
        });
    }
    let body = fs.read_to_string(&hook_path)?;
    if !body.contains("exit 1") {
        return Err(OlangError::CodeHygieneViolation {
            file: hook_path,
            line: 1,
            construct: String::from(".git/hooks/pre-push must enforce 'exit 1'"),
        });
    }
    Ok(())
}

/// Runs the complete workspace hygiene audit across all `.rs` files, `Cargo.lock`, and `.git/hooks/pre-push`.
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
    verify_pre_push_blocker(repo_root, fs)?;
    audit_cargo_lock_bans(&repo_root.join("Cargo.lock"), fs)?;

    let files = fs.list_files_recursive(repo_root)?;
    let mut rs_count: usize = 0;
    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        let rel_str = rel.to_string_lossy();
        if rel_str.starts_with(".git/") || rel_str.starts_with("target/") {
            continue;
        }
        if rel_str.ends_with(".rs") {
            let source = fs.read_to_string(&full_path)?;
            audit_rust_hygiene(&full_path, &source)?;
            rs_count = rs_count.saturating_add(1);
        }
    }
    Ok(rs_count)
}
