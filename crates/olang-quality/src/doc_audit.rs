// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% documentation coverage auditor for Rust (`syn`), Python (`lit.cfg.py`), IRDL, C headers, and OCaml `stdlib` files.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use quote::ToTokens;
use syn::{Attribute, Fields, FnArg, ImplItem, Item, Pat, ReturnType, Signature, TraitItem};

pub use crate::wasm_doc_audit::{audit_js_ts_module_source, audit_wat_source, audit_wit_source};

/// Triple-quote delimiter required at the start of Python docstrings.
const PY_DOCSTRING_DELIM: &str = r#""""#;

/// Concatenates all `#[doc = "..."]` attributes into a single newline-joined string.
///
/// # Arguments
/// * `attrs` - Slice of `syn` attributes attached to an item or file.
///
/// # Returns
/// Trimmed documentation text (empty if undocumented).
fn extract_doc_text(attrs: &[Attribute]) -> String {
    let mut lines = Vec::new();
    for attr in attrs {
        if let syn::Meta::NameValue(nv) = &attr.meta
            && nv.path.is_ident("doc")
            && let syn::Expr::Lit(expr_lit) = &nv.value
            && let syn::Lit::Str(lit_str) = &expr_lit.lit
        {
            lines.push(lit_str.value());
        }
    }
    let sep = String::from_utf8_lossy(&[0x0A_u8]);
    lines.join(&sep).trim().to_owned()
}

/// Ensures `attrs` contains non-empty rustdoc prose.
///
/// # Arguments
/// * `file` - Source file path for error reporting.
/// * `kind` - Item category (`"file"`, `"module"`, `"struct"`, `"enum"`, `"trait"`, `"field"`, `"variant"`).
/// * `name` - Item identifier.
/// * `attrs` - Attributes attached to the item.
///
/// # Returns
/// Extracted documentation text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if documentation is missing or blank.
fn require_doc(
    file: &Path,
    kind: &'static str,
    name: &str,
    attrs: &[Attribute],
) -> OlangResult<String> {
    let doc = extract_doc_text(attrs);
    if doc.is_empty() {
        return Err(OlangError::DocCoverageViolation {
            file: file.to_path_buf(),
            item_kind: kind,
            item_name: name.to_owned(),
            missing_element: format!("missing rustdoc comment on {kind}"),
        });
    }
    Ok(doc)
}

/// Audits struct or enum variant named fields for 100% field documentation.
///
/// # Arguments
/// * `file` - Source file path.
/// * `owner` - Enclosing struct or variant name.
/// * `fields` - `syn::Fields` collection to inspect.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if any named field lacks documentation.
fn audit_fields(file: &Path, owner: &str, fields: &Fields) -> OlangResult<()> {
    if let Fields::Named(named) = fields {
        for field in &named.named {
            let field_name = field.ident.as_ref().map_or_default(ToString::to_string);
            let qualified = format!("{owner}.{field_name}");
            let _ = require_doc(file, "field", &qualified, &field.attrs)?;
        }
    }
    Ok(())
}

/// Extracts the parameter identifier from a typed function argument pattern.
///
/// # Arguments
/// * `pat` - Parameter pattern in a Rust function signature.
///
/// # Returns
/// Parameter identifier string (or `"_"` for destructured/wildcard patterns).
fn extract_param_name(pat: &Pat) -> String {
    if let Pat::Ident(pat_ident) = pat {
        pat_ident.ident.to_string()
    } else {
        String::from("_")
    }
}

/// Audits a Rust function or method for doc presence, `# Arguments` per parameter, and `# Errors`.
///
/// # Arguments
/// * `file` - Source file path.
/// * `qual_name` - Qualified function or method name.
/// * `sig` - Parsed `syn::Signature`.
/// * `attrs` - Function attributes.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if docs, argument entries, `# Returns`, or `# Errors` are missing.
fn audit_fn_signature(
    file: &Path,
    qual_name: &str,
    sig: &Signature,
    attrs: &[Attribute],
) -> OlangResult<()> {
    let doc = require_doc(file, "function", qual_name, attrs)?;

    let mut param_names = Vec::new();
    for input in &sig.inputs {
        if let FnArg::Typed(pat_type) = input {
            let pname = extract_param_name(&pat_type.pat);
            if !pname.starts_with('_') {
                param_names.push(pname);
            }
        }
    }

    if !param_names.is_empty() {
        if !doc.contains("# Arguments") {
            return Err(OlangError::DocCoverageViolation {
                file: file.to_path_buf(),
                item_kind: "argument",
                item_name: qual_name.to_owned(),
                missing_element: String::from("missing '# Arguments' section"),
            });
        }
        for pname in &param_names {
            let needle = format!("`{pname}`");
            if !doc.contains(&needle) {
                return Err(OlangError::DocCoverageViolation {
                    file: file.to_path_buf(),
                    item_kind: "argument",
                    item_name: qual_name.to_owned(),
                    missing_element: format!("parameter `{pname}` not documented in '# Arguments'"),
                });
            }
        }
    }

    if let ReturnType::Type(_, ret_ty) = &sig.output {
        let ret_tokens = ret_ty.to_token_stream().to_string();
        let is_unit_return = matches!(ret_tokens.as_str(), "()" | "!" | "OlangResult < () >")
            || ret_tokens.starts_with("Result < () ,");
        if !is_unit_return && !doc.contains("# Returns") {
            return Err(OlangError::DocCoverageViolation {
                file: file.to_path_buf(),
                item_kind: "return",
                item_name: qual_name.to_owned(),
                missing_element: String::from("non-unit function missing '# Returns' section"),
            });
        }
        let is_fallible = ret_tokens.contains("OlangResult") || ret_tokens.starts_with("Result <");
        if is_fallible && !doc.contains("# Errors") {
            return Err(OlangError::DocCoverageViolation {
                file: file.to_path_buf(),
                item_kind: "function",
                item_name: qual_name.to_owned(),
                missing_element: String::from("fallible function missing '# Errors' section"),
            });
        }
    }
    Ok(())
}

/// Audits inherent `impl` items (`fn` and `const`) on a Rust type.
///
/// # Arguments
/// * `file` - Source file path.
/// * `ty_name` - Self type name string.
/// * `impl_items` - Items inside the inherent `impl` block.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on undocumented methods or associated constants.
fn audit_inherent_impl_items(
    file: &Path,
    ty_name: &str,
    impl_items: &[ImplItem],
) -> OlangResult<()> {
    for iitem in impl_items {
        if let ImplItem::Fn(ifn) = iitem {
            let mname = format!("{ty_name}::{}", ifn.sig.ident);
            audit_fn_signature(file, &mname, &ifn.sig, &ifn.attrs)?;
        } else if let ImplItem::Const(iconst) = iitem {
            let cname = format!("{ty_name}::{}", iconst.ident);
            let _ = require_doc(file, "const", &cname, &iconst.attrs)?;
        }
    }
    Ok(())
}

/// Recursively audits all items inside a Rust module or file AST.
///
/// # Arguments
/// * `file` - Source file path.
/// * `items` - Slice of `syn::Item` nodes.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on any undocumented item.
fn audit_rust_items(file: &Path, items: &[Item]) -> OlangResult<()> {
    for item in items {
        if let Item::Mod(item_mod) = item {
            let name = item_mod.ident.to_string();
            let _ = require_doc(file, "module", &name, &item_mod.attrs)?;
            if let Some((_, nested)) = &item_mod.content {
                audit_rust_items(file, nested)?;
            }
        } else if let Item::Struct(item_struct) = item {
            let name = item_struct.ident.to_string();
            let _ = require_doc(file, "struct", &name, &item_struct.attrs)?;
            audit_fields(file, &name, &item_struct.fields)?;
        } else if let Item::Enum(item_enum) = item {
            let name = item_enum.ident.to_string();
            let _ = require_doc(file, "enum", &name, &item_enum.attrs)?;
            for variant in &item_enum.variants {
                let vname = format!("{name}::{}", variant.ident);
                let _ = require_doc(file, "variant", &vname, &variant.attrs)?;
                audit_fields(file, &vname, &variant.fields)?;
            }
        } else if let Item::Trait(item_trait) = item {
            let tname = item_trait.ident.to_string();
            let _ = require_doc(file, "trait", &tname, &item_trait.attrs)?;
            for titem in &item_trait.items {
                if let TraitItem::Fn(tfn) = titem {
                    let mname = format!("{tname}::{}", tfn.sig.ident);
                    audit_fn_signature(file, &mname, &tfn.sig, &tfn.attrs)?;
                }
            }
        } else if let Item::Impl(item_impl) = item {
            if item_impl.trait_.is_none() {
                let ty_name = item_impl.self_ty.to_token_stream().to_string();
                audit_inherent_impl_items(file, &ty_name, &item_impl.items)?;
            }
        } else if let Item::Fn(item_fn) = item {
            let fname = item_fn.sig.ident.to_string();
            audit_fn_signature(file, &fname, &item_fn.sig, &item_fn.attrs)?;
        } else if let Item::Type(item_ty) = item {
            let _ = require_doc(file, "type", &item_ty.ident.to_string(), &item_ty.attrs)?;
        } else if let Item::Const(item_const) = item {
            let _ = require_doc(
                file,
                "const",
                &item_const.ident.to_string(),
                &item_const.attrs,
            )?;
        }
    }
    Ok(())
}

/// Audits a single Rust source file for 100% file, module, type, field, function, and arg docs.
///
/// # Arguments
/// * `path` - Path of the `.rs` file.
/// * `source` - UTF-8 Rust source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on parse errors or missing documentation.
pub fn audit_rust_source(path: &Path, source: &str) -> OlangResult<()> {
    let parsed = syn::parse_file(source).map_err(|err| OlangError::DocCoverageViolation {
        file: path.to_path_buf(),
        item_kind: "file",
        item_name: path.display().to_string(),
        missing_element: format!("Rust syntax error: {err}"),
    })?;
    let _ = require_doc(path, "file", &path.display().to_string(), &parsed.attrs)?;
    audit_rust_items(path, &parsed.items)
}

/// Audits a Python script (`lit.cfg.py`) for top-level module docstring and function/class docstrings.
///
/// # Arguments
/// * `path` - Path of the `.py` file.
/// * `source` - UTF-8 Python source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the module or any `def`/`class` lacks a docstring.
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
        let is_decl = trimmed.starts_with("def ") || trimmed.starts_with("class ");
        if is_decl {
            let next_doc = lines
                .get(idx.saturating_add(1))
                .map(|s| s.trim())
                .is_some_and(|s| s.starts_with(PY_DOCSTRING_DELIM));
            if !next_doc {
                return Err(OlangError::DocCoverageViolation {
                    file: path.to_path_buf(),
                    item_kind: "function",
                    item_name: trimmed.to_owned(),
                    missing_element: String::from("Python def/class must begin with a docstring"),
                });
            }
        }
    }
    Ok(())
}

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

/// Audits a C FFI header file (`*.h`) for a top-of-file documentation banner (`//===---` or `/**`).
///
/// # Arguments
/// * `path` - Path of the `.h` header file.
/// * `source` - UTF-8 C header source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the header lacks a file documentation comment.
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
    Ok(())
}

/// Audits a clean-room OCaml stdlib unit (`stdlib/*.ml` or `stdlib/*.mli`) for a top-of-file `(**` doc comment.
///
/// # Arguments
/// * `path` - Path of the `.ml` or `.mli` unit.
/// * `source` - UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if no `(**` ocamldoc comment appears in the first 10 lines.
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

/// Reports whether a repository-relative path is a clean-room OCaml stdlib unit (`stdlib/*.{ml,mli}`).
///
/// # Arguments
/// * `rel_str` - Repository-relative path string (forward-slash or backslash separated).
///
/// # Returns
/// `true` iff `rel_str` resides under `stdlib/` and ends in `.ml` or `.mli`.
#[must_use]
pub fn is_stdlib_ocaml_unit(rel_str: &str) -> bool {
    let norm = crate::normalize_repo_rel_path(Path::new(rel_str));
    norm.starts_with("stdlib/")
        && matches!(
            Path::new(&norm).extension().and_then(|e| e.to_str()),
            Some("ml" | "mli")
        )
}

/// Reports whether `rel_str` is a `JavaScript` or `TypeScript` file (`.mjs`, `.js`, `.d.ts`, `.ts`).
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
///
/// # Returns
/// `true` if `rel_str` ends with `.mjs`, `.js`, `.d.ts`, or `.ts`.
#[must_use]
pub fn is_js_or_ts_module(rel_str: &str) -> bool {
    crate::has_ascii_ext(rel_str, "mjs")
        || crate::has_ascii_ext(rel_str, "js")
        || crate::has_ascii_ext(rel_str, "ts")
}

/// Audits a single repository file when its extension matches an audited language.
///
/// # Arguments
/// * `rel_str` - Normalized repository-relative path string.
/// * `full_path` - Full path to read via `fs`.
/// * `fs` - [`FsPort`] used to read UTF-8 source contents.
///
/// # Returns
/// `Ok(Some(audit_result))` if `rel_str` is an audited source file, or `Ok(None)` if ignored by doc audits.
///
/// # Errors
/// Returns [`OlangError::Io`] or [`OlangError::Utf8`] if reading `full_path` fails.
pub fn audit_single_repo_file_docs(
    rel_str: &str,
    full_path: &Path,
    fs: &dyn FsPort,
) -> OlangResult<Option<OlangResult<()>>> {
    if crate::has_ascii_ext(rel_str, "rs") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_rust_source(full_path, &src)))
    } else if crate::has_ascii_ext(rel_str, "py") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_python_source(full_path, &src)))
    } else if crate::has_ascii_ext(rel_str, "ps1") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_powershell_source(full_path, &src)))
    } else if rel_str.ends_with(".irdl.mlir") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_irdl_source(full_path, &src)))
    } else if crate::has_ascii_ext(rel_str, "h") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_c_header_source(full_path, &src)))
    } else if is_stdlib_ocaml_unit(rel_str) {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_ocaml_unit_source(full_path, &src)))
    } else if is_js_or_ts_module(rel_str) {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_js_ts_module_source(full_path, &src)))
    } else if crate::has_ascii_ext(rel_str, "wat") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_wat_source(full_path, &src)))
    } else if crate::has_ascii_ext(rel_str, "wit") {
        let src = fs.read_to_string(full_path)?;
        Ok(Some(audit_wit_source(full_path, &src)))
    } else {
        Ok(None)
    }
}

/// Audits 100% of tracked source, header, script, stdlib, and WASM files in `repo_root`.
///
/// # Arguments
/// * `repo_root` - Root path of the `olang` workspace.
/// * `fs` - [`FsPort`] used to list and read files.
///
/// # Returns
/// Number of source files verified for 100% documentation coverage.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] or [`OlangError::Io`] on any violation.
pub fn audit_workspace_docs(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<usize> {
    let files = fs.list_files_recursive(repo_root)?;
    let mut checked: usize = 0;
    for full_path in files {
        let rel = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if crate::classify_repo_rel_path(rel).is_ephemeral() {
            continue;
        }
        let rel_str = crate::normalize_repo_rel_path(rel);
        if let Some(audit_res) = audit_single_repo_file_docs(&rel_str, &full_path, fs)? {
            audit_res?;
            checked = checked.saturating_add(1);
        }
    }
    Ok(checked)
}
