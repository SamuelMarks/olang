// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `syn`-based 100% documentation coverage auditor for Rust (`*.rs`) files.
//!
//! Enforces `//!` file-level module prose, `///` item/field/variant docs, `# Arguments` naming
//! every non-`_` parameter (including destructured bindings), `# Returns`, `# Errors`, and `# Safety`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use quote::ToTokens;
use syn::{Attribute, Fields, FnArg, ImplItem, Item, Pat, ReturnType, Signature, TraitItem};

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
    lines.join("\n").trim().to_owned()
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

/// Audits a `syn` named-fields punctuation list for 100% field documentation.
///
/// # Arguments
/// * `file` - Source file path.
/// * `owner` - Enclosing struct, union, or enum variant name.
/// * `named` - Named fields inside the declaration.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if any named field lacks documentation.
fn audit_named_fields(
    file: &Path,
    owner: &str,
    named: &syn::punctuated::Punctuated<syn::Field, syn::Token![,]>,
) -> OlangResult<()> {
    for field in named {
        let field_name = field.ident.as_ref().map_or_default(ToString::to_string);
        let qualified = format!("{owner}.{field_name}");
        let _ = require_doc(file, "field", &qualified, &field.attrs)?;
    }
    Ok(())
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
        audit_named_fields(file, owner, &named.named)?;
    }
    Ok(())
}

/// Recursively collects every non-`_` bound identifier inside a function parameter pattern.
///
/// # Arguments
/// * `pat` - Parameter pattern in a Rust function signature.
/// * `out` - Output buffer receiving non-underscore parameter identifier strings.
fn collect_pat_param_names(pat: &Pat, out: &mut Vec<String>) {
    if let Pat::Ident(pat_ident) = pat {
        let ident_str = pat_ident.ident.to_string();
        if !ident_str.starts_with('_') {
            out.push(ident_str);
        }
        if let Some((_, subpat)) = &pat_ident.subpat {
            collect_pat_param_names(subpat, out);
        }
    } else if let Pat::Tuple(tup) = pat {
        for elem in &tup.elems {
            collect_pat_param_names(elem, out);
        }
    } else if let Pat::TupleStruct(ts) = pat {
        for elem in &ts.elems {
            collect_pat_param_names(elem, out);
        }
    } else if let Pat::Slice(sl) = pat {
        for elem in &sl.elems {
            collect_pat_param_names(elem, out);
        }
    } else if let Pat::Struct(st) = pat {
        for fp in &st.fields {
            collect_pat_param_names(&fp.pat, out);
        }
    } else if let Pat::Paren(paren) = pat {
        collect_pat_param_names(&paren.pat, out);
    } else if let Pat::Reference(pref) = pat {
        collect_pat_param_names(&pref.pat, out);
    }
}

/// Audits a Rust function or method for doc presence, `# Arguments`, `# Returns`, `# Errors`, and `# Safety`.
///
/// # Arguments
/// * `file` - Source file path.
/// * `qual_name` - Qualified function or method name.
/// * `sig` - Parsed `syn::Signature`.
/// * `attrs` - Function attributes.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if docs, argument entries, `# Returns`, `# Errors`, or `# Safety` are missing.
fn audit_fn_signature(
    file: &Path,
    qual_name: &str,
    sig: &Signature,
    attrs: &[Attribute],
) -> OlangResult<()> {
    let doc = require_doc(file, "function", qual_name, attrs)?;

    if sig.unsafety.is_some() && !doc.contains("# Safety") {
        return Err(OlangError::DocCoverageViolation {
            file: file.to_path_buf(),
            item_kind: "safety",
            item_name: qual_name.to_owned(),
            missing_element: String::from("unsafe fn missing '# Safety' section"),
        });
    }

    let mut param_names = Vec::new();
    for input in &sig.inputs {
        if let FnArg::Typed(pat_type) = input {
            collect_pat_param_names(&pat_type.pat, &mut param_names);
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

/// Audits a `syn::ItemTrait` declaration (including `# Safety` on `unsafe trait`) and its associated items.
///
/// # Arguments
/// * `file` - Source file path.
/// * `item_trait` - Parsed `syn::ItemTrait`.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] if the trait, `# Safety`, or any associated item lacks docs.
fn audit_trait_item(file: &Path, item_trait: &syn::ItemTrait) -> OlangResult<()> {
    let tname = item_trait.ident.to_string();
    let doc = require_doc(file, "trait", &tname, &item_trait.attrs)?;
    if item_trait.unsafety.is_some() && !doc.contains("# Safety") {
        return Err(OlangError::DocCoverageViolation {
            file: file.to_path_buf(),
            item_kind: "safety",
            item_name: tname,
            missing_element: String::from("unsafe trait missing '# Safety' section"),
        });
    }
    for titem in &item_trait.items {
        if let TraitItem::Fn(tfn) = titem {
            let mname = format!("{tname}::{}", tfn.sig.ident);
            audit_fn_signature(file, &mname, &tfn.sig, &tfn.attrs)?;
        } else if let TraitItem::Type(tty) = titem {
            let atname = format!("{tname}::{}", tty.ident);
            let _ = require_doc(file, "type", &atname, &tty.attrs)?;
        } else if let TraitItem::Const(tconst) = titem {
            let acname = format!("{tname}::{}", tconst.ident);
            let _ = require_doc(file, "const", &acname, &tconst.attrs)?;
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
        } else if let Item::Union(item_union) = item {
            let name = item_union.ident.to_string();
            let _ = require_doc(file, "union", &name, &item_union.attrs)?;
            audit_named_fields(file, &name, &item_union.fields.named)?;
        } else if let Item::Trait(item_trait) = item {
            audit_trait_item(file, item_trait)?;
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
        } else if let Item::Static(item_static) = item {
            let _ = require_doc(
                file,
                "static",
                &item_static.ident.to_string(),
                &item_static.attrs,
            )?;
        }
    }
    Ok(())
}

/// Audits an already-parsed `syn::File` AST for 100% file, module, type, field, function, arg, and safety docs.
///
/// # Arguments
/// * `path` - Path of the `.rs` file.
/// * `parsed` - Parsed `syn::File` syntax tree.
///
/// # Errors
/// Returns [`OlangError::DocCoverageViolation`] on missing documentation.
pub fn audit_rust_parsed_file(path: &Path, parsed: &syn::File) -> OlangResult<()> {
    let _ = require_doc(path, "file", &path.display().to_string(), &parsed.attrs)?;
    audit_rust_items(path, &parsed.items)
}

/// Audits a single Rust source file for 100% file, module, type, field, function, arg, and safety docs.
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
    audit_rust_parsed_file(path, &parsed)
}
