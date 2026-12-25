// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! AST, `.ocmi`, `.ocmt`, and `olang-sema` declaration and inferred-signature documentation extractor.

use super::odoc_parser::{ParsedOcamlDoc, parse_odoc_text};
use super::render_html_md_man::{
    collect_type_decls, format_ocaml_val_ident, format_rec_module_sig, format_struct_external_sig,
    format_struct_module_sig, mod_type_name_str, push_leaf_target, summarize_let_signature,
    unparse_single_sig_kind, unparse_single_sig_node, unparse_single_struct_kind,
    unparse_single_struct_node,
};
use super::{
    ClassFlavor, DocExtractCtx, DocItem, DocItemKind, DocModule, DocPageKind, RawDocTarget,
    TopScopeFlag, attach_scoped_comments, build_comment_index, collect_class_type_decls,
    collect_struct_class_decls, find_ident_offset_in_range, parse_mld_page,
};
use crate::dep_tool::module_name_of_file;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_sema::SemaConfig;
use olang_sema::TypedModule;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::cmi::CompiledTypedArtifact;
use olang_sema::cmi::format_sig_body_canonical;
use olang_sema::resolve::Namespace;
use olang_sema::resolve::value_name_key;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::SemSig;
use olang_sema::types::SigId;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::ModTypeName;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::lexer::tokenize_with_comments;
use olang_syntax::parser::parse_implementation_with_source_map;
use olang_syntax::parser::parse_interface_with_source_map;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::PatId;
use olang_types::compiler::SigItemId;
use olang_types::compiler::StructItemId;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::path::Path;

/// Parses an `.mli`, `.ml`, or `.mld` source buffer into a structured [`DocModule`].
///
/// Runs `olang-sema` type inference automatically on `.ml` and `.mli` units (with graceful AST
/// fallback if external `-I` interfaces are unavailable) and parses `.mld` files as narrative pages.
///
/// # Arguments
/// * `path` - Source `.mli`, `.ml`, or `.mld` path.
/// * `source` - Raw UTF-8 OCaml or `odoc` narrative text.
///
/// # Returns
/// Extracted [`DocModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors in `.ml`/`.mli` files.
pub fn extract_module_docs(path: &Path, source: &str) -> OlangResult<DocModule> {
    if path.extension().and_then(|e| e.to_str()) == Some("mld") {
        return Ok(parse_mld_page(path, source));
    }
    extract_module_docs_with_sema(path, source, &SemaConfig::default(), None)
}

/// Parses an `.mli`, `.ml`, or `.mld` source buffer using explicit `olang-sema` `-I` configuration.
///
/// # Arguments
/// * `path` - Source `.mli`, `.ml`, or `.mld` path.
/// * `source` - Raw UTF-8 OCaml or `.mld` text.
/// * `config` - [`SemaConfig`] supplying `-I` / `-H` `.ocmi` search directories.
/// * `fs` - Optional [`FsPort`] for loading `.ocmi` interfaces.
///
/// # Returns
/// Type-enriched [`DocModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors in `.ml`/`.mli` sources.
pub fn extract_module_docs_with_sema(
    path: &Path,
    source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<DocModule> {
    if path.extension().and_then(|e| e.to_str()) == Some("mld") {
        return Ok(parse_mld_page(path, source));
    }
    let normalized_buf;
    let eff_src = if source.contains('\r') {
        normalized_buf = source.replace("\r\n", "\n").replace('\r', "\n");
        normalized_buf.as_str()
    } else {
        source
    };
    let module_name = module_name_of_file(path);
    let (_tokens, comments, _lex_smap) = tokenize_with_comments(path, eff_src)?;
    let is_mli = path.extension().and_then(|e| e.to_str()) == Some("mli");

    let mut sema_cfg = config.clone();
    sema_cfg.emit_ocmi_output = None;
    sema_cfg.warning_filters = olang_error::warnings::WarningFilterSet::default();
    let typed_opt = if is_mli {
        check_interface(path, eff_src, &sema_cfg, fs).ok()
    } else {
        check_implementation(path, eff_src, &sema_cfg, fs).ok()
    };

    if is_mli {
        let (iface, resolved_sm) = parse_interface_with_source_map(path, eff_src)?;
        let cidx = build_comment_index(eff_src, &resolved_sm, &comments);
        let ctx = DocExtractCtx {
            arena: &iface.arena,
            smap: &resolved_sm,
            cidx: &cidx,
            typed: typed_opt.as_ref(),
            sig_body: typed_opt.as_ref().map(|t| &t.sig_body),
        };
        let raw_items = collect_sig_items(ctx, &iface.items)?;
        let (module_doc, items) = attach_scoped_comments(
            &cidx,
            (0, eff_src.len()),
            raw_items,
            TopScopeFlag::RootModule,
        );
        Ok(DocModule {
            module_name,
            page_kind: DocPageKind::ApiModule,
            module_doc,
            items,
        })
    } else {
        let (unit, resolved_sm) = parse_implementation_with_source_map(path, eff_src)?;
        let cidx = build_comment_index(eff_src, &resolved_sm, &comments);
        let ctx = DocExtractCtx {
            arena: &unit.arena,
            smap: &resolved_sm,
            cidx: &cidx,
            typed: typed_opt.as_ref(),
            sig_body: typed_opt.as_ref().map(|t| &t.sig_body),
        };
        let raw_items = collect_struct_items(ctx, &unit.items)?;
        let (module_doc, items) = attach_scoped_comments(
            &cidx,
            (0, eff_src.len()),
            raw_items,
            TopScopeFlag::RootModule,
        );
        Ok(DocModule {
            module_name,
            page_kind: DocPageKind::ApiModule,
            module_doc,
            items,
        })
    }
}

/// Extracts a [`DocModule`] directly from an encoded `.ocmt` / `.cmt` v2 (`OLANGCMT\x02`) binary artifact.
///
/// # Arguments
/// * `path` - `.ocmt` or `.cmt` artifact path for diagnostics.
/// * `ocmt_bytes` - Raw `OLANGCMT\x02` binary bytes.
///
/// # Returns
/// Hydrated [`DocModule`] combining the artifact's canonical signature and extracted docstrings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `ocmt_bytes` fails `OLANGCMT\x02` SHA-256 or wire decoding.
pub fn extract_module_docs_from_ocmt(path: &Path, ocmt_bytes: &[u8]) -> OlangResult<DocModule> {
    let artifact = CompiledTypedArtifact::decode_bytes(path, ocmt_bytes)?;
    let sig_path = Path::new(&artifact.source_path).with_extension("mli");
    let mut doc_mod = extract_module_docs(&sig_path, &artifact.canonical_signature)?;
    doc_mod.module_name.clone_from(&artifact.unit_name);

    let mut by_name: BTreeMap<String, ParsedOcamlDoc> = BTreeMap::new();
    for entry in &artifact.docstrings {
        let parsed = parse_odoc_text(&entry.body);
        if let Some(item_name) = &entry.item_name {
            by_name.insert(item_name.clone(), parsed);
        } else if doc_mod.module_doc.is_none() && !entry.body.trim().is_empty() {
            doc_mod.module_doc = Some(parsed);
        }
    }
    apply_ocmt_docs_recursive(&mut doc_mod.items, &by_name);
    Ok(doc_mod)
}

/// Recursively populates `DocItem::doc` from an `.ocmt` item-name docstring map.
///
/// # Arguments
/// * `items` - Mutable slice of [`DocItem`]s.
/// * `by_name` - Map from declaration name to [`ParsedOcamlDoc`].
fn apply_ocmt_docs_recursive(items: &mut [DocItem], by_name: &BTreeMap<String, ParsedOcamlDoc>) {
    for item in items {
        if item.doc.summary.is_empty()
            && let Some(found) = by_name.get(&item.name)
        {
            item.doc = found.clone();
        }
        apply_ocmt_docs_recursive(&mut item.children, by_name);
    }
}

/// Collects [`RawDocTarget`]s for a slice of `.mli` [`SigItemId`]s.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `item_ids` - Ordered [`SigItemId`] slice.
///
/// # Returns
/// Ordered [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_sig_items(
    ctx: DocExtractCtx<'_>,
    item_ids: &[SigItemId],
) -> OlangResult<Vec<RawDocTarget>> {
    let mut out = Vec::with_capacity(item_ids.len());
    let mut known_mod_types: BTreeMap<String, Vec<DocItem>> = BTreeMap::new();

    for &id in item_ids {
        let node = ctx.arena.get(id)?;
        let line = ctx.smap.resolve_offset(node.span.start()).line.get();
        match &node.kind {
            SigItem::Value { name, .. } => {
                let vname = value_name_key(name);
                let sig_txt = unparse_single_sig_node(ctx.arena, node)?;
                push_leaf_target(
                    &mut out,
                    DocItemKind::Value,
                    vname,
                    sig_txt,
                    node.span,
                    line,
                );
            }
            SigItem::External(ext) => {
                let vname = value_name_key(&ext.name);
                let sig_txt = unparse_single_sig_node(ctx.arena, node)?;
                push_leaf_target(
                    &mut out,
                    DocItemKind::Value,
                    vname,
                    sig_txt,
                    node.span,
                    line,
                );
            }
            SigItem::Type { rec_flag, decls } => {
                collect_type_decls(ctx, *rec_flag, decls, &mut out)?;
            }
            SigItem::Exception(ed) => {
                let sig_txt = unparse_single_sig_node(ctx.arena, node)?;
                push_leaf_target(
                    &mut out,
                    DocItemKind::Exception,
                    ed.name.as_str().to_owned(),
                    sig_txt,
                    node.span,
                    line,
                );
            }
            SigItem::Module {
                name: Some(u),
                sig_ty,
                ..
            } => {
                collect_sig_module_decl(
                    ctx,
                    node,
                    u.as_str(),
                    *sig_ty,
                    &known_mod_types,
                    &mut out,
                )?;
            }
            SigItem::RecModule(recs) => {
                collect_sig_rec_modules(ctx, node.span, recs, &known_mod_types, &mut out)?;
            }
            SigItem::ModuleType { name, sig_ty } => {
                collect_sig_mod_type(
                    ctx,
                    node,
                    name,
                    *sig_ty,
                    line,
                    &mut known_mod_types,
                    &mut out,
                )?;
            }
            SigItem::Class(cs) => {
                collect_class_type_decls(ctx, cs, ClassFlavor::Class, &mut out)?;
            }
            SigItem::ClassType(cs) => {
                collect_class_type_decls(ctx, cs, ClassFlavor::ClassType, &mut out)?;
            }
            SigItem::Include(mt_id) => {
                expand_sig_include(ctx, *mt_id, node.span, line, &known_mod_types, &mut out)?;
            }
            SigItem::TypeExt(_)
            | SigItem::Module { name: None, .. }
            | SigItem::Open { .. }
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(out)
}

/// Collects a `.mli` named `module M : S` declaration and its nested signature children into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`SigItem`] AST node.
/// * `mname` - Declared module identifier.
/// * `sig_ty` - [`ModTypeId`] signature handle.
/// * `known_mod_types` - Map of in-scope module-type children.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_sig_module_decl(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<SigItem>,
    mname: &str,
    sig_ty: ModTypeId,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let line = ctx.smap.resolve_offset(node.span.start()).line.get();
    let child_ctx = ctx.with_sig_body(lookup_child_sig_body(ctx, mname));
    let children = collect_mod_type_children(child_ctx, sig_ty, known_mod_types)?;
    let sig_txt = unparse_single_sig_node(ctx.arena, node)?;
    out.push(RawDocTarget {
        kind: DocItemKind::Module,
        name: mname.to_owned(),
        signature: sig_txt,
        span: node.span,
        line,
        children,
        sub_items: Vec::new(),
        pre_doc: None,
    });
    Ok(())
}

/// Collects a `.mli` `module type` declaration and its nested signature children into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`SigItem`] AST node.
/// * `name` - [`ModTypeName`].
/// * `sig_ty` - Optional [`ModTypeId`] manifest.
/// * `line` - 1-based line number.
/// * `known_mod_types` - Mutable map recording module-type children for `include` expansion.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_sig_mod_type(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<SigItem>,
    name: &ModTypeName,
    sig_ty: Option<ModTypeId>,
    line: usize,
    known_mod_types: &mut BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let mtname = mod_type_name_str(name).to_owned();
    let child_ctx = ctx.with_sig_body(lookup_modtype_sig_body(ctx, None, &mtname).map(|(_, b)| b));
    let children = if let Some(mt_id) = sig_ty {
        collect_mod_type_children(child_ctx, mt_id, known_mod_types)?
    } else {
        Vec::new()
    };
    known_mod_types.insert(mtname.clone(), children.clone());
    let sig_txt = unparse_single_sig_node(ctx.arena, node)?;
    out.push(RawDocTarget {
        kind: DocItemKind::ModuleType,
        name: mtname,
        signature: sig_txt,
        span: node.span,
        line,
        children,
        sub_items: Vec::new(),
        pre_doc: None,
    });
    Ok(())
}

/// Collects all `and`-chained `module rec` entries inside a `.mli` signature.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `parent_span` - Enclosing [`SigItem::RecModule`] source span.
/// * `recs` - `(UpperIdent, ModTypeId)` bindings.
/// * `known_mod_types` - Named `module type` children lookup table.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_sig_rec_modules(
    ctx: DocExtractCtx<'_>,
    parent_span: SourceSpan,
    recs: &[(olang_types::compiler::UpperIdent, ModTypeId)],
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let mut cursor = parent_span.start().get();
    for (u, mt_id) in recs {
        let mname = u.as_str().to_owned();
        let mt_node = ctx.arena.get(*mt_id)?;
        let start_b =
            find_ident_offset_in_range(ctx.cidx, (cursor, mt_node.span.start().get()), &mname);
        cursor = mt_node.span.end().get();
        let rline = ctx.smap.resolve_offset(ByteOffset::new(start_b)).line.get();
        let child_ctx = ctx.with_sig_body(lookup_child_sig_body(ctx, &mname));
        let children = collect_mod_type_children(child_ctx, *mt_id, known_mod_types)?;
        let sig_txt = unparse_single_sig_kind(
            ctx.arena,
            SigItem::Module {
                name: Some(u.clone()),
                params: Vec::new(),
                sig_ty: *mt_id,
            },
            mt_node.span,
        )?;
        let span = SourceSpan::from_ordered(
            ByteOffset::new(start_b),
            mt_node.span.end().get().saturating_sub(start_b),
        );
        out.push(RawDocTarget {
            kind: DocItemKind::Module,
            name: mname,
            signature: sig_txt,
            span,
            line: rline,
            children,
            sub_items: Vec::new(),
            pre_doc: None,
        });
    }
    Ok(())
}

/// Collects [`RawDocTarget`]s for a slice of `.ml` [`StructItemId`]s.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `item_ids` - Ordered [`StructItemId`] slice.
///
/// # Returns
/// Ordered [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_struct_items(
    ctx: DocExtractCtx<'_>,
    item_ids: &[StructItemId],
) -> OlangResult<Vec<RawDocTarget>> {
    let mut out = Vec::with_capacity(item_ids.len());
    let mut known_modules: BTreeMap<String, Vec<DocItem>> = BTreeMap::new();
    let mut known_mod_types: BTreeMap<String, Vec<DocItem>> = BTreeMap::new();

    for &id in item_ids {
        let node = ctx.arena.get(id)?;
        let line = ctx.smap.resolve_offset(node.span.start()).line.get();
        match &node.kind {
            StructItem::Value { rec_flag, bindings } => {
                collect_let_bindings(ctx, *rec_flag, bindings, &mut out)?;
            }
            StructItem::External(ext) => {
                let vname = value_name_key(&ext.name);
                let sig_txt = format_struct_external_sig(ctx, node, &vname)?;
                push_leaf_target(
                    &mut out,
                    DocItemKind::Value,
                    vname,
                    sig_txt,
                    node.span,
                    line,
                );
            }
            StructItem::Type { rec_flag, decls } => {
                collect_type_decls(ctx, *rec_flag, decls, &mut out)?;
            }
            StructItem::Exception(ed) => {
                let sig_txt = unparse_single_struct_node(ctx.arena, node)?;
                push_leaf_target(
                    &mut out,
                    DocItemKind::Exception,
                    ed.name.as_str().to_owned(),
                    sig_txt,
                    node.span,
                    line,
                );
            }
            StructItem::Module(mb) => {
                collect_struct_module_item(
                    ctx,
                    node,
                    mb,
                    line,
                    &mut known_modules,
                    &known_mod_types,
                    &mut out,
                )?;
            }
            StructItem::RecModule(recs) => {
                collect_struct_rec_modules(
                    ctx,
                    recs,
                    &mut known_modules,
                    &known_mod_types,
                    &mut out,
                )?;
            }
            StructItem::ModuleType { name, sig_ty } => {
                collect_struct_mod_type_item(
                    ctx,
                    node,
                    name,
                    *sig_ty,
                    line,
                    &mut known_mod_types,
                    &mut out,
                )?;
            }
            StructItem::Class(cs) => {
                collect_struct_class_decls(ctx, cs, &mut out)?;
            }
            StructItem::ClassType(cts) => {
                collect_class_type_decls(ctx, cts, ClassFlavor::ClassType, &mut out)?;
            }
            StructItem::Include(me_id) => {
                expand_struct_include(ctx, *me_id, node.span, line, &known_modules, &mut out)?;
            }
            StructItem::Eval(_)
            | StructItem::TypeExt(_)
            | StructItem::Open { .. }
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(out)
}

/// Collects a single `.ml` `module` binding and its nested structure/functor children into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`StructItem`] AST node.
/// * `mb` - [`olang_syntax::ast::ModuleBinding`].
/// * `line` - 1-based line number.
/// * `known_modules` - Mutable map of documented local modules.
/// * `known_mod_types` - Map of documented local module types.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_struct_module_item(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<StructItem>,
    mb: &olang_syntax::ast::ModuleBinding,
    line: usize,
    known_modules: &mut BTreeMap<String, Vec<DocItem>>,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    if let Some(u) = &mb.name {
        let mname = u.as_str().to_owned();
        let child_ctx = ctx.with_sig_body(lookup_child_sig_body(ctx, &mname));
        let children =
            collect_mod_expr_children(child_ctx, mb.expr, known_modules, known_mod_types)?;
        known_modules.insert(mname.clone(), children.clone());
        let sig_txt = format_struct_module_sig(ctx, node, &mname)?;
        out.push(RawDocTarget {
            kind: DocItemKind::Module,
            name: mname,
            signature: sig_txt,
            span: mb.span,
            line,
            children,
            sub_items: Vec::new(),
            pre_doc: None,
        });
    }
    Ok(())
}

/// Collects a single `.ml` `module type` declaration and its nested signature children into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`StructItem`] AST node.
/// * `name` - [`ModTypeName`].
/// * `sig_ty` - Optional [`ModTypeId`] manifest.
/// * `line` - 1-based line number.
/// * `known_mod_types` - Mutable map of documented local module types.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_struct_mod_type_item(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<StructItem>,
    name: &ModTypeName,
    sig_ty: Option<ModTypeId>,
    line: usize,
    known_mod_types: &mut BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let mtname = mod_type_name_str(name).to_owned();
    let child_ctx = ctx.with_sig_body(lookup_modtype_sig_body(ctx, None, &mtname).map(|(_, b)| b));
    let children = if let Some(mt_id) = sig_ty {
        collect_mod_type_children(child_ctx, mt_id, known_mod_types)?
    } else {
        Vec::new()
    };
    known_mod_types.insert(mtname.clone(), children.clone());
    let sig_txt = unparse_single_struct_node(ctx.arena, node)?;
    out.push(RawDocTarget {
        kind: DocItemKind::ModuleType,
        name: mtname,
        signature: sig_txt,
        span: node.span,
        line,
        children,
        sub_items: Vec::new(),
        pre_doc: None,
    });
    Ok(())
}

/// Collects all `and`-chained `module rec` bindings in a `.ml` implementation into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `recs` - Slice of [`olang_syntax::ast::RecModuleBinding`]s.
/// * `known_modules` - Mutable map of documented local modules.
/// * `known_mod_types` - Map of documented local module types.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_struct_rec_modules(
    ctx: DocExtractCtx<'_>,
    recs: &[olang_syntax::ast::RecModuleBinding],
    known_modules: &mut BTreeMap<String, Vec<DocItem>>,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    for r in recs {
        let mname = r.name.as_str().to_owned();
        let rline = ctx.smap.resolve_offset(r.span.start()).line.get();
        let child_ctx = ctx.with_sig_body(lookup_child_sig_body(ctx, &mname));
        let mut children =
            collect_mod_expr_children(child_ctx, r.expr, known_modules, known_mod_types)?;
        if children.is_empty() {
            children = collect_mod_type_children(child_ctx, r.sig_ty, known_mod_types)?;
        }
        known_modules.insert(mname.clone(), children.clone());
        let sig_txt = format_rec_module_sig(ctx, r)?;
        out.push(RawDocTarget {
            kind: DocItemKind::Module,
            name: mname,
            signature: sig_txt,
            span: r.span,
            line: rline,
            children,
            sub_items: Vec::new(),
            pre_doc: None,
        });
    }
    Ok(())
}

/// Collects all `and`-chained `.ml` [`LetBinding`]s with full `olang-sema` inferred `val` types.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `rec_flag` - `Recursive` vs `NonRecursive`.
/// * `bindings` - Slice of [`LetBinding`]s.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse fallback error.
fn collect_let_bindings(
    ctx: DocExtractCtx<'_>,
    rec_flag: RecFlag,
    bindings: &[LetBinding],
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    for binding in bindings {
        let mut bound_names = Vec::new();
        collect_bound_pat_vars(ctx.arena, binding.pat, &mut bound_names);
        if bound_names.is_empty() {
            continue;
        }
        let bline = ctx.smap.resolve_offset(binding.span.start()).line.get();
        let eline = ctx.smap.resolve_offset(binding.span.end()).line.get();
        let unparse_res = unparse_single_struct_kind(
            ctx.arena,
            StructItem::Value {
                rec_flag,
                bindings: vec![binding.clone()],
            },
            binding.span,
        );
        let fallback_unparsed = unparse_res?;
        for bname in bound_names {
            let sig_txt = resolve_inferred_val_signature(ctx, &bname, (bline, eline))
                .unwrap_or_else(|| summarize_let_signature(&fallback_unparsed));
            push_leaf_target(out, DocItemKind::Value, bname, sig_txt, binding.span, bline);
        }
    }
    Ok(())
}

/// Resolves `val <name> : <inferred_type>` from `olang-sema`'s `SymbolTable`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `name` - Bound value identifier.
/// * `decl_lines` - Inclusive 1-based `(start_line, end_line)` range of the binding.
///
/// # Returns
/// `Some("val name : ty")` when `olang-sema` elaborated the binding, or `None` on AST fallback.
fn resolve_inferred_val_signature(
    ctx: DocExtractCtx<'_>,
    name: &str,
    decl_lines: (usize, usize),
) -> Option<String> {
    let typed = ctx.typed?;
    let disp = format_ocaml_val_ident(name);
    typed
        .symbols
        .defs()
        .iter()
        .rev()
        .find(|d| {
            d.namespace == Namespace::Value
                && d.name == name
                && d.loc
                    .as_ref()
                    .is_some_and(|l| (decl_lines.0..=decl_lines.1).contains(&l.line.get()))
        })
        .and_then(|d| d.scheme.as_ref())
        .map(|sch| format!("val {disp} : {}", typed.arena.format_scheme(sch)))
}

/// Recursively collects bound variable names from a `let` binding pattern.
///
/// # Arguments
/// * `arena` - Surface [`AstArena`].
/// * `pat_id` - Pattern handle.
/// * `out` - Destination variable name list.
fn collect_bound_pat_vars(arena: &AstArena, pat_id: PatId, out: &mut Vec<String>) {
    let _ = arena.get(pat_id).map(|pnode| match &pnode.kind {
        Pattern::Var(vn) => out.push(value_name_key(vn)),
        Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Open { pat, .. } => collect_bound_pat_vars(arena, *pat, out),
        Pattern::Alias { pat, alias } => {
            collect_bound_pat_vars(arena, *pat, out);
            out.push(alias.as_str().to_owned());
        }
        Pattern::Tuple { items, .. } => {
            for (_, sub_p) in items {
                collect_bound_pat_vars(arena, *sub_p, out);
            }
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub_p) = rf.pat {
                    collect_bound_pat_vars(arena, sub_p, out);
                } else {
                    out.push(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => {}
    });
}

/// Recursively collects nested [`DocItem`] children from a [`ModTypeId`] (`sig ... end` or `functor`).
///
/// # Arguments
/// * `ctx` - Scoped [`DocExtractCtx`].
/// * `mt_id` - [`ModTypeId`] handle.
/// * `known_mod_types` - Map of in-scope module-type children for alias/path resolution.
///
/// # Returns
/// Documented child [`DocItem`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_mod_type_children(
    ctx: DocExtractCtx<'_>,
    mt_id: ModTypeId,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
) -> OlangResult<Vec<DocItem>> {
    let mt_node = ctx.arena.get(mt_id)?;
    match &mt_node.kind {
        ModType::Sig(inner_ids) => {
            let raw = collect_sig_items(ctx, inner_ids)?;
            let bounds = (mt_node.span.start().get(), mt_node.span.end().get());
            let (_, items) =
                attach_scoped_comments(ctx.cidx, bounds, raw, TopScopeFlag::NestedScope);
            Ok(items)
        }
        ModType::Functor { result, .. } => collect_mod_type_children(ctx, *result, known_mod_types),
        ModType::With { base, .. } => collect_mod_type_children(ctx, *base, known_mod_types),
        ModType::Path(qp) => {
            let key = mod_type_name_str(&qp.name);
            Ok(known_mod_types.get(key).cloned().unwrap_or_default())
        }
        ModType::ModuleTypeOf(expr_id) => {
            collect_mod_expr_children(ctx, *expr_id, &BTreeMap::new(), known_mod_types)
        }
        ModType::Alias(mp) => {
            let _ = mod_path_terminal_name(mp);
            if let Some((typed, body)) = lookup_any_module_sig_body(ctx, mp) {
                doc_items_from_sem_sig_body(typed, body, 1)
            } else {
                Ok(Vec::new())
            }
        }
        ModType::Extension { .. } => Ok(Vec::new()),
    }
}

/// Recursively collects nested [`DocItem`] children from a [`ModExprId`] (`struct ... end`, `functor`, or `: Sig`).
///
/// # Arguments
/// * `ctx` - Scoped [`DocExtractCtx`].
/// * `me_id` - [`ModExprId`] handle.
/// * `known_modules` - Map of previously documented local modules.
/// * `known_mod_types` - Map of previously documented local module types.
///
/// # Returns
/// Documented child [`DocItem`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_mod_expr_children(
    ctx: DocExtractCtx<'_>,
    me_id: ModExprId,
    known_modules: &BTreeMap<String, Vec<DocItem>>,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
) -> OlangResult<Vec<DocItem>> {
    let me_node = ctx.arena.get(me_id)?;
    match &me_node.kind {
        ModExpr::Struct(inner_ids) => {
            let raw = collect_struct_items(ctx, inner_ids)?;
            let bounds = (me_node.span.start().get(), me_node.span.end().get());
            let (_, items) =
                attach_scoped_comments(ctx.cidx, bounds, raw, TopScopeFlag::NestedScope);
            Ok(items)
        }
        ModExpr::Functor { body, .. } => {
            collect_mod_expr_children(ctx, *body, known_modules, known_mod_types)
        }
        ModExpr::Constraint { expr, sig_ty } => {
            let sig_children = collect_mod_type_children(ctx, *sig_ty, known_mod_types)?;
            if sig_children.is_empty() {
                collect_mod_expr_children(ctx, *expr, known_modules, known_mod_types)
            } else {
                Ok(sig_children)
            }
        }
        ModExpr::Path(mp) => {
            let head = mod_path_terminal_name(mp);
            Ok(known_modules.get(head).cloned().unwrap_or_default())
        }
        ModExpr::Apply { .. } | ModExpr::Unpack { .. } | ModExpr::Extension { .. } => {
            Ok(Vec::new())
        }
    }
}

/// Expands `include <ModType>` inside a `.mli` signature into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `mt_id` - Included [`ModTypeId`].
/// * `inc_span` - Span of the `include` item.
/// * `inc_line` - 1-based line of the `include` item.
/// * `known_mod_types` - Previously seen local `module type` children map.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn expand_sig_include(
    ctx: DocExtractCtx<'_>,
    mt_id: ModTypeId,
    inc_span: SourceSpan,
    inc_line: usize,
    known_mod_types: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let mt_node = ctx.arena.get(mt_id)?;
    match &mt_node.kind {
        ModType::Sig(inner_ids) => {
            let expanded = collect_sig_items(ctx, inner_ids)?;
            out.extend(expanded);
        }
        ModType::Path(qp) => {
            let mt_name = mod_type_name_str(&qp.name);
            if qp.module_path.is_none()
                && let Some(items) = known_mod_types.get(mt_name)
            {
                append_included_doc_items(items, inc_span, inc_line, out);
            } else if let Some((typed, inc_body)) =
                lookup_modtype_sig_body(ctx, qp.module_path.as_ref(), mt_name)
            {
                let items = doc_items_from_sem_sig_body(typed, inc_body, inc_line)?;
                append_included_doc_items(&items, inc_span, inc_line, out);
            }
        }
        ModType::With { base, .. } => {
            expand_sig_include(ctx, *base, inc_span, inc_line, known_mod_types, out)?;
        }
        ModType::Functor { .. }
        | ModType::ModuleTypeOf(_)
        | ModType::Alias(_)
        | ModType::Extension { .. } => {}
    }
    Ok(())
}

/// Expands `include <ModExpr>` inside a `.ml` implementation into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `me_id` - Included [`ModExprId`].
/// * `inc_span` - Span of the `include` item.
/// * `inc_line` - 1-based line of the `include` item.
/// * `known_modules` - Previously documented local modules.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn expand_struct_include(
    ctx: DocExtractCtx<'_>,
    me_id: ModExprId,
    inc_span: SourceSpan,
    inc_line: usize,
    known_modules: &BTreeMap<String, Vec<DocItem>>,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    let me_node = ctx.arena.get(me_id)?;
    match &me_node.kind {
        ModExpr::Struct(inner_ids) => {
            let expanded = collect_struct_items(ctx, inner_ids)?;
            out.extend(expanded);
        }
        ModExpr::Constraint { expr, .. } => {
            expand_struct_include(ctx, *expr, inc_span, inc_line, known_modules, out)?;
        }
        ModExpr::Path(mp) => {
            let mname = mod_path_terminal_name(mp);
            if let Some(items) = known_modules.get(mname) {
                append_included_doc_items(items, inc_span, inc_line, out);
            } else if let Some((typed, inc_body)) = lookup_any_module_sig_body(ctx, mp) {
                let items = doc_items_from_sem_sig_body(typed, inc_body, inc_line)?;
                append_included_doc_items(&items, inc_span, inc_line, out);
            }
        }
        ModExpr::Functor { .. }
        | ModExpr::Apply { .. }
        | ModExpr::Unpack { .. }
        | ModExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Appends pre-extracted [`DocItem`]s from an `include` expansion onto `out`.
///
/// # Arguments
/// * `items` - Included [`DocItem`]s.
/// * `inc_span` - Span of the `include` statement.
/// * `inc_line` - 1-based line of the `include` statement.
/// * `out` - Destination [`RawDocTarget`] vector.
fn append_included_doc_items(
    items: &[DocItem],
    inc_span: SourceSpan,
    inc_line: usize,
    out: &mut Vec<RawDocTarget>,
) {
    for item in items {
        out.push(RawDocTarget {
            kind: item.kind,
            name: item.name.clone(),
            signature: item.signature.clone(),
            span: inc_span,
            line: inc_line,
            children: item.children.clone(),
            sub_items: item.sub_items.clone(),
            pre_doc: Some(item.doc.clone()),
        });
    }
}

/// Synthesizes [`DocItem`]s from an elaborated [`ModuleSigBody`] (for external `-I` `include` expansions).
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `body` - Included [`ModuleSigBody`].
/// * `inc_line` - 1-based line of the `include` statement.
///
/// # Returns
/// Synthesized [`DocItem`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if canonical signature parsing fails.
fn doc_items_from_sem_sig_body(
    typed: &TypedModule,
    body: &ModuleSigBody,
    inc_line: usize,
) -> OlangResult<Vec<DocItem>> {
    let canonical = format_sig_body_canonical(&typed.arena, body);
    let mut parsed = extract_module_docs(Path::new("__include.mli"), &canonical)?;
    for item in &mut parsed.items {
        item.decl_line = inc_line;
        let ns_tag = match item.kind {
            DocItemKind::Type => Namespace::Type.tag_u8(),
            DocItemKind::Value => Namespace::Value.tag_u8(),
            DocItemKind::Exception => Namespace::Constructor.tag_u8(),
            DocItemKind::Module => Namespace::Module.tag_u8(),
            DocItemKind::ModuleType => Namespace::ModuleType.tag_u8(),
            DocItemKind::Class => Namespace::Class.tag_u8(),
        };
        if let Some(raw_doc) = body.item_docs.get(&(ns_tag, item.name.clone())) {
            item.doc = parse_odoc_text(raw_doc);
        }
    }
    Ok(parsed.items)
}

/// Extracts the rightmost uppercase module identifier from a [`ModPath`].
///
/// # Arguments
/// * `mp` - [`ModPath`] node.
///
/// # Returns
/// Terminal uppercase identifier slice.
fn mod_path_terminal_name(mp: &ModPath) -> &str {
    match mp {
        ModPath::Ident(u) | ModPath::Dot(_, u) => u.as_str(),
        ModPath::Apply(lhs, _) => mod_path_terminal_name(lhs),
    }
}

/// Peels functor parameters from `sig_id` inside `typed.arena` to reach its terminal [`ModuleSigBody`].
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `sig_id` - Starting [`SigId`].
///
/// # Returns
/// `Some(&ModuleSigBody)` if `sig_id` resolves to a structure or functor returning a structure.
fn peel_sig_to_structure(typed: &TypedModule, sig_id: SigId) -> Option<&ModuleSigBody> {
    typed.arena.get_sig(sig_id).ok().and_then(|s| match s {
        SemSig::Structure(body) => Some(body.as_ref()),
        SemSig::Functor { result, .. } => peel_sig_to_structure(typed, *result),
    })
}

/// Looks up a child submodule's [`ModuleSigBody`] inside `ctx.sig_body`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `mname` - Submodule identifier.
///
/// # Returns
/// Optional borrowed [`ModuleSigBody`].
fn lookup_child_sig_body<'a>(ctx: DocExtractCtx<'a>, mname: &str) -> Option<&'a ModuleSigBody> {
    let typed = ctx.typed?;
    let body = ctx.sig_body?;
    let entry = body.modules.get(mname)?;
    peel_sig_to_structure(typed, entry.sig_id)
}

/// Looks up a named `module type`'s [`ModuleSigBody`] inside an optional qualifier module, `ctx.sig_body`, or `ctx.typed.sig_body`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `qualifier` - Optional qualifying [`ModPath`].
/// * `mtname` - Module-type identifier.
///
/// # Returns
/// Optional `(&TypedModule, &ModuleSigBody)` pair.
fn lookup_modtype_sig_body<'a>(
    ctx: DocExtractCtx<'a>,
    qualifier: Option<&ModPath>,
    mtname: &str,
) -> Option<(&'a TypedModule, &'a ModuleSigBody)> {
    let typed = ctx.typed?;
    let sid_opt = qualifier.map_or_else(
        || {
            ctx.sig_body
                .and_then(|b| b.mod_types.get(mtname).copied())
                .or_else(|| typed.sig_body.mod_types.get(mtname).copied())
        },
        |qual| {
            lookup_any_module_sig_body(ctx, qual)
                .and_then(|(_, b)| b.mod_types.get(mtname).copied())
        },
    );
    let sid = sid_opt?;
    peel_sig_to_structure(typed, sid).map(|b| (typed, b))
}

/// Resolves a [`ModPath`] across local `sig_body.modules` and imported `external_modules`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `mp` - Target [`ModPath`].
///
/// # Returns
/// Optional `(&TypedModule, &ModuleSigBody)` pair.
fn lookup_any_module_sig_body<'a>(
    ctx: DocExtractCtx<'a>,
    mp: &ModPath,
) -> Option<(&'a TypedModule, &'a ModuleSigBody)> {
    let typed = ctx.typed?;
    match mp {
        ModPath::Ident(u) => {
            let sid_opt = ctx
                .sig_body
                .and_then(|b| b.modules.get(u.as_str()).map(|m| m.sig_id))
                .or_else(|| typed.sig_body.modules.get(u.as_str()).map(|m| m.sig_id))
                .or_else(|| typed.external_modules.get(u.as_str()).copied());
            let sid = sid_opt?;
            peel_sig_to_structure(typed, sid).map(|b| (typed, b))
        }
        ModPath::Dot(parent, sub) => {
            let (_, pbody) = lookup_any_module_sig_body(ctx, parent)?;
            let entry = pbody.modules.get(sub.as_str())?;
            peel_sig_to_structure(typed, entry.sig_id).map(|b| (typed, b))
        }
        ModPath::Apply(lhs, _) => lookup_any_module_sig_body(ctx, lhs),
    }
}
