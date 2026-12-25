// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Declaration signature formatters, cross-reference resolver, and HTML5 / Markdown API renderers.

use super::odoc_parser::{
    OdocBlock, OdocInline, OdocListKind, OdocSeeTarget, ParsedOcamlDoc, parse_odoc_inlines,
    strip_odoc_kind_prefix,
};
use super::{
    CommentIndex, DocExtractCtx, DocFormat, DocItem, DocItemKind, DocModule, DocPageKind,
    DocSubItem, DocSubItemKind, RawDocTarget, RawSubTarget, SigItemMatchKind,
    resolve_typed_item_line,
};
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ConstructorDecl;
use olang_syntax::ast::ImplementationUnit;
use olang_syntax::ast::InterfaceUnit;
use olang_syntax::ast::ModTypeName;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::RecordFieldDecl;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::TypeDeclKind;
use olang_syntax::unparse::unparse_implementation;
use olang_syntax::unparse::unparse_interface;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::fmt::Write as _;

/// Collects all `and`-chained [`TypeDecl`]s along with their documented record fields and variant constructors.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `rec_flag` - `Recursive` vs `NonRecursive`.
/// * `decls` - Slice of mutually recursive [`TypeDecl`]s.
/// * `out` - Output [`RawDocTarget`] accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn collect_type_decls(
    ctx: DocExtractCtx<'_>,
    rec_flag: RecFlag,
    decls: &[TypeDecl],
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    for decl in decls {
        let tname = decl.name.as_str().to_owned();
        let dline = ctx.smap.resolve_offset(decl.span.start()).line.get();
        let mut clean_decl = decl.clone();
        clean_decl.attrs.retain(|a| a.name.as_str() != "ocaml.doc");
        let sig_txt = unparse_single_sig_kind(
            ctx.arena,
            SigItem::Type {
                rec_flag,
                decls: vec![clean_decl],
            },
            decl.span,
        )?;
        let (sub_items, effective_span) = extract_type_decl_sub_items(ctx, decl)?;
        out.push(RawDocTarget {
            kind: DocItemKind::Type,
            name: tname,
            signature: sig_txt,
            span: effective_span,
            line: dline,
            children: Vec::new(),
            sub_items,
            pre_doc: None,
        });
    }
    Ok(())
}

/// Extracts record fields or variant/GADT constructors with attached `(** ... *)` comments from `decl`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `decl` - [`TypeDecl`] being documented.
///
/// # Returns
/// Pair of ordered [`DocSubItem`] vector and effective [`SourceSpan`] covering trailing postfix sub-item comments.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
fn extract_type_decl_sub_items(
    ctx: DocExtractCtx<'_>,
    decl: &TypeDecl,
) -> OlangResult<(Vec<DocSubItem>, SourceSpan)> {
    let raw_subs = match &decl.kind {
        TypeDeclKind::Record(fields) => build_record_field_sub_targets(ctx, decl.span, fields)?,
        TypeDeclKind::Variant(ctors) => {
            build_variant_ctor_sub_targets(ctx, decl.name.as_str(), ctors)?
        }
        TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {
            return Ok((Vec::new(), decl.span));
        }
    };
    let (items, effective_end) = attach_sub_item_comments(ctx.cidx, decl.span, raw_subs);
    let effective_span = SourceSpan::from_ordered(
        decl.span.start(),
        effective_end.saturating_sub(decl.span.start().get()),
    );
    Ok((items, effective_span))
}

/// Builds [`RawSubTarget`] entries for each [`RecordFieldDecl`] inside a record `type` declaration.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `decl_span` - Enclosing [`TypeDecl`] byte span.
/// * `fields` - Record field declarations.
///
/// # Returns
/// Ordered [`RawSubTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn build_record_field_sub_targets(
    ctx: DocExtractCtx<'_>,
    decl_span: SourceSpan,
    fields: &[RecordFieldDecl],
) -> OlangResult<Vec<RawSubTarget>> {
    let mut out = Vec::with_capacity(fields.len());
    let mut search_from = decl_span.start().get();
    for field in fields {
        let fname = field.name.as_str().to_owned();
        let ty_node = ctx.arena.get(field.ty)?;
        let ty_end = ty_node.span.end().get();
        let slice = ctx
            .cidx
            .source
            .get(search_from..ty_end.min(ctx.cidx.source.len()))
            .unwrap_or("");
        let rel_pos = slice.find(&fname).unwrap_or(0);
        let start_byte = search_from.saturating_add(rel_pos);
        search_from = ty_end;
        let fline = ctx
            .smap
            .resolve_offset(ByteOffset::new(start_byte))
            .line
            .get();
        let ty_str = unparse_type_expr(ctx.arena, field.ty, ty_node.span)?;
        let mut_kw = if field.mutable_flag == MutableFlag::Mutable {
            "mutable "
        } else {
            ""
        };
        out.push(RawSubTarget {
            kind: DocSubItemKind::RecordField,
            name: fname.clone(),
            signature: format!("{mut_kw}{fname} : {ty_str}"),
            start_byte,
            end_byte: ty_end,
            line: fline,
        });
    }
    Ok(out)
}

/// Builds [`RawSubTarget`] entries for each [`ConstructorDecl`] inside a variant/GADT `type` declaration.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `type_name` - Enclosing type constructor name.
/// * `ctors` - Variant constructor declarations.
///
/// # Returns
/// Ordered [`RawSubTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
fn build_variant_ctor_sub_targets(
    ctx: DocExtractCtx<'_>,
    type_name: &str,
    ctors: &[ConstructorDecl],
) -> OlangResult<Vec<RawSubTarget>> {
    let mut out = Vec::with_capacity(ctors.len());
    for ctor in ctors {
        let cname = ctor.name.as_str().to_owned();
        let cline = ctx.smap.resolve_offset(ctor.span.start()).line.get();
        let mut clean_ctor = ctor.clone();
        clean_ctor.attrs.retain(|a| a.name.as_str() != "ocaml.doc");
        let synth_decl = TypeDecl {
            params: Vec::new(),
            name: olang_types::compiler::LowerIdent::new(type_name)?,
            manifest: None,
            private_flag: olang_syntax::ast::PrivateFlag::Public,
            kind: TypeDeclKind::Variant(vec![clean_ctor]),
            constraints: Vec::new(),
            attrs: Vec::new(),
            span: ctor.span,
        };
        let full = unparse_single_sig_kind(
            ctx.arena,
            SigItem::Type {
                rec_flag: RecFlag::Recursive,
                decls: vec![synth_decl],
            },
            ctor.span,
        )?;
        let signature = full
            .split_once('=')
            .map_or(cname.as_str(), |(_, r)| {
                r.trim().trim_start_matches('|').trim()
            })
            .to_owned();
        out.push(RawSubTarget {
            kind: DocSubItemKind::VariantConstructor,
            name: cname,
            signature,
            start_byte: ctor.span.start().get(),
            end_byte: ctor.span.end().get(),
            line: cline,
        });
    }
    Ok(out)
}

/// Attaches preceding or same-line postfix `(** ... *)` doc comments to record fields or constructors.
///
/// # Arguments
/// * `cidx` - [`CommentIndex`].
/// * `decl_span` - Enclosing [`TypeDecl`] byte span.
/// * `subs` - Ordered [`RawSubTarget`] entries.
///
/// # Returns
/// Pair `(documented_sub_items, effective_end_byte)`.
fn attach_sub_item_comments(
    cidx: &CommentIndex<'_>,
    decl_span: SourceSpan,
    subs: Vec<RawSubTarget>,
) -> (Vec<DocSubItem>, usize) {
    let d_start = decl_span.start().get();
    let d_end = decl_span.end().get();
    let mut effective_end = d_end;
    let last_sub_line = subs.last().map_or(0, |s| s.line);
    let mut assigned: Vec<Option<ParsedOcamlDoc>> = vec![None; subs.len()];

    for (csp, cdoc) in &cidx.docs {
        let cs = csp.start().get();
        let ce = csp.end().get();
        let cline = cidx.smap.resolve_offset(csp.start()).line.get();
        let is_trailing_postfix = cline == last_sub_line && cs >= d_start;
        if cs < d_start || (ce > d_end && !is_trailing_postfix) || cidx.is_hidden_at(cs) {
            continue;
        }
        let same_line_prev = subs
            .iter()
            .enumerate()
            .rfind(|(_, sub)| sub.end_byte <= cs && sub.line == cline)
            .map(|(i, _)| i);
        if let Some(idx) = same_line_prev {
            let _ = assigned.get_mut(idx).map(|slot| {
                *slot = Some(cdoc.clone());
                effective_end = effective_end.max(ce);
            });
        } else if let Some((idx, _)) = subs
            .iter()
            .enumerate()
            .find(|(_, sub)| ce <= sub.start_byte)
        {
            let _ = assigned.get_mut(idx).map(|slot| *slot = Some(cdoc.clone()));
        }
    }

    let items = subs
        .into_iter()
        .enumerate()
        .map(|(idx, sub)| DocSubItem {
            kind: sub.kind,
            name: sub.name,
            signature: sub.signature,
            doc: assigned.get(idx).and_then(Clone::clone).unwrap_or_default(),
        })
        .collect();
    (items, effective_end)
}

/// Unparses a [`olang_types::compiler::TypeExprId`] into canonical OCaml type syntax.
///
/// # Arguments
/// * `arena` - Surface [`AstArena`].
/// * `ty_id` - Type expression handle.
/// * `span` - Source span.
///
/// # Returns
/// Formatted OCaml type string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn unparse_type_expr(
    arena: &AstArena,
    ty_id: olang_types::compiler::TypeExprId,
    span: SourceSpan,
) -> OlangResult<String> {
    let vname = olang_syntax::ast::ValueName::Ident(olang_types::compiler::LowerIdent::new("v")?);
    let full = unparse_single_sig_kind(
        arena,
        SigItem::Value {
            name: vname,
            ty: ty_id,
        },
        span,
    )?;
    Ok(full
        .split_once(':')
        .map_or(full.as_str(), |(_, rhs)| rhs.trim())
        .to_owned())
}

/// Formats a `.ml` `external` declaration (preserving `external` primitive info or `val` scheme).
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`StructItem`] AST node.
/// * `vname` - Value identifier.
///
/// # Returns
/// Canonical signature string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn format_struct_external_sig(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<StructItem>,
    vname: &str,
) -> OlangResult<String> {
    let _ = vname;
    unparse_single_struct_node(ctx.arena, node)
}

/// Formats a `.ml` `module` declaration as `module M : <inferred_sig>` when `olang-sema` succeeded.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `node` - [`StructItem`] AST node.
/// * `mname` - Capitalized module name.
///
/// # Returns
/// Canonical `module M : ...` signature string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST fallback unparse failure.
pub(super) fn format_struct_module_sig(
    ctx: DocExtractCtx<'_>,
    node: &olang_syntax::ast::AstNode<StructItem>,
    mname: &str,
) -> OlangResult<String> {
    if let Some(typed_line) = resolve_typed_item_line(ctx, SigItemMatchKind::Module, mname) {
        return Ok(typed_line);
    }
    unparse_single_struct_node(ctx.arena, node)
}

/// Formats a single `module rec` binding signature (`module Name : Sig`).
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `rec_b` - [`olang_syntax::ast::RecModuleBinding`].
///
/// # Returns
/// Canonical `module Name : ...` signature string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST fallback unparse failure.
pub(super) fn format_rec_module_sig(
    ctx: DocExtractCtx<'_>,
    rec_b: &olang_syntax::ast::RecModuleBinding,
) -> OlangResult<String> {
    let mname = rec_b.name.as_str();
    if let Some(typed_line) = resolve_typed_item_line(ctx, SigItemMatchKind::Module, mname) {
        return Ok(typed_line);
    }
    unparse_single_sig_kind(
        ctx.arena,
        SigItem::Module {
            name: Some(rec_b.name.clone()),
            params: Vec::new(),
            sig_ty: rec_b.sig_ty,
        },
        rec_b.span,
    )
}

/// Appends a leaf [`RawDocTarget`] without children or sub-items.
///
/// # Arguments
/// * `out` - Target vector.
/// * `kind` - [`DocItemKind`].
/// * `name` - Item identifier.
/// * `signature` - Canonical signature text.
/// * `span` - Item byte span.
/// * `line` - 1-based line number.
pub(super) fn push_leaf_target(
    out: &mut Vec<RawDocTarget>,
    kind: DocItemKind,
    name: String,
    signature: String,
    span: SourceSpan,
    line: usize,
) {
    out.push(RawDocTarget {
        kind,
        name,
        signature,
        span,
        line,
        children: Vec::new(),
        sub_items: Vec::new(),
        pre_doc: None,
    });
}

/// Extracts the string slice from a [`ModTypeName`].
///
/// # Arguments
/// * `name` - [`ModTypeName`] (`Upper` or `Lower`).
///
/// # Returns
/// Borrowed identifier slice.
pub(super) fn mod_type_name_str(name: &ModTypeName) -> &str {
    match name {
        ModTypeName::Upper(u) => u.as_str(),
        ModTypeName::Lower(l) => l.as_str(),
    }
}

/// Unparses a single `.mli` [`olang_syntax::ast::AstNode<SigItem>`] without `ocaml.doc` attributes.
///
/// # Arguments
/// * `arena` - Source [`AstArena`].
/// * `node` - Signature item node.
///
/// # Returns
/// Trimmed canonical signature string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn unparse_single_sig_node(
    arena: &AstArena,
    node: &olang_syntax::ast::AstNode<SigItem>,
) -> OlangResult<String> {
    let mut clean_arena = arena.clone();
    let clean_attrs: Vec<_> = node
        .attrs
        .iter()
        .filter(|a| a.name.as_str() != "ocaml.doc")
        .cloned()
        .collect();
    let clean_id = clean_arena.alloc_with_attrs(node.kind.clone(), node.span, clean_attrs);
    let single = InterfaceUnit {
        arena: clean_arena,
        items: vec![clean_id],
    };
    Ok(unparse_interface(&single)?
        .trim()
        .trim_end_matches(";;")
        .trim()
        .to_owned())
}

/// Unparses a single `.ml` [`olang_syntax::ast::AstNode<StructItem>`] without `ocaml.doc` attributes.
///
/// # Arguments
/// * `arena` - Source [`AstArena`].
/// * `node` - Structure item node.
///
/// # Returns
/// Trimmed canonical structure item string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn unparse_single_struct_node(
    arena: &AstArena,
    node: &olang_syntax::ast::AstNode<StructItem>,
) -> OlangResult<String> {
    let mut clean_arena = arena.clone();
    let clean_attrs: Vec<_> = node
        .attrs
        .iter()
        .filter(|a| a.name.as_str() != "ocaml.doc")
        .cloned()
        .collect();
    let clean_id = clean_arena.alloc_with_attrs(node.kind.clone(), node.span, clean_attrs);
    let single = ImplementationUnit {
        arena: clean_arena,
        items: vec![clean_id],
    };
    Ok(unparse_implementation(&single)?
        .trim()
        .trim_end_matches(";;")
        .trim()
        .to_owned())
}

/// Unparses a synthetic [`SigItem`] against a cloned [`AstArena`].
///
/// # Arguments
/// * `arena` - Source [`AstArena`].
/// * `kind` - [`SigItem`] payload.
/// * `span` - Item byte span.
///
/// # Returns
/// Trimmed signature text.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn unparse_single_sig_kind(
    arena: &AstArena,
    kind: SigItem,
    span: SourceSpan,
) -> OlangResult<String> {
    let mut clean_arena = arena.clone();
    let id = clean_arena.alloc(kind, span);
    let single = InterfaceUnit {
        arena: clean_arena,
        items: vec![id],
    };
    Ok(unparse_interface(&single)?
        .trim()
        .trim_end_matches(";;")
        .trim()
        .to_owned())
}

/// Unparses a synthetic [`StructItem`] against a cloned [`AstArena`].
///
/// # Arguments
/// * `arena` - Source [`AstArena`].
/// * `kind` - [`StructItem`] payload.
/// * `span` - Item byte span.
///
/// # Returns
/// Trimmed implementation text.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unparse failure.
pub(super) fn unparse_single_struct_kind(
    arena: &AstArena,
    kind: StructItem,
    span: SourceSpan,
) -> OlangResult<String> {
    let mut clean_arena = arena.clone();
    let id = clean_arena.alloc(kind, span);
    let single = ImplementationUnit {
        arena: clean_arena,
        items: vec![id],
    };
    Ok(unparse_implementation(&single)?
        .trim()
        .trim_end_matches(";;")
        .trim()
        .to_owned())
}

/// Formats an OCaml value identifier, wrapping operators in `( ... )`.
///
/// # Arguments
/// * `name` - Raw value identifier key.
///
/// # Returns
/// Valid OCaml `val` name token.
pub(super) fn format_ocaml_val_ident(name: &str) -> String {
    let is_plain = name
        .chars()
        .next()
        .is_some_and(olang_types::compiler::is_ocaml_lower_start)
        && name
            .chars()
            .all(olang_types::compiler::is_ocaml_ident_continue)
        && !matches!(
            name,
            "mod" | "land" | "lor" | "lxor" | "lsl" | "lsr" | "asr" | "or"
        );
    if is_plain {
        name.to_owned()
    } else {
        format!("( {name} )")
    }
}

/// Trims `= body` off `.ml` `let` value definitions when AST fallback is used without `olang-sema`.
///
/// # Arguments
/// * `unparsed` - Full unparsed `let` item string.
///
/// # Returns
/// Concise declaration header string.
pub(super) fn summarize_let_signature(unparsed: &str) -> String {
    unparsed
        .split_once(" = ")
        .map_or(unparsed, |(head, _)| head)
        .trim()
        .to_owned()
}

/// Resolves an `odoc` cross-reference (`{!Mod.Sub.sym}`, `{!val:Mod.sym}`, `{!type:t}`, `{!Mod}`)
/// into `(display_symbol, target_href)` for `format` (`Html` vs `Markdown`).
///
/// Cross-module dotted paths resolve to `Mod.html#Sub.sym` in HTML and `Mod.md#sub-sym` in Markdown;
/// root module references `{!Mod}` resolve to `Mod.html` / `Mod.md`; local symbols `{!sym}` or
/// `{!type:t}` resolve to `#sym` / `#t`.
///
/// # Arguments
/// * `raw_target` - Raw text inside `{!...}`.
/// * `format` - Target [`DocFormat`].
///
/// # Returns
/// Pair `(clean_display_symbol, resolved_href)`.
#[must_use]
pub fn resolve_odoc_xref(raw_target: &str, format: DocFormat) -> (String, String) {
    let clean = strip_odoc_kind_prefix(raw_target);
    let ext = match format {
        DocFormat::Markdown => "md",
        DocFormat::Html => "html",
    };
    if let Some((first_seg, rest_path)) = clean.split_once('.')
        && first_seg
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
    {
        let anchor = match format {
            DocFormat::Html => rest_path.to_owned(),
            DocFormat::Markdown => format_markdown_item_anchor(rest_path),
        };
        return (clean.to_owned(), format!("{first_seg}.{ext}#{anchor}"));
    }
    if clean.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && raw_target.trim().starts_with("module:")
    {
        return (clean.to_owned(), format!("{clean}.{ext}"));
    }
    let local_anchor = match format {
        DocFormat::Html => clean.to_owned(),
        DocFormat::Markdown => format_markdown_item_anchor(clean),
    };
    (clean.to_owned(), format!("#{local_anchor}"))
}

/// Formats a relative item path (`"clamp"` or `"Sub.sym"`) as a Markdown anchor (`"clamp"` or `"sub-sym"`).
///
/// # Arguments
/// * `rel_path` - Qualified or unqualified item path within a module.
///
/// # Returns
/// Markdown `#anchor` identifier without leading `#`.
fn format_markdown_item_anchor(rel_path: &str) -> String {
    if rel_path.contains('.') {
        rel_path.to_ascii_lowercase().replace('.', "-")
    } else {
        rel_path.to_owned()
    }
}

/// Renders a slice of [`OdocInline`] nodes as GitHub-Flavored Markdown.
///
/// # Arguments
/// * `inlines` - Parsed inline `odoc` nodes.
///
/// # Returns
/// Markdown string.
fn render_inlines_markdown(inlines: &[OdocInline]) -> String {
    let mut out = String::new();
    for node in inlines {
        match node {
            OdocInline::Text(s) => out.push_str(s),
            OdocInline::Code(c) => {
                if c.contains('`') {
                    let _ = write!(out, "`` {c} ``");
                } else {
                    let _ = write!(out, "`{c}`");
                }
            }
            OdocInline::Bold(inner) => {
                let _ = write!(out, "**{}**", render_inlines_markdown(inner));
            }
            OdocInline::Italic(inner) | OdocInline::Emphasis(inner) => {
                let _ = write!(out, "*{}*", render_inlines_markdown(inner));
            }
            OdocInline::ExternalLink { url, label } => {
                let _ = write!(out, "[{}]({url})", render_inlines_markdown(label));
            }
            OdocInline::Xref { raw, label } => {
                let (sym, href) = resolve_odoc_xref(raw, DocFormat::Markdown);
                if let Some(lbl) = label {
                    let _ = write!(out, "[{}]({href})", render_inlines_markdown(lbl));
                } else {
                    let _ = write!(out, "[`{sym}`]({href})");
                }
            }
        }
    }
    out
}

/// Renders a slice of [`OdocInline`] nodes as escaped HTML5.
///
/// # Arguments
/// * `inlines` - Parsed inline `odoc` nodes.
///
/// # Returns
/// HTML5 string.
fn render_inlines_html(inlines: &[OdocInline]) -> String {
    let mut out = String::new();
    for node in inlines {
        match node {
            OdocInline::Text(s) => out.push_str(&escape_html(s)),
            OdocInline::Code(c) => {
                let _ = write!(out, "<code>{}</code>", escape_html(c));
            }
            OdocInline::Bold(inner) => {
                let _ = write!(out, "<strong>{}</strong>", render_inlines_html(inner));
            }
            OdocInline::Italic(inner) => {
                let _ = write!(out, "<i>{}</i>", render_inlines_html(inner));
            }
            OdocInline::Emphasis(inner) => {
                let _ = write!(out, "<em>{}</em>", render_inlines_html(inner));
            }
            OdocInline::ExternalLink { url, label } => {
                let _ = write!(
                    out,
                    "<a href=\"{}\">{}</a>",
                    escape_html(url),
                    render_inlines_html(label)
                );
            }
            OdocInline::Xref { raw, label } => {
                let (sym, href) = resolve_odoc_xref(raw, DocFormat::Html);
                let href_esc = escape_html(&href);
                if let Some(lbl) = label {
                    let _ = write!(
                        out,
                        "<a href=\"{href_esc}\">{}</a>",
                        render_inlines_html(lbl)
                    );
                } else {
                    let _ = write!(
                        out,
                        "<a href=\"{href_esc}\"><code>{}</code></a>",
                        escape_html(&sym)
                    );
                }
            }
        }
    }
    out
}

/// Renders a slice of [`OdocBlock`] nodes as GitHub-Flavored Markdown.
///
/// # Arguments
/// * `blocks` - Parsed `odoc` blocks.
/// * `indent` - Leading indentation for nested list items.
///
/// # Returns
/// Markdown block text.
fn render_blocks_markdown(blocks: &[OdocBlock], indent: &str) -> String {
    let mut out = String::new();
    for blk in blocks {
        match blk {
            OdocBlock::Heading {
                level,
                anchor,
                title,
            } => {
                let hashes = "#".repeat(usize::from(*level).saturating_add(1).min(6));
                let _ = writeln!(
                    out,
                    "{indent}{hashes} {} {{#{anchor}}}\n",
                    render_inlines_markdown(title)
                );
            }
            OdocBlock::CodeBlock { lang, code } => {
                let _ = writeln!(out, "{indent}```{lang}\n{code}\n{indent}```\n");
            }
            OdocBlock::Verbatim(verb) => {
                let _ = writeln!(out, "{indent}```text\n{verb}\n{indent}```\n");
            }
            OdocBlock::List { kind, items } => {
                let child_indent = format!("{indent}  ");
                for (i, item_blocks) in items.iter().enumerate() {
                    let marker = match kind {
                        OdocListKind::Unordered => String::from("-"),
                        OdocListKind::Ordered => format!("{}.", i.saturating_add(1)),
                    };
                    let rendered_item = render_blocks_markdown(item_blocks, &child_indent);
                    let _ = writeln!(out, "{indent}{marker} {}", rendered_item.trim());
                }
                out.push('\n');
            }
            OdocBlock::ModulesIndex(mods) => {
                let _ = writeln!(out, "{indent}| Module |\n{indent}| --- |");
                for m in mods {
                    let _ = writeln!(out, "{indent}| [`{m}`]({m}.md) |");
                }
                out.push('\n');
            }
            OdocBlock::Paragraph(inlines) => {
                let _ = writeln!(out, "{indent}{}\n", render_inlines_markdown(inlines));
            }
        }
    }
    out
}

/// Renders a slice of [`OdocBlock`] nodes into HTML5 inside `out`.
///
/// # Arguments
/// * `out` - Destination HTML buffer.
/// * `blocks` - Parsed `odoc` blocks.
fn emit_blocks_html(out: &mut String, blocks: &[OdocBlock]) {
    for blk in blocks {
        match blk {
            OdocBlock::Heading {
                level,
                anchor,
                title,
            } => {
                let tag_lvl = usize::from(*level).saturating_add(1).clamp(1, 6);
                let _ = writeln!(
                    out,
                    "<h{tag_lvl} id=\"{}\">{}</h{tag_lvl}>",
                    escape_html(anchor),
                    render_inlines_html(title)
                );
            }
            OdocBlock::CodeBlock { lang, code } => {
                let _ = writeln!(
                    out,
                    "<pre><code class=\"language-{}\">{}</code></pre>",
                    escape_html(lang),
                    escape_html(code)
                );
            }
            OdocBlock::Verbatim(verb) => {
                let _ = writeln!(out, "<pre>{}</pre>", escape_html(verb));
            }
            OdocBlock::List { kind, items } => {
                let tag = match kind {
                    OdocListKind::Unordered => "ul",
                    OdocListKind::Ordered => "ol",
                };
                let _ = writeln!(out, "<{tag}>");
                for item_blocks in items {
                    out.push_str("<li>");
                    emit_blocks_html(out, item_blocks);
                    out.push_str("</li>\n");
                }
                let _ = writeln!(out, "</{tag}>");
            }
            OdocBlock::ModulesIndex(mods) => {
                out.push_str("<table class=\"odoc-modules\">\n<thead><tr><th>Module</th></tr></thead>\n<tbody>\n");
                for m in mods {
                    let esc = escape_html(m);
                    let _ = writeln!(
                        out,
                        "<tr><td><a href=\"{esc}.html\"><code>{esc}</code></a></td></tr>"
                    );
                }
                out.push_str("</tbody>\n</table>\n");
            }
            OdocBlock::Paragraph(inlines) => {
                let _ = writeln!(out, "<p>{}</p>", render_inlines_html(inlines));
            }
        }
    }
}

/// Formats a [`ParsedOcamlDoc`] body (blocks + all `@` tags) as Markdown.
///
/// # Arguments
/// * `doc` - [`ParsedOcamlDoc`].
///
/// # Returns
/// Markdown body string.
pub(super) fn format_doc_markdown_body(doc: &ParsedOcamlDoc) -> String {
    let mut out = String::new();
    if let Some(dep) = &doc.deprecated {
        let detail = render_inlines_markdown(&parse_odoc_inlines(dep));
        let _ = writeln!(out, "> **Deprecated:** {detail}\n");
    }
    if !doc.blocks.is_empty() {
        out.push_str(&render_blocks_markdown(&doc.blocks, ""));
    }
    if let Some(canon) = &doc.canonical {
        let _ = writeln!(out, "**Canonical:** `{canon}`\n");
    }
    if let Some(since) = &doc.since {
        let _ = writeln!(out, "**Since:** {since}\n");
    }
    if !doc.params.is_empty() {
        out.push_str("\n**Parameters:**\n");
        for (pname, pdesc) in &doc.params {
            let rendered = render_inlines_markdown(&parse_odoc_inlines(pdesc));
            let _ = writeln!(out, "- `{pname}`: {rendered}");
        }
    }
    if let Some(ret) = &doc.returns {
        let rendered = render_inlines_markdown(&parse_odoc_inlines(ret));
        let _ = writeln!(out, "\n**Returns:** {rendered}");
    }
    if !doc.raises.is_empty() {
        out.push_str("\n**Raises:**\n");
        for (ename, edesc) in &doc.raises {
            let rendered = render_inlines_markdown(&parse_odoc_inlines(edesc));
            let _ = writeln!(out, "- `{ename}`: {rendered}");
        }
    }
    if !doc.see.is_empty() {
        out.push_str("\n**See also:**\n");
        for (target, desc) in &doc.see {
            let rendered = render_inlines_markdown(&parse_odoc_inlines(desc));
            let t_str = match target {
                OdocSeeTarget::Url(u) => format!("[{u}]({u})"),
                OdocSeeTarget::File(f) => format!("`'{f}'`"),
                OdocSeeTarget::Document(d) => format!("\"{d}\""),
            };
            let _ = writeln!(out, "- {t_str}: {rendered}");
        }
    }
    out.trim().to_owned()
}

/// Renders a [`DocModule`] as GitHub-Flavored Markdown.
///
/// # Arguments
/// * `doc_mod` - Extracted [`DocModule`].
///
/// # Returns
/// Complete Markdown API reference or `.mld` narrative document.
#[must_use]
pub fn render_markdown(doc_mod: &DocModule) -> String {
    let mut out = match doc_mod.page_kind {
        DocPageKind::ApiModule => format!("# Module `{}`\n\n", doc_mod.module_name),
        DocPageKind::NarrativeMld => String::new(),
    };
    if let Some(mdoc) = &doc_mod.module_doc {
        let body = format_doc_markdown_body(mdoc);
        if !body.is_empty() {
            let _ = writeln!(out, "{body}\n");
        }
    }
    if doc_mod.page_kind == DocPageKind::NarrativeMld && out.is_empty() {
        let _ = writeln!(out, "# {}\n", doc_mod.module_name);
    }
    for item in &doc_mod.items {
        render_markdown_item(&mut out, "", item, 2);
    }
    out
}

/// Recursively renders one [`DocItem`] (with its sub-items and nested module/class children) into Markdown.
///
/// # Arguments
/// * `out` - Destination Markdown buffer.
/// * `prefix` - Enclosing `"Sub"` path prefix (empty at root).
/// * `item` - [`DocItem`] to render.
/// * `heading_level` - Markdown heading depth (`2..=6`).
fn render_markdown_item(out: &mut String, prefix: &str, item: &DocItem, heading_level: usize) {
    let qual = if prefix.is_empty() {
        item.name.clone()
    } else {
        format!("{prefix}.{}", item.name)
    };
    let anchor = format_markdown_item_anchor(&qual);
    let hashes = "#".repeat(heading_level.min(6));
    let _ = writeln!(
        out,
        "{hashes} {} `{qual}` {{#{anchor}}}\n",
        item.kind.label()
    );
    let _ = writeln!(out, "```ocaml\n{}\n```\n", item.signature);
    let body = format_doc_markdown_body(&item.doc);
    if !body.is_empty() {
        let _ = writeln!(out, "{body}\n");
    }
    for sub in &item.sub_items {
        let sub_body = format_doc_markdown_body(&sub.doc);
        if sub_body.is_empty() {
            let _ = writeln!(out, "- {} `{}`", sub.kind.label(), sub.signature);
        } else {
            let _ = writeln!(
                out,
                "- {} `{}` — {}",
                sub.kind.label(),
                sub.signature,
                sub_body
            );
        }
    }
    if !item.sub_items.is_empty() {
        out.push('\n');
    }
    for child in &item.children {
        render_markdown_item(out, &qual, child, heading_level.saturating_add(1));
    }
}

/// Renders a [`DocModule`] as a standalone static HTML5 API reference or narrative page.
///
/// # Arguments
/// * `doc_mod` - Extracted [`DocModule`].
///
/// # Returns
/// Complete HTML5 document string.
#[must_use]
pub fn render_html(doc_mod: &DocModule) -> String {
    let mname = escape_html(&doc_mod.module_name);
    let mut out = match doc_mod.page_kind {
        DocPageKind::ApiModule => format!(
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
             <title>Module {mname}</title>\n</head>\n<body>\n<main>\n<h1>Module <code>{mname}</code></h1>\n"
        ),
        DocPageKind::NarrativeMld => format!(
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
             <title>{mname}</title>\n</head>\n<body>\n<main>\n"
        ),
    };
    if let Some(mdoc) = &doc_mod.module_doc {
        emit_html_doc_block(&mut out, mdoc);
    }
    for item in &doc_mod.items {
        emit_html_item(&mut out, "", item);
    }
    out.push_str("</main>\n</body>\n</html>\n");
    out
}

/// Recursively renders one [`DocItem`] (with sub-items and nested children) into HTML5.
///
/// # Arguments
/// * `out` - Destination HTML buffer.
/// * `prefix` - Enclosing `"Sub"` path prefix (empty at root).
/// * `item` - [`DocItem`] to render.
fn emit_html_item(out: &mut String, prefix: &str, item: &DocItem) {
    let qual = if prefix.is_empty() {
        item.name.clone()
    } else {
        format!("{prefix}.{}", item.name)
    };
    let id_esc = escape_html(&qual);
    let _ = writeln!(
        out,
        "<section id=\"{id_esc}\">\n<h2>{} <code>{id_esc}</code></h2>\n<pre><code class=\"language-ocaml\">{}</code></pre>",
        item.kind.label(),
        escape_html(&item.signature)
    );
    emit_html_doc_block(out, &item.doc);
    if !item.sub_items.is_empty() {
        out.push_str("<ul class=\"odoc-subitems\">\n");
        for sub in &item.sub_items {
            let sub_id = escape_html(&format!("{qual}.{}", sub.name));
            let _ = write!(
                out,
                "<li id=\"{sub_id}\"><code>{}</code>",
                escape_html(&sub.signature)
            );
            emit_html_doc_block(out, &sub.doc);
            out.push_str("</li>\n");
        }
        out.push_str("</ul>\n");
    }
    for child in &item.children {
        emit_html_item(out, &qual, child);
    }
    out.push_str("</section>\n");
}

/// Appends HTML blocks and `@` metadata sections for a [`ParsedOcamlDoc`] into `out`.
///
/// # Arguments
/// * `out` - Destination HTML buffer.
/// * `doc` - [`ParsedOcamlDoc`].
fn emit_html_doc_block(out: &mut String, doc: &ParsedOcamlDoc) {
    if let Some(dep) = &doc.deprecated {
        let html = render_inlines_html(&parse_odoc_inlines(dep));
        let _ = writeln!(
            out,
            "<div class=\"odoc-deprecated\"><strong>Deprecated:</strong> {html}</div>"
        );
    }
    emit_blocks_html(out, &doc.blocks);
    if let Some(canon) = &doc.canonical {
        let _ = writeln!(
            out,
            "<p><strong>Canonical:</strong> <code>{}</code></p>",
            escape_html(canon)
        );
    }
    if let Some(since) = &doc.since {
        let _ = writeln!(out, "<p><strong>Since:</strong> {}</p>", escape_html(since));
    }
    if !doc.params.is_empty() {
        out.push_str("<h3>Parameters</h3>\n<ul>\n");
        for (p, d) in &doc.params {
            let html = render_inlines_html(&parse_odoc_inlines(d));
            let _ = writeln!(out, "<li><code>{}</code>: {html}</li>", escape_html(p));
        }
        out.push_str("</ul>\n");
    }
    if let Some(ret) = &doc.returns {
        let html = render_inlines_html(&parse_odoc_inlines(ret));
        let _ = writeln!(out, "<p><strong>Returns:</strong> {html}</p>");
    }
    if !doc.raises.is_empty() {
        out.push_str("<h3>Raises</h3>\n<ul>\n");
        for (e, d) in &doc.raises {
            let html = render_inlines_html(&parse_odoc_inlines(d));
            let _ = writeln!(out, "<li><code>{}</code>: {html}</li>", escape_html(e));
        }
        out.push_str("</ul>\n");
    }
    if !doc.see.is_empty() {
        out.push_str("<h3>See also</h3>\n<ul>\n");
        for (target, desc) in &doc.see {
            let html = render_inlines_html(&parse_odoc_inlines(desc));
            let t_html = match target {
                OdocSeeTarget::Url(u) => {
                    let esc = escape_html(u);
                    format!("<a href=\"{esc}\">{esc}</a>")
                }
                OdocSeeTarget::File(f) => format!("<code>'{}'</code>", escape_html(f)),
                OdocSeeTarget::Document(d) => format!("&quot;{}&quot;", escape_html(d)),
            };
            let _ = writeln!(out, "<li>{t_html}: {html}</li>");
        }
        out.push_str("</ul>\n");
    }
}

/// HTML-escapes `&`, `<`, `>`, and `"`.
///
/// # Arguments
/// * `s` - Raw string slice.
///
/// # Returns
/// Escaped HTML text.
fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        out.push_str(&escape_html_char(ch));
    }
    out
}

/// Escapes a single character for HTML output.
///
/// # Arguments
/// * `ch` - Input character.
///
/// # Returns
/// Escaped static slice or single-character string.
fn escape_html_char(ch: char) -> String {
    match ch {
        '&' => String::from("&amp;"),
        '<' => String::from("&lt;"),
        '>' => String::from("&gt;"),
        '"' => String::from("&quot;"),
        other => other.to_string(),
    }
}
