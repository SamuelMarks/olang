// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Type-checked OCaml 5.5 documentation model, `.mld` page loader, and `olang-doc` driver.

/// AST, `.ocmi`, `.ocmt`, and `olang-sema` declaration and inferred-signature extractor.
mod extract_ast_cmi;
/// Clean-room `odoc` block, inline, `@tag`, cross-reference, and code-block parser.
mod odoc_parser;
/// Declaration signature formatters, cross-reference resolver, and HTML5 / Markdown renderers.
mod render_html_md_man;

use self::odoc_parser::{parse_doc_comment, plain_text_of_inlines};
use self::render_html_md_man::{
    format_doc_markdown_body, push_leaf_target, unparse_single_sig_kind,
    unparse_single_struct_kind, unparse_type_expr,
};
use olang_error::OlangResult;
use olang_sema::TypedModule;
use olang_sema::cmi::format_sig_body_canonical;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::SigOrderedItem;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::ClassSigField;
use olang_syntax::ast::ClassType;
use olang_syntax::ast::ClassTypeDecl;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::lexer::Comment;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ClassTypeId;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::path::Path;

pub use self::extract_ast_cmi::{
    extract_module_docs, extract_module_docs_from_ocmt, extract_module_docs_with_sema,
};
pub use self::odoc_parser::{
    OdocBlock, OdocInline, OdocInlineMode, OdocListKind, OdocSeeTarget, ParsedOcamlDoc,
    parse_odoc_inlines, parse_odoc_text,
};
pub use self::render_html_md_man::{render_html, render_markdown, resolve_odoc_xref};

/// Output document format emitted by `olang-doc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocFormat {
    /// GitHub-Flavored Markdown (`.md`).
    #[default]
    Markdown,
    /// Self-contained static HTML5 (`.html`).
    Html,
}

/// Top-level page flavor represented by a [`DocModule`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocPageKind {
    /// API reference module extracted from `.ml`, `.mli`, or `.ocmt`.
    #[default]
    ApiModule,
    /// Free-form narrative documentation page extracted from `.mld`.
    NarrativeMld,
}

/// Declaration category of a documented OCaml API item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocItemKind {
    /// `type` declaration.
    Type,
    /// `val`, `let`, or `external` value binding.
    Value,
    /// `exception` declaration.
    Exception,
    /// `module` or functor declaration.
    Module,
    /// `module type` signature declaration.
    ModuleType,
    /// `class` or `class type` declaration.
    Class,
}

impl DocItemKind {
    /// Returns the human-readable section label for this [`DocItemKind`].
    ///
    /// # Returns
    /// Static keyword label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::Value => "val",
            Self::Exception => "exception",
            Self::Module => "module",
            Self::ModuleType => "module type",
            Self::Class => "class",
        }
    }
}

/// Sub-item category attached to an algebraic or record `type` [`DocItem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocSubItemKind {
    /// Record field declaration (`[mutable] field : ty`).
    RecordField,
    /// Algebraic or GADT variant constructor (`C of ...` or `C : ...`).
    VariantConstructor,
}

impl DocSubItemKind {
    /// Returns the human-readable label for this [`DocSubItemKind`].
    ///
    /// # Returns
    /// Static `"field"` or `"constructor"` label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::RecordField => "field",
            Self::VariantConstructor => "constructor",
        }
    }
}

/// Documented record field or variant/GADT constructor belonging to a `type` [`DocItem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocSubItem {
    /// Whether this entry is a record field or variant constructor.
    pub kind: DocSubItemKind,
    /// Unqualified field or constructor identifier.
    pub name: String,
    /// Canonical OCaml signature snippet for the field or constructor.
    pub signature: String,
    /// Attached `(** ... *)` documentation comment.
    pub doc: ParsedOcamlDoc,
}

/// Single documented declaration inside a [`DocModule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocItem {
    /// Item category (`Type`, `Value`, `Exception`, `Module`, `ModuleType`, `Class`).
    pub kind: DocItemKind,
    /// Primary identifier (`"t"`, `"fold_left"`, `"Not_found"`).
    pub name: String,
    /// Canonical OCaml 5.5 declaration or inferred signature text.
    pub signature: String,
    /// 1-based physical/logical line of the declaration (used by LSP hover docstring lookup).
    pub decl_line: usize,
    /// Parsed `(** ... *)` documentation attached to this declaration.
    pub doc: ParsedOcamlDoc,
    /// Nested declarations inside a `module`, `module type`, functor, `class`, or `class type`.
    pub children: Vec<Self>,
    /// Record fields or variant/GADT constructors belonging to a `type` declaration.
    pub sub_items: Vec<DocSubItem>,
}

/// Extracted API or narrative documentation model for a `.mli`, `.ml`, `.ocmt`, or `.mld` unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocModule {
    /// Capitalized module name (`"List"`, `"Demo"`) or `.mld` page title.
    pub module_name: String,
    /// Whether this model represents an API module or a `.mld` narrative page.
    pub page_kind: DocPageKind,
    /// Optional top-of-file module `(** ... *)` overview or full `.mld` narrative body.
    pub module_doc: Option<ParsedOcamlDoc>,
    /// Ordered top-level documented declarations.
    pub items: Vec<DocItem>,
}

/// Lexical comment table combining parsed `(** ... *)` docstrings, `(**/**)` toggle offsets, and all comment spans.
struct CommentIndex<'a> {
    /// Full raw source buffer.
    source: &'a str,
    /// Resolved [`SourceMap`].
    smap: &'a SourceMap,
    /// Ordered `(span, ParsedOcamlDoc)` entries for non-empty `(** ... *)` doc comments.
    docs: Vec<(SourceSpan, ParsedOcamlDoc)>,
    /// Sorted byte offsets of `(**/**)` hidden-section toggle markers.
    stop_toggles: Vec<usize>,
    /// All lexical comment spans (including plain `(* ... *)` and `(*** ... ***)`).
    all_spans: Vec<SourceSpan>,
}

impl CommentIndex<'_> {
    /// Reports whether `byte_pos` falls inside an active `(**/**)` hidden section (odd toggle count).
    ///
    /// # Arguments
    /// * `byte_pos` - 0-based byte offset in `self.source`.
    ///
    /// # Returns
    /// `true` when hidden mode is toggled ON at `byte_pos`.
    fn is_hidden_at(&self, byte_pos: usize) -> bool {
        let count = self.stop_toggles.iter().filter(|&&m| m <= byte_pos).count();
        count % 2 == 1
    }
}

/// Shared AST, comment, and optional `olang-sema` context threaded through recursive doc extraction.
#[derive(Clone, Copy)]
struct DocExtractCtx<'a> {
    /// Surface [`AstArena`] of the parsed unit.
    arena: &'a AstArena,
    /// Logical `#line`-aware [`SourceMap`].
    smap: &'a SourceMap,
    /// Lexical [`CommentIndex`] containing docstrings and `(**/**)` toggles.
    cidx: &'a CommentIndex<'a>,
    /// Optional elaborated [`TypedModule`] from `olang-sema`.
    typed: Option<&'a TypedModule>,
    /// Optional [`ModuleSigBody`] of the enclosing module/functor/signature scope.
    sig_body: Option<&'a ModuleSigBody>,
}

impl<'a> DocExtractCtx<'a> {
    /// Returns a child [`DocExtractCtx`] scoped to `child_body`.
    ///
    /// # Arguments
    /// * `child_body` - Nested [`ModuleSigBody`], if available.
    ///
    /// # Returns
    /// Scoped [`DocExtractCtx`].
    const fn with_sig_body(self, child_body: Option<&'a ModuleSigBody>) -> Self {
        Self {
            sig_body: child_body,
            ..self
        }
    }
}

/// Distinguishes root module scope (which may have a top-of-file `module_doc`) from nested scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopScopeFlag {
    /// Root `.ml` / `.mli` compilation unit scope.
    RootModule,
    /// Nested `sig ... end`, `struct ... end`, or `object ... end` scope.
    NestedScope,
}

/// Distinguishes `class` vs `class type` signature declarations without raw `bool` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassFlavor {
    /// `class c : ...` declaration.
    Class,
    /// `class type ct = ...` declaration.
    ClassType,
}

/// Intermediate sub-item target before comment attachment.
struct RawSubTarget {
    /// Field vs constructor classification.
    kind: DocSubItemKind,
    /// Field or constructor identifier.
    name: String,
    /// Canonical field or constructor signature.
    signature: String,
    /// Approximate start byte offset inside the enclosing type declaration.
    start_byte: usize,
    /// Approximate end byte offset inside the enclosing type declaration.
    end_byte: usize,
    /// 1-based logical line number.
    line: usize,
}

/// Intermediate declaration target prior to attaching preceding `(** ... *)` comments.
struct RawDocTarget {
    /// Item category.
    kind: DocItemKind,
    /// Item identifier.
    name: String,
    /// Canonical or inferred OCaml 5.5 declaration signature.
    signature: String,
    /// Byte span in source.
    span: SourceSpan,
    /// 1-based logical start line.
    line: usize,
    /// Pre-attached nested child [`DocItem`]s (for modules, functors, module types, classes).
    children: Vec<DocItem>,
    /// Pre-attached record fields or variant constructors (for `type` items).
    sub_items: Vec<DocSubItem>,
    /// Optional pre-resolved doc (used for `include`-expanded items).
    pre_doc: Option<ParsedOcamlDoc>,
}

/// Parses a `.mld` `odoc` narrative documentation page into a [`DocModule`].
///
/// If the `.mld` page begins with a `{0 Title}` heading, `Title` is used as `module_name`;
/// otherwise the file stem is used.
///
/// # Arguments
/// * `path` - `.mld` file path.
/// * `source` - Raw UTF-8 `odoc` narrative text.
///
/// # Returns
/// [`DocModule`] with `page_kind == DocPageKind::NarrativeMld`.
#[must_use]
pub fn parse_mld_page(path: &Path, source: &str) -> DocModule {
    let parsed = parse_odoc_text(source);
    let fallback_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.starts_with('.'))
        .unwrap_or("index")
        .to_owned();
    let title = parsed
        .blocks
        .first()
        .and_then(|blk| match blk {
            OdocBlock::Heading {
                level: 0, title, ..
            } => Some(plain_text_of_inlines(title)),
            OdocBlock::Heading { .. }
            | OdocBlock::CodeBlock { .. }
            | OdocBlock::Verbatim(_)
            | OdocBlock::List { .. }
            | OdocBlock::ModulesIndex(_)
            | OdocBlock::Paragraph(_) => None,
        })
        .filter(|t| !t.is_empty())
        .unwrap_or(fallback_title);
    DocModule {
        module_name: title,
        page_kind: DocPageKind::NarrativeMld,
        module_doc: Some(parsed),
        items: Vec::new(),
    }
}

/// Parses and renders documentation for `path` in `format` (`Markdown` or `Html`).
///
/// Supports `.mli`, `.ml`, and `.mld` inputs automatically.
///
/// # Arguments
/// * `path` - `.mli`, `.ml`, or `.mld` file path.
/// * `source` - Raw UTF-8 OCaml or `odoc` source text.
/// * `format` - [`DocFormat`] (`Markdown` vs `Html`).
///
/// # Returns
/// Rendered Markdown or HTML5 document string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax errors in `.ml`/`.mli` inputs.
pub fn generate_docs_for_source(
    path: &Path,
    source: &str,
    format: DocFormat,
) -> OlangResult<String> {
    let doc_mod = extract_module_docs(path, source)?;
    Ok(match format {
        DocFormat::Markdown => render_markdown(&doc_mod),
        DocFormat::Html => render_html(&doc_mod),
    })
}

/// Returns a map `symbol_name -> markdown_docstring` for `olang-lsp` hover enrichment.
///
/// Indexes top-level items, nested module/class children (both unqualified and `Mod.sym`), and
/// documented record fields / variant constructors.
///
/// # Arguments
/// * `path` - Source path.
/// * `source` - Raw UTF-8 OCaml source.
///
/// # Returns
/// Map from symbol identifier to formatted Markdown docstring.
#[must_use]
pub fn extract_hover_docstrings_by_name(path: &Path, source: &str) -> BTreeMap<String, String> {
    let Ok(doc_mod) = extract_module_docs(path, source) else {
        return BTreeMap::new();
    };
    let mut map = BTreeMap::new();
    collect_hover_docs_recursive("", &doc_mod.items, &mut map);
    map
}

/// Recursively populates `map` with formatted Markdown docstrings for items, children, and sub-items.
///
/// # Arguments
/// * `prefix` - Enclosing `"Mod"` prefix (empty at root).
/// * `items` - Slice of [`DocItem`]s.
/// * `map` - Destination docstring map.
fn collect_hover_docs_recursive(
    prefix: &str,
    items: &[DocItem],
    map: &mut BTreeMap<String, String>,
) {
    for item in items {
        let rendered = format_doc_markdown_body(&item.doc);
        let qual = if prefix.is_empty() {
            item.name.clone()
        } else {
            format!("{prefix}.{}", item.name)
        };
        if !rendered.is_empty() {
            map.entry(item.name.clone())
                .or_insert_with(|| rendered.clone());
            map.insert(qual.clone(), rendered);
        }
        for sub in &item.sub_items {
            let sub_md = format_doc_markdown_body(&sub.doc);
            if !sub_md.is_empty() {
                map.entry(sub.name.clone())
                    .or_insert_with(|| sub_md.clone());
                map.insert(format!("{qual}.{}", sub.name), sub_md);
            }
        }
        collect_hover_docs_recursive(&qual, &item.children, map);
    }
}

/// Builds a [`CommentIndex`] classifying doc comments, `(**/**)` stop toggles, and plain comments.
///
/// # Arguments
/// * `source` - Raw UTF-8 source buffer.
/// * `smap` - Resolved [`SourceMap`].
/// * `comments` - Lexical [`Comment`] slice.
///
/// # Returns
/// Indexed [`CommentIndex`].
fn build_comment_index<'a>(
    source: &'a str,
    smap: &'a SourceMap,
    comments: &[Comment],
) -> CommentIndex<'a> {
    let mut docs = Vec::new();
    let mut stop_toggles = Vec::new();
    let mut all_spans = Vec::with_capacity(comments.len());
    for c in comments {
        all_spans.push(c.span);
        let trimmed = c.text.trim();
        if trimmed == "(**/**)" {
            stop_toggles.push(c.span.start().get());
        } else if let Some(parsed) = parse_doc_comment(c) {
            docs.push((c.span, parsed));
        }
    }
    CommentIndex {
        source,
        smap,
        docs,
        stop_toggles,
        all_spans,
    }
}

/// Collects all `and`-chained `module rec` specifications in a `.mli` signature.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `recs` - Slice of `(UpperIdent, ModTypeId)` pairs.
/// * `known_mod_types` - Previously seen local `module type` children map.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Locates the first non-comment word-bounded occurrence of `ident` inside `bounds` (`start..end`).
///
/// # Arguments
/// * `cidx` - [`CommentIndex`] supplying `source` and comment spans to skip.
/// * `bounds` - `(start_byte, end_byte)` half-open search range.
/// * `ident` - Exact identifier string to locate.
///
/// # Returns
/// Byte offset of `ident` in `cidx.source`, or `bounds.0` when absent.
fn find_ident_offset_in_range(
    cidx: &CommentIndex<'_>,
    bounds: (usize, usize),
    ident: &str,
) -> usize {
    let (lo, hi) = bounds;
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'\'';
    let bytes = cidx.source.as_bytes();
    (lo..=hi.saturating_sub(ident.len()))
        .find(|&pos| {
            !cidx
                .all_spans
                .iter()
                .any(|sp| (sp.start().get()..sp.end().get()).contains(&pos))
                && cidx.source.get(pos..pos.saturating_add(ident.len())) == Some(ident)
                && pos
                    .checked_sub(1)
                    .and_then(|p| bytes.get(p))
                    .is_none_or(|&b| !is_ident_byte(b))
                && bytes
                    .get(pos.saturating_add(ident.len()))
                    .is_none_or(|&b| !is_ident_byte(b))
        })
        .unwrap_or(lo)
}

/// Collects all `and`-chained `.mli` or `.ml` [`ClassTypeDecl`]s (`class` or `class type`) and their member methods/vals.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `decls` - Slice of [`ClassTypeDecl`]s.
/// * `flavor` - [`ClassFlavor`] (`Class` vs `ClassType`).
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_class_type_decls(
    ctx: DocExtractCtx<'_>,
    decls: &[ClassTypeDecl],
    flavor: ClassFlavor,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    for decl in decls {
        let cname = decl.name.as_str().to_owned();
        let cline = ctx.smap.resolve_offset(decl.span.start()).line.get();
        let mut clean = decl.clone();
        clean.attrs.retain(|a| a.name.as_str() != "ocaml.doc");
        let sig_item = match flavor {
            ClassFlavor::Class => SigItem::Class(vec![clean]),
            ClassFlavor::ClassType => SigItem::ClassType(vec![clean]),
        };
        let sig_txt = unparse_single_sig_kind(ctx.arena, sig_item, decl.span)?;
        let children = collect_class_type_members(ctx, decl.body)?;
        out.push(RawDocTarget {
            kind: DocItemKind::Class,
            name: cname,
            signature: sig_txt,
            span: decl.span,
            line: cline,
            children,
            sub_items: Vec::new(),
            pre_doc: None,
        });
    }
    Ok(())
}

/// Collects documented `method` and `val` members inside a [`ClassTypeId`] signature.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `ct_id` - [`ClassTypeId`] handle.
///
/// # Returns
/// Child [`DocItem`]s representing public class methods and instance variables.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_class_type_members(
    ctx: DocExtractCtx<'_>,
    ct_id: ClassTypeId,
) -> OlangResult<Vec<DocItem>> {
    let ct_node = ctx.arena.get(ct_id)?;
    match &ct_node.kind {
        ClassType::Arrow { codomain, .. } => collect_class_type_members(ctx, *codomain),
        ClassType::Signature { fields, .. } => {
            let mut raw = Vec::new();
            let mut cursor = ct_node.span.start().get();
            for field in fields {
                collect_one_class_sig_field(ctx, field, &mut cursor, &mut raw)?;
            }
            let bounds = (ct_node.span.start().get(), ct_node.span.end().get());
            let (_, items) =
                attach_scoped_comments(ctx.cidx, bounds, raw, TopScopeFlag::NestedScope);
            Ok(items)
        }
        ClassType::Path { .. } | ClassType::Extension { .. } => Ok(Vec::new()),
    }
}

/// Collects a single [`ClassSigField`] (`method` or `val`) into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `field` - [`ClassSigField`] node.
/// * `cursor` - Monotonic byte cursor inside the enclosing class signature.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_one_class_sig_field(
    ctx: DocExtractCtx<'_>,
    field: &ClassSigField,
    cursor: &mut usize,
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    match field {
        ClassSigField::Method {
            private_flag,
            virtual_flag,
            name,
            ty,
        } => {
            let ty_node = ctx.arena.get(*ty)?;
            let start_b = find_ident_offset_in_range(
                ctx.cidx,
                (*cursor, ty_node.span.start().get()),
                name.as_str(),
            );
            *cursor = ty_node.span.end().get();
            if *private_flag == olang_syntax::ast::PrivateFlag::Public {
                let span = SourceSpan::from_ordered(
                    ByteOffset::new(start_b),
                    ty_node.span.end().get().saturating_sub(start_b),
                );
                let line = ctx.smap.resolve_offset(span.start()).line.get();
                let ty_s = unparse_type_expr(ctx.arena, *ty, ty_node.span)?;
                let virt = if *virtual_flag == olang_syntax::ast::VirtualFlag::Virtual {
                    "virtual "
                } else {
                    ""
                };
                push_leaf_target(
                    out,
                    DocItemKind::Value,
                    name.as_str().to_owned(),
                    format!("method {virt}{} : {ty_s}", name.as_str()),
                    span,
                    line,
                );
            }
        }
        ClassSigField::Val {
            mutable_flag,
            virtual_flag,
            name,
            ty,
        } => {
            let ty_node = ctx.arena.get(*ty)?;
            let start_b = find_ident_offset_in_range(
                ctx.cidx,
                (*cursor, ty_node.span.start().get()),
                name.as_str(),
            );
            *cursor = ty_node.span.end().get();
            let span = SourceSpan::from_ordered(
                ByteOffset::new(start_b),
                ty_node.span.end().get().saturating_sub(start_b),
            );
            let line = ctx.smap.resolve_offset(span.start()).line.get();
            let ty_s = unparse_type_expr(ctx.arena, *ty, ty_node.span)?;
            let mut_s = if *mutable_flag == MutableFlag::Mutable {
                "mutable "
            } else {
                ""
            };
            let virt_s = if *virtual_flag == olang_syntax::ast::VirtualFlag::Virtual {
                "virtual "
            } else {
                ""
            };
            push_leaf_target(
                out,
                DocItemKind::Value,
                name.as_str().to_owned(),
                format!("val {mut_s}{virt_s}{} : {ty_s}", name.as_str()),
                span,
                line,
            );
        }
        ClassSigField::Attributed { field: inner, .. } => {
            collect_one_class_sig_field(ctx, inner, cursor, out)?;
        }
        ClassSigField::Inherit(_)
        | ClassSigField::Constraint(_, _)
        | ClassSigField::FloatingAttr(_)
        | ClassSigField::Extension { .. } => {}
    }
    Ok(())
}

/// Collects all `and`-chained `.ml` [`ClassDecl`]s with `olang-sema` inferred class signatures and member children.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `decls` - Slice of [`ClassDecl`]s.
/// * `out` - Destination [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup or unparse failure.
fn collect_struct_class_decls(
    ctx: DocExtractCtx<'_>,
    decls: &[ClassDecl],
    out: &mut Vec<RawDocTarget>,
) -> OlangResult<()> {
    for decl in decls {
        let cname = decl.name.as_str().to_owned();
        let cline = ctx.smap.resolve_offset(decl.span.start()).line.get();
        let sig_res = resolve_typed_item_line(ctx, SigItemMatchKind::Class, &cname).map_or_else(
            || {
                let mut clean = decl.clone();
                clean.attrs.retain(|a| a.name.as_str() != "ocaml.doc");
                unparse_single_struct_kind(ctx.arena, StructItem::Class(vec![clean]), decl.span)
            },
            Ok,
        );
        let sig_txt = sig_res?;
        let children = collect_class_expr_members(ctx, &cname, decl.body)?;
        out.push(RawDocTarget {
            kind: DocItemKind::Class,
            name: cname,
            signature: sig_txt,
            span: decl.span,
            line: cline,
            children,
            sub_items: Vec::new(),
            pre_doc: None,
        });
    }
    Ok(())
}

/// Collects documented public `method` and `val` members inside a `.ml` [`ClassExprId`].
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `class_name` - Enclosing class name for `olang-sema` method type lookup.
/// * `ce_id` - [`ClassExprId`] handle.
///
/// # Returns
/// Child [`DocItem`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup failure.
fn collect_class_expr_members(
    ctx: DocExtractCtx<'_>,
    class_name: &str,
    ce_id: ClassExprId,
) -> OlangResult<Vec<DocItem>> {
    let ce_node = ctx.arena.get(ce_id)?;
    match &ce_node.kind {
        ClassExpr::Fun { body, .. } | ClassExpr::Let { body, .. } => {
            collect_class_expr_members(ctx, class_name, *body)
        }
        ClassExpr::Constraint {
            class_expr,
            class_ty,
        } => {
            let sig_m = collect_class_type_members(ctx, *class_ty)?;
            if sig_m.is_empty() {
                collect_class_expr_members(ctx, class_name, *class_expr)
            } else {
                Ok(sig_m)
            }
        }
        ClassExpr::Structure(obj) => {
            let mut raw = Vec::new();
            let bounds = (ce_node.span.start().get(), ce_node.span.end().get());
            let mut cursor = bounds.0;
            for field in &obj.fields {
                collect_one_class_expr_field(
                    ctx,
                    class_name,
                    field,
                    (&mut cursor, bounds.1),
                    &mut raw,
                );
            }
            let (_, items) =
                attach_scoped_comments(ctx.cidx, bounds, raw, TopScopeFlag::NestedScope);
            Ok(items)
        }
        ClassExpr::Path { .. } | ClassExpr::Apply { .. } | ClassExpr::Extension { .. } => {
            Ok(Vec::new())
        }
    }
}

/// Collects a single `.ml` [`ClassField`] (`method` or `val`) with inferred type into `out`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `class_name` - Enclosing class name.
/// * `field` - [`ClassField`] node.
/// * `range` - `(&mut cursor, parent_end)` monotonic byte cursor inside `object ... end`.
/// * `out` - Destination [`RawDocTarget`] vector.
fn collect_one_class_expr_field(
    ctx: DocExtractCtx<'_>,
    class_name: &str,
    field: &ClassField,
    range: (&mut usize, usize),
    out: &mut Vec<RawDocTarget>,
) {
    let (cursor, parent_end) = range;
    match field {
        ClassField::Method {
            private_flag,
            name,
            body,
            ..
        } => {
            let mname = name.as_str().to_owned();
            let body_span = body.and_then(|eid| ctx.arena.get(eid).ok().map(|n| n.span));
            let search_hi = body_span.map_or(parent_end, |s| s.start().get());
            let start_b = find_ident_offset_in_range(ctx.cidx, (*cursor, search_hi), &mname);
            let end_b =
                body_span.map_or_else(|| start_b.saturating_add(mname.len()), |s| s.end().get());
            *cursor = end_b;
            if *private_flag == olang_syntax::ast::PrivateFlag::Public {
                let span = SourceSpan::from_ordered(
                    ByteOffset::new(start_b),
                    end_b.saturating_sub(start_b),
                );
                let line = ctx.smap.resolve_offset(span.start()).line.get();
                let sig_s = lookup_inferred_class_method(ctx, class_name, &mname)
                    .unwrap_or_else(|| format!("method {mname}"));
                push_leaf_target(out, DocItemKind::Value, mname, sig_s, span, line);
            }
        }
        ClassField::Val {
            mutable_flag,
            name,
            init,
            ..
        } => {
            let vname = name.as_str().to_owned();
            let init_span = init.and_then(|eid| ctx.arena.get(eid).ok().map(|n| n.span));
            let search_hi = init_span.map_or(parent_end, |s| s.start().get());
            let start_b = find_ident_offset_in_range(ctx.cidx, (*cursor, search_hi), &vname);
            let end_b =
                init_span.map_or_else(|| start_b.saturating_add(vname.len()), |s| s.end().get());
            *cursor = end_b;
            let span =
                SourceSpan::from_ordered(ByteOffset::new(start_b), end_b.saturating_sub(start_b));
            let line = ctx.smap.resolve_offset(span.start()).line.get();
            let mut_s = if *mutable_flag == MutableFlag::Mutable {
                "mutable "
            } else {
                ""
            };
            let sig_s = lookup_inferred_class_ivar(ctx, class_name, &vname)
                .unwrap_or_else(|| format!("val {mut_s}{vname}"));
            push_leaf_target(out, DocItemKind::Value, vname, sig_s, span, line);
        }
        ClassField::Attributed { field: inner, .. } => {
            collect_one_class_expr_field(ctx, class_name, inner, (cursor, parent_end), out);
        }
        ClassField::Inherit { .. }
        | ClassField::Initializer(_)
        | ClassField::Constraint(_, _)
        | ClassField::FloatingAttr(_)
        | ClassField::Extension { .. } => {}
    }
}

/// Looks up `method <mname> : <inferred_type>` from `olang-sema`'s [`ModuleSigBody::classes`].
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `class_name` - Enclosing class name.
/// * `method_name` - Public method identifier.
///
/// # Returns
/// Optional formatted method signature.
fn lookup_inferred_class_method(
    ctx: DocExtractCtx<'_>,
    class_name: &str,
    method_name: &str,
) -> Option<String> {
    let typed = ctx.typed?;
    let body = ctx.sig_body?;
    let cinfo = body.classes.get(class_name)?;
    let &mty = cinfo.public_methods.get(method_name)?;
    Some(format!(
        "method {method_name} : {}",
        typed.arena.format_type(mty)
    ))
}

/// Looks up `val [mutable] <vname> : <inferred_type>` from `olang-sema`'s [`ModuleSigBody::classes`].
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `class_name` - Enclosing class name.
/// * `ivar_name` - Instance variable identifier.
///
/// # Returns
/// Optional formatted instance variable signature.
fn lookup_inferred_class_ivar(
    ctx: DocExtractCtx<'_>,
    class_name: &str,
    ivar_name: &str,
) -> Option<String> {
    let typed = ctx.typed?;
    let body = ctx.sig_body?;
    let cinfo = body.classes.get(class_name)?;
    let &(vty, mf) = cinfo.inst_vars.get(ivar_name)?;
    let mut_s = if mf == MutableFlag::Mutable {
        "mutable "
    } else {
        ""
    };
    Some(format!(
        "val {mut_s}{ivar_name} : {}",
        typed.arena.format_type(vty)
    ))
}

/// Kind filter used to extract a single canonical signature line from `format_sig_body_canonical`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SigItemMatchKind {
    /// `module <Name> : ...` or `module <Name> = ...`
    Module,
    /// `class [virtual] <name> : ...`
    Class,
}

/// Extracts the canonical formatted OCaml 5.5 signature line for `(kind, name)` from `ctx.sig_body`.
///
/// # Arguments
/// * `ctx` - Active [`DocExtractCtx`].
/// * `kind` - [`SigItemMatchKind`].
/// * `name` - Target declaration name.
///
/// # Returns
/// `Some(canonical_line)` if found in `ctx.sig_body`, otherwise `None`.
fn resolve_typed_item_line(
    ctx: DocExtractCtx<'_>,
    kind: SigItemMatchKind,
    name: &str,
) -> Option<String> {
    let typed = ctx.typed?;
    let body = ctx.sig_body?;
    let mut mini = body.clone();
    mini.ordered_items.retain(|it| match it {
        SigOrderedItem::Module(n) | SigOrderedItem::ModuleAlias(n, _) => {
            kind == SigItemMatchKind::Module && n == name
        }
        SigOrderedItem::Class(n) => kind == SigItemMatchKind::Class && n == name,
        SigOrderedItem::Type(_, _)
        | SigOrderedItem::Value(_)
        | SigOrderedItem::Exception(_)
        | SigOrderedItem::ModuleType(_, _)
        | SigOrderedItem::ClassType(_) => false,
    });
    mini.ext_ctors.clear();
    if mini.ordered_items.is_empty() {
        return None;
    }
    let formatted = format_sig_body_canonical(&typed.arena, &mini)
        .trim()
        .to_owned();
    (!formatted.is_empty()).then_some(formatted)
}

/// Checks whether a single leading `(** ... *)` comment at the top of the file is detached from
/// `first_item_start` by a blank line or an intervening comment (`(* ... *)`, `(**/**)`).
///
/// # Arguments
/// * `cidx` - [`CommentIndex`].
/// * `doc_span` - Span of the single leading `(** ... *)` comment.
/// * `first_item_start` - Start byte offset of the first declaration.
///
/// # Returns
/// `true` if `doc_span` is a standalone top-of-file module overview comment.
fn is_detached_top_module_doc(
    cidx: &CommentIndex<'_>,
    doc_span: SourceSpan,
    first_item_start: usize,
) -> bool {
    let prefix = cidx.source.get(..doc_span.start().get()).unwrap_or("");
    if !prefix.trim().is_empty() {
        return false;
    }
    let gap = cidx
        .source
        .get(doc_span.end().get()..first_item_start.min(cidx.source.len()))
        .unwrap_or("");
    let has_blank_line = gap.contains("\n\n") || gap.contains("\r\n\r\n");
    let has_other_comment = cidx
        .all_spans
        .iter()
        .any(|sp| sp.start().get() >= doc_span.end().get() && sp.end().get() <= first_item_start);
    has_blank_line || has_other_comment
}

/// Associates `(** ... *)` doc comments inside `scope_bounds` with declarations, honoring `(**/**)` toggles.
///
/// # Arguments
/// * `cidx` - [`CommentIndex`].
/// * `scope_bounds` - `(scope_start, scope_end)` byte offsets.
/// * `targets` - Ordered [`RawDocTarget`] vector inside `scope_bounds`.
/// * `scope_flag` - [`TopScopeFlag`] (`RootModule` vs `NestedScope`).
///
/// # Returns
/// `(optional_module_doc, visible_documented_items)`.
fn attach_scoped_comments(
    cidx: &CommentIndex<'_>,
    scope_bounds: (usize, usize),
    targets: Vec<RawDocTarget>,
    scope_flag: TopScopeFlag,
) -> (Option<ParsedOcamlDoc>, Vec<DocItem>) {
    let (scope_start, scope_end) = scope_bounds;
    let interior_ranges: Vec<(usize, usize)> = targets
        .iter()
        .map(|t| (t.span.start().get(), t.span.end().get()))
        .collect();

    let scoped_docs: Vec<(SourceSpan, ParsedOcamlDoc)> = cidx
        .docs
        .iter()
        .filter(|(sp, _)| {
            let s = sp.start().get();
            let e = sp.end().get();
            s >= scope_start
                && e <= scope_end
                && !interior_ranges.iter().any(|&(ts, te)| s > ts && e <= te)
        })
        .cloned()
        .collect();

    let first_item_start = targets.first().map_or(scope_end, |t| t.span.start().get());
    let leading_count = scoped_docs
        .iter()
        .take_while(|(sp, _)| sp.end().get() <= first_item_start)
        .count();

    let mut doc_cursor: usize = 0;
    let module_doc = if scope_flag == TopScopeFlag::RootModule
        && let Some((first_sp, first_doc)) = scoped_docs.first()
        && first_sp.end().get() <= first_item_start
        && !cidx.is_hidden_at(first_sp.start().get())
        && (leading_count >= 2
            || targets.is_empty()
            || is_detached_top_module_doc(cidx, *first_sp, first_item_start))
    {
        doc_cursor = 1;
        Some(first_doc.clone())
    } else {
        None
    };

    let mut items = Vec::with_capacity(targets.len());
    for target in targets {
        let t_start = target.span.start().get();
        let attached = target.pre_doc.unwrap_or_else(|| {
            let mut d = ParsedOcamlDoc::default();
            while let Some((csp, cdoc)) = scoped_docs.get(doc_cursor)
                && csp.end().get() <= t_start
            {
                if !cidx.is_hidden_at(csp.start().get()) {
                    d = cdoc.clone();
                }
                doc_cursor = doc_cursor.saturating_add(1);
            }
            d
        });
        if cidx.is_hidden_at(t_start) {
            continue;
        }
        items.push(DocItem {
            kind: target.kind,
            name: target.name,
            signature: target.signature,
            decl_line: target.line,
            doc: attached,
            children: target.children,
            sub_items: target.sub_items,
        });
    }
    (module_doc, items)
}
