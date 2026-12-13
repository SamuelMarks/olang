// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5 `(** ... *)` documentation extractor and HTML / Markdown generator (`olang-doc`).
//!
//! Parses `.mli` and `.ml` units alongside lossless lexical comments, extracting `(** ... *)`
//! ocamldoc prose, `@param` / `@return` / `@raise` tags, `[code]` spans, and `{!Mod.sym}` cross-links,
//! rendering static HTML5 and GitHub-Flavored Markdown API reference pages.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use olang_error::OlangResult;
use olang_sema::resolve::value_name_key;
use olang_syntax::{
    ast::{ImplementationUnit, InterfaceUnit, ModTypeName, Pattern, SigItem, StructItem},
    lexer::{Comment, tokenize_with_comments},
    parser::{parse_implementation_with_source_map, parse_interface_with_source_map},
    unparse::{unparse_implementation, unparse_interface},
};
use olang_types::span::SourceSpan;

use crate::dep_tool::module_name_of_file;

/// Output document format emitted by `olang-doc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocFormat {
    /// GitHub-Flavored Markdown (`.md`).
    #[default]
    Markdown,
    /// Self-contained static HTML5 (`.html`).
    Html,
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

/// Structured ocamldoc comment parsed from `(** ... *)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOcamlDoc {
    /// Main descriptive prose paragraphs (trimmed).
    pub summary: String,
    /// `@param <name> <description>` tags.
    pub params: Vec<(String, String)>,
    /// `@return <description>` tag.
    pub returns: Option<String>,
    /// `@raise <Exn> <description>` tags.
    pub raises: Vec<(String, String)>,
}

/// Single documented declaration inside a [`DocModule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocItem {
    /// Item category (`Type`, `Value`, `Exception`, `Module`, `ModuleType`, `Class`).
    pub kind: DocItemKind,
    /// Primary identifier (`"t"`, `"fold_left"`, `"Not_found"`).
    pub name: String,
    /// Canonical OCaml declaration text.
    pub signature: String,
    /// 1-based physical line of the declaration (used by LSP hover docstring lookup).
    pub decl_line: usize,
    /// Parsed `(** ... *)` documentation attached to this declaration.
    pub doc: ParsedOcamlDoc,
}

/// Extracted API documentation model for a single `.mli` or `.ml` unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocModule {
    /// Capitalized module name (`"List"`, `"Demo"`).
    pub module_name: String,
    /// Optional top-of-file module `(** ... *)` overview comment.
    pub module_doc: Option<ParsedOcamlDoc>,
    /// Ordered documented declarations.
    pub items: Vec<DocItem>,
}

/// Parses an `.mli` or `.ml` source buffer into a structured [`DocModule`].
///
/// # Arguments
/// * `path` - Source `.mli` or `.ml` path.
/// * `source` - Raw UTF-8 OCaml text.
///
/// # Returns
/// Extracted [`DocModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lexical or syntax errors.
pub fn extract_module_docs(path: &Path, source: &str) -> OlangResult<DocModule> {
    let module_name = module_name_of_file(path);
    let (_tokens, comments, _smap) = tokenize_with_comments(path, source)?;
    let doc_comments: Vec<(SourceSpan, ParsedOcamlDoc)> = comments
        .iter()
        .filter_map(|c| parse_doc_comment(c).map(|d| (c.span, d)))
        .collect();

    let raw_items = if path.extension().and_then(|e| e.to_str()) == Some("mli") {
        let (iface, resolved_sm) = parse_interface_with_source_map(path, source)?;
        collect_sig_doc_targets(&iface, &resolved_sm)?
    } else {
        let (unit, resolved_sm) = parse_implementation_with_source_map(path, source)?;
        collect_struct_doc_targets(&unit, &resolved_sm)?
    };

    let (module_doc, items) = attach_comments_to_targets(&doc_comments, raw_items);
    Ok(DocModule {
        module_name,
        module_doc,
        items,
    })
}

/// Parses and renders documentation for `path` in `format` (`Markdown` or `Html`).
///
/// # Arguments
/// * `path` - `.mli` or `.ml` file path.
/// * `source` - Raw UTF-8 OCaml source text.
/// * `format` - [`DocFormat`] (`Markdown` vs `Html`).
///
/// # Returns
/// Rendered Markdown or HTML5 document string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax errors.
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

/// Returns a map `1_based_decl_line -> markdown_docstring` for `olang-lsp` hover enrichment.
///
/// # Arguments
/// * `path` - Source path.
/// * `source` - Raw UTF-8 OCaml source.
///
/// # Returns
/// Map from declaration start line (and symbol name) to formatted Markdown docstring.
#[must_use]
pub fn extract_hover_docstrings_by_name(path: &Path, source: &str) -> BTreeMap<String, String> {
    let Ok(doc_mod) = extract_module_docs(path, source) else {
        return BTreeMap::new();
    };
    let mut map = BTreeMap::new();
    for item in &doc_mod.items {
        let rendered = format_doc_markdown_body(&item.doc);
        if !rendered.is_empty() {
            map.insert(item.name.clone(), rendered);
        }
    }
    map
}

/// Intermediate declaration target prior to attaching preceding `(** ... *)` comments.
struct RawDocTarget {
    /// Item category.
    kind: DocItemKind,
    /// Item identifier.
    name: String,
    /// Canonical declaration text.
    signature: String,
    /// Byte span in preprocessed source.
    span: SourceSpan,
    /// 1-based logical start line.
    line: usize,
}

/// Collects [`RawDocTarget`]s from a parsed `.mli` [`InterfaceUnit`].
///
/// # Arguments
/// * `iface` - Parsed [`InterfaceUnit`].
/// * `smap` - Resolved [`olang_syntax::source_map::SourceMap`].
///
/// # Returns
/// Ordered [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup/unparse error.
fn collect_sig_doc_targets(
    iface: &InterfaceUnit,
    smap: &olang_syntax::source_map::SourceMap,
) -> OlangResult<Vec<RawDocTarget>> {
    let mut out = Vec::with_capacity(iface.items.len());
    for &id in &iface.items {
        let node = iface.arena.get(id)?;
        let line = smap.resolve_offset(node.span.start()).line.get();
        let single = InterfaceUnit {
            arena: iface.arena.clone(),
            items: vec![id],
        };
        let sig_txt = unparse_interface(&single)?
            .trim()
            .trim_end_matches(";;")
            .trim()
            .to_owned();
        if let Some((kind, name)) = classify_sig_item(&node.kind) {
            out.push(RawDocTarget {
                kind,
                name,
                signature: sig_txt,
                span: node.span,
                line,
            });
        }
    }
    Ok(out)
}

/// Classifies a [`SigItem`] into `(DocItemKind, name)`.
///
/// # Arguments
/// * `item` - [`SigItem`] variant.
///
/// # Returns
/// `Some((kind, name))` for documentable declarations.
fn classify_sig_item(item: &SigItem) -> Option<(DocItemKind, String)> {
    match item {
        SigItem::Value { name, .. } => Some((DocItemKind::Value, value_name_key(name))),
        SigItem::External(ext) => Some((DocItemKind::Value, value_name_key(&ext.name))),
        SigItem::Type { decls, .. } => decls
            .first()
            .map(|d| (DocItemKind::Type, d.name.as_str().to_owned())),
        SigItem::Exception(ed) => Some((DocItemKind::Exception, ed.name.as_str().to_owned())),
        SigItem::Module { name: Some(u), .. } => Some((DocItemKind::Module, u.as_str().to_owned())),
        SigItem::RecModule(recs) => recs
            .first()
            .map(|(u, _)| (DocItemKind::Module, u.as_str().to_owned())),
        SigItem::ModuleType { name, .. } => {
            let s = match name {
                ModTypeName::Upper(u) => u.as_str(),
                ModTypeName::Lower(l) => l.as_str(),
            };
            Some((DocItemKind::ModuleType, s.to_owned()))
        }
        SigItem::Class(cs) | SigItem::ClassType(cs) => cs
            .first()
            .map(|c| (DocItemKind::Class, c.name.as_str().to_owned())),
        SigItem::TypeExt(_)
        | SigItem::Module { name: None, .. }
        | SigItem::Open { .. }
        | SigItem::Include(_)
        | SigItem::FloatingAttr(_)
        | SigItem::Extension { .. } => None,
    }
}

/// Collects [`RawDocTarget`]s from a parsed `.ml` [`ImplementationUnit`].
///
/// # Arguments
/// * `unit` - Parsed [`ImplementationUnit`].
/// * `smap` - Resolved [`olang_syntax::source_map::SourceMap`].
///
/// # Returns
/// Ordered [`RawDocTarget`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arena lookup/unparse error.
fn collect_struct_doc_targets(
    unit: &ImplementationUnit,
    smap: &olang_syntax::source_map::SourceMap,
) -> OlangResult<Vec<RawDocTarget>> {
    let mut out = Vec::with_capacity(unit.items.len());
    for &id in &unit.items {
        let node = unit.arena.get(id)?;
        let line = smap.resolve_offset(node.span.start()).line.get();
        if let Some((kind, name)) = classify_struct_item(&unit.arena, &node.kind) {
            let single = ImplementationUnit {
                arena: unit.arena.clone(),
                items: vec![id],
            };
            let full_txt = unparse_implementation(&single)?
                .trim()
                .trim_end_matches(";;")
                .trim()
                .to_owned();
            let sig_txt = summarize_impl_signature(kind, &full_txt);
            out.push(RawDocTarget {
                kind,
                name,
                signature: sig_txt,
                span: node.span,
                line,
            });
        }
    }
    Ok(out)
}

/// Classifies a [`StructItem`] into `(DocItemKind, name)`.
///
/// # Arguments
/// * `arena` - [`olang_syntax::ast::AstArena`].
/// * `item` - [`StructItem`] variant.
///
/// # Returns
/// `Some((kind, name))` for documentable top-level declarations.
fn classify_struct_item(
    arena: &olang_syntax::ast::AstArena,
    item: &StructItem,
) -> Option<(DocItemKind, String)> {
    match item {
        StructItem::Value { bindings, .. } => {
            let first = bindings.first()?;
            extract_head_pat_name(arena, first.pat).map(|n| (DocItemKind::Value, n))
        }
        StructItem::External(ext) => Some((DocItemKind::Value, value_name_key(&ext.name))),
        StructItem::Type { decls, .. } => decls
            .first()
            .map(|d| (DocItemKind::Type, d.name.as_str().to_owned())),
        StructItem::Exception(ed) => Some((DocItemKind::Exception, ed.name.as_str().to_owned())),
        StructItem::Module(mb) => mb
            .name
            .as_ref()
            .map(|u| (DocItemKind::Module, u.as_str().to_owned())),
        StructItem::RecModule(recs) => recs
            .first()
            .map(|r| (DocItemKind::Module, r.name.as_str().to_owned())),
        StructItem::ModuleType { name, .. } => {
            let s = match name {
                ModTypeName::Upper(u) => u.as_str(),
                ModTypeName::Lower(l) => l.as_str(),
            };
            Some((DocItemKind::ModuleType, s.to_owned()))
        }
        StructItem::Class(cs) => cs
            .first()
            .map(|c| (DocItemKind::Class, c.name.as_str().to_owned())),
        StructItem::ClassType(cts) => cts
            .first()
            .map(|c| (DocItemKind::Class, c.name.as_str().to_owned())),
        StructItem::Eval(_)
        | StructItem::TypeExt(_)
        | StructItem::Open { .. }
        | StructItem::Include(_)
        | StructItem::FloatingAttr(_)
        | StructItem::Extension { .. } => None,
    }
}

/// Extracts the primary bound identifier name from a `let` binding pattern.
///
/// # Arguments
/// * `arena` - [`olang_syntax::ast::AstArena`].
/// * `pat_id` - Pattern handle.
///
/// # Returns
/// `Some(name)` if `pat_id` is a variable or constrained variable.
fn extract_head_pat_name(
    arena: &olang_syntax::ast::AstArena,
    pat_id: olang_types::compiler::PatId,
) -> Option<String> {
    match &arena.get(pat_id).ok()?.kind {
        Pattern::Var(vn) => Some(value_name_key(vn)),
        Pattern::Constraint { pat, .. } => extract_head_pat_name(arena, *pat),
        Pattern::Any
        | Pattern::Alias { .. }
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. } => None,
    }
}

/// Trims `= body` off `.ml` `let` value definitions so API reference signatures stay concise.
///
/// # Arguments
/// * `kind` - [`DocItemKind`].
/// * `unparsed` - Full unparsed item string.
///
/// # Returns
/// Concise declaration header string.
fn summarize_impl_signature(kind: DocItemKind, unparsed: &str) -> String {
    if kind == DocItemKind::Value && unparsed.starts_with("let ") {
        return unparsed
            .split_once(" = ")
            .map_or(unparsed, |(head, _)| head)
            .trim()
            .to_owned();
    }
    unparsed.to_owned()
}

/// Associates `(** ... *)` doc comments with top-of-module overview and subsequent declarations.
///
/// # Arguments
/// * `comments` - Ordered `(span, ParsedOcamlDoc)` slice.
/// * `targets` - Ordered [`RawDocTarget`] vector.
///
/// # Returns
/// `(optional_module_doc, documented_items)`.
fn attach_comments_to_targets(
    comments: &[(SourceSpan, ParsedOcamlDoc)],
    targets: Vec<RawDocTarget>,
) -> (Option<ParsedOcamlDoc>, Vec<DocItem>) {
    let first_item_start = targets.first().map_or(usize::MAX, |t| t.span.start().get());
    let leading_count = comments
        .iter()
        .take_while(|(sp, _)| sp.end().get() <= first_item_start)
        .count();

    let mut c_idx: usize = 0;
    let module_doc = if leading_count >= 2 || (leading_count == 1 && targets.is_empty()) {
        c_idx = 1;
        comments.first().map(|(_, d)| d.clone())
    } else {
        None
    };

    let mut items = Vec::with_capacity(targets.len());
    for target in targets {
        let mut attached = ParsedOcamlDoc::default();
        while let Some((csp, cdoc)) = comments.get(c_idx)
            && csp.end().get() <= target.span.start().get()
        {
            attached = cdoc.clone();
            c_idx = c_idx.saturating_add(1);
        }
        items.push(DocItem {
            kind: target.kind,
            name: target.name,
            signature: target.signature,
            decl_line: target.line,
            doc: attached,
        });
    }
    (module_doc, items)
}

/// Parses a lexical [`Comment`] if it is a non-empty `(** ... *)` ocamldoc comment.
///
/// # Arguments
/// * `comment` - Lexical [`Comment`].
///
/// # Returns
/// `Some(ParsedOcamlDoc)` for `(** ... *)` docstrings, `None` for standard `(* ... *)` or `(**/**)`.
fn parse_doc_comment(comment: &Comment) -> Option<ParsedOcamlDoc> {
    let raw = comment.text.trim();
    let body = raw.strip_prefix("(**")?.strip_suffix("*)")?;
    if body.starts_with('*') || body.trim() == "/" {
        return None;
    }
    let mut prose_lines = Vec::new();
    let mut params: Vec<(String, String)> = Vec::new();
    let mut returns: Option<String> = None;
    let mut raises: Vec<(String, String)> = Vec::new();

    for raw_line in body.lines() {
        let line = raw_line.trim().trim_start_matches('*').trim();
        if let Some(rest) = line.strip_prefix("@param ") {
            let (pname, pdesc) = split_first_word(rest);
            params.push((pname.to_owned(), pdesc.to_owned()));
        } else if let Some(rest) = line
            .strip_prefix("@return ")
            .or_else(|| line.strip_prefix("@returns "))
        {
            returns = Some(rest.trim().to_owned());
        } else if let Some(rest) = line
            .strip_prefix("@raise ")
            .or_else(|| line.strip_prefix("@raises "))
        {
            let (ename, edesc) = split_first_word(rest);
            raises.push((ename.to_owned(), edesc.to_owned()));
        } else {
            prose_lines.push(line);
        }
    }
    let summary = prose_lines.join("\n").trim().to_owned();
    Some(ParsedOcamlDoc {
        summary,
        params,
        returns,
        raises,
    })
}

/// Splits `s` into `(first_whitespace_delimited_word, trimmed_remainder)`.
///
/// # Arguments
/// * `s` - Input slice.
///
/// # Returns
/// `(head, tail)`.
fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let head = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("").trim();
    (head, tail)
}

/// Converts ocamldoc inline markup (`[code]` and `{!Mod.sym}` cross-links) into Markdown.
///
/// # Arguments
/// * `text` - Raw ocamldoc prose text.
///
/// # Returns
/// Markdown-formatted text.
fn render_inline_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after_open) = rest.strip_prefix("{!")
            && let Some((target, tail)) = after_open.split_once('}')
        {
            let sym = target.trim();
            let link = if let Some((mod_part, item_part)) = sym.rsplit_once('.') {
                format!("{mod_part}.md#{item_part}")
            } else {
                format!("#{sym}")
            };
            let _ = write!(out, "[`{sym}`]({link})");
            rest = tail;
        } else if let Some(after_br) = rest.strip_prefix('[')
            && let Some((code, tail)) = after_br.split_once(']')
        {
            let _ = write!(out, "`{code}`");
            rest = tail;
        } else {
            let _ = rest.chars().next().map(|ch| {
                out.push(ch);
                rest = rest.get(ch.len_utf8()..).unwrap_or("");
            });
        }
    }
    out
}

/// Converts ocamldoc inline markup (`[code]` and `{!Mod.sym}` cross-links) into safe HTML5.
///
/// # Arguments
/// * `text` - Raw ocamldoc prose text.
///
/// # Returns
/// HTML-escaped text with `<code>` and `<a href="...">` elements.
fn render_inline_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after_open) = rest.strip_prefix("{!")
            && let Some((target, tail)) = after_open.split_once('}')
        {
            let sym = target.trim();
            let href = if let Some((mod_part, item_part)) = sym.rsplit_once('.') {
                format!("{}.html#{}", escape_html(mod_part), escape_html(item_part))
            } else {
                format!("#{}", escape_html(sym))
            };
            let _ = write!(
                out,
                "<a href=\"{href}\"><code>{}</code></a>",
                escape_html(sym)
            );
            rest = tail;
        } else if let Some(after_br) = rest.strip_prefix('[')
            && let Some((code, tail)) = after_br.split_once(']')
        {
            let _ = write!(out, "<code>{}</code>", escape_html(code));
            rest = tail;
        } else {
            let _ = rest.chars().next().map(|ch| {
                out.push_str(&escape_html_char(ch));
                rest = rest.get(ch.len_utf8()..).unwrap_or("");
            });
        }
    }
    out
}

/// Formats a [`ParsedOcamlDoc`] body (summary + `@param`/`@return`/`@raise`) as Markdown.
///
/// # Arguments
/// * `doc` - [`ParsedOcamlDoc`].
///
/// # Returns
/// Markdown body string.
fn format_doc_markdown_body(doc: &ParsedOcamlDoc) -> String {
    let mut out = String::new();
    if !doc.summary.is_empty() {
        out.push_str(&render_inline_markdown(&doc.summary));
        out.push('\n');
    }
    if !doc.params.is_empty() {
        out.push_str("\n**Parameters:**\n");
        for (pname, pdesc) in &doc.params {
            let _ = writeln!(out, "- `{pname}`: {}", render_inline_markdown(pdesc));
        }
    }
    if let Some(ret) = &doc.returns {
        let _ = writeln!(out, "\n**Returns:** {}", render_inline_markdown(ret));
    }
    if !doc.raises.is_empty() {
        out.push_str("\n**Raises:**\n");
        for (ename, edesc) in &doc.raises {
            let _ = writeln!(out, "- `{ename}`: {}", render_inline_markdown(edesc));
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
/// Complete Markdown API reference document.
#[must_use]
pub fn render_markdown(doc_mod: &DocModule) -> String {
    let mut out = format!("# Module `{}`\n\n", doc_mod.module_name);
    if let Some(mdoc) = &doc_mod.module_doc {
        let body = format_doc_markdown_body(mdoc);
        if !body.is_empty() {
            let _ = writeln!(out, "{body}\n");
        }
    }
    for item in &doc_mod.items {
        let _ = writeln!(
            out,
            "## {} `{}` {{#{}}}\n",
            item.kind.label(),
            item.name,
            item.name
        );
        let _ = writeln!(out, "```ocaml\n{}\n```\n", item.signature);
        let body = format_doc_markdown_body(&item.doc);
        if !body.is_empty() {
            let _ = writeln!(out, "{body}\n");
        }
    }
    out
}

/// Renders a [`DocModule`] as a standalone static HTML5 API reference page.
///
/// # Arguments
/// * `doc_mod` - Extracted [`DocModule`].
///
/// # Returns
/// Complete HTML5 document string.
#[must_use]
pub fn render_html(doc_mod: &DocModule) -> String {
    let mname = escape_html(&doc_mod.module_name);
    let mut out = format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
         <title>Module {mname}</title>\n</head>\n<body>\n<main>\n<h1>Module <code>{mname}</code></h1>\n"
    );
    if let Some(mdoc) = &doc_mod.module_doc {
        emit_html_doc_block(&mut out, mdoc);
    }
    for item in &doc_mod.items {
        let id_esc = escape_html(&item.name);
        let _ = writeln!(
            out,
            "<section id=\"{id_esc}\">\n<h2>{} <code>{id_esc}</code></h2>\n<pre><code class=\"language-ocaml\">{}</code></pre>",
            item.kind.label(),
            escape_html(&item.signature)
        );
        emit_html_doc_block(&mut out, &item.doc);
        out.push_str("</section>\n");
    }
    out.push_str("</main>\n</body>\n</html>\n");
    out
}

/// Appends HTML paragraphs and `<dl>` tag lists for a [`ParsedOcamlDoc`] into `out`.
///
/// # Arguments
/// * `out` - Destination HTML buffer.
/// * `doc` - [`ParsedOcamlDoc`].
fn emit_html_doc_block(out: &mut String, doc: &ParsedOcamlDoc) {
    if !doc.summary.is_empty() {
        let _ = writeln!(out, "<p>{}</p>", render_inline_html(&doc.summary));
    }
    if !doc.params.is_empty() {
        out.push_str("<h3>Parameters</h3>\n<ul>\n");
        for (p, d) in &doc.params {
            let _ = writeln!(
                out,
                "<li><code>{}</code>: {}</li>",
                escape_html(p),
                render_inline_html(d)
            );
        }
        out.push_str("</ul>\n");
    }
    if let Some(ret) = &doc.returns {
        let _ = writeln!(
            out,
            "<p><strong>Returns:</strong> {}</p>",
            render_inline_html(ret)
        );
    }
    if !doc.raises.is_empty() {
        out.push_str("<h3>Raises</h3>\n<ul>\n");
        for (e, d) in &doc.raises {
            let _ = writeln!(
                out,
                "<li><code>{}</code>: {}</li>",
                escape_html(e),
                render_inline_html(d)
            );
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
