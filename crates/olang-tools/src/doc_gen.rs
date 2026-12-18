// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Type-checked OCaml 5.5 `(** ... *)` documentation extractor, `odoc` markup parser, and
//! HTML5 / Markdown generator (`olang-doc`).
//!
//! Elaborates `.ml` and `.mli` units through `olang-sema` (with graceful AST fallback when
//! external `-I` interfaces are absent, plus `.ocmt` v2 [`olang_sema::cmi::CompiledTypedArtifact`] hydration and
//! `.mld` narrative pages) so `.ml` implementations render full inferred OCaml 5.5 `val` type
//! signatures, recursive nested module/functor/class hierarchies, `include` expansions, `and`-chained
//! siblings, record fields, variant/GADT constructors, `(**/**)` hidden-section toggles, and
//! cross-module `{!Mod.Sub.sym}` anchors.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    cmi::{CompiledTypedArtifact, format_sig_body_canonical},
    resolve::{Namespace, value_name_key},
    types::{ModuleSigBody, SemSig, SigId, SigOrderedItem},
};
use olang_syntax::{
    ast::{
        AstArena, ClassDecl, ClassExpr, ClassField, ClassSigField, ClassType, ClassTypeDecl,
        ConstructorDecl, ImplementationUnit, InterfaceUnit, LetBinding, ModExpr, ModPath, ModType,
        ModTypeName, MutableFlag, Pattern, RecFlag, RecordFieldDecl, SigItem, StructItem, TypeDecl,
        TypeDeclKind,
    },
    lexer::{Comment, tokenize_with_comments},
    parser::{parse_implementation_with_source_map, parse_interface_with_source_map},
    source_map::SourceMap,
    unparse::{unparse_implementation, unparse_interface},
};
use olang_types::{
    compiler::{ClassExprId, ClassTypeId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId},
    span::{ByteOffset, SourceSpan},
};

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

/// `@inline` directive state on an `include` or declaration doc comment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OdocInlineMode {
    /// Standard rendering without `@inline`.
    #[default]
    Standard,
    /// `@inline` tag was specified on the comment.
    Inline,
}

/// List numbering style for `{ul ...}` and `{ol ...}` `odoc` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdocListKind {
    /// Unordered bulleted list (`{ul {- ...}}`).
    Unordered,
    /// Ordered numbered list (`{ol {- ...}}`).
    Ordered,
}

/// Reference target kind in an `@see` ocamldoc tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocSeeTarget {
    /// `@see <https://...>` angle-bracketed URL reference.
    Url(String),
    /// `@see 'filename'` single-quoted file reference.
    File(String),
    /// `@see "Document Title"` double-quoted document reference.
    Document(String),
}

/// Recursive inline `odoc` markup element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocInline {
    /// Plain prose text.
    Text(String),
    /// Balanced `[nested.[0] code]` inline code span.
    Code(String),
    /// `{b bold}` inline span.
    Bold(Vec<Self>),
    /// `{i italic}` inline span.
    Italic(Vec<Self>),
    /// `{e emphasis}` inline span.
    Emphasis(Vec<Self>),
    /// `{{:https://...}label}` external hyperlink.
    ExternalLink {
        /// Target URL string.
        url: String,
        /// Recursive inline link label.
        label: Vec<Self>,
    },
    /// `{!Mod.Sub.sym}`, `{!val:Mod.sym}`, or `{{!Mod.sym}label}` semantic cross-reference.
    Xref {
        /// Raw reference text inside `{!...}`.
        raw: String,
        /// Optional custom inline label from `{{!target}label}`.
        label: Option<Vec<Self>>,
    },
}

/// Recursive block-level `odoc` markup node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OdocBlock {
    /// `{0 Title}` .. `{5 Title}` (or `{1:custom_id Title}`) section heading.
    Heading {
        /// Heading level (`0..=5`).
        level: u8,
        /// Deterministic HTML/Markdown `#anchor` identifier.
        anchor: String,
        /// Parsed inline heading title.
        title: Vec<OdocInline>,
    },
    /// `{[ code ]}` or `{@ocaml[ code ]}` fenced code block.
    CodeBlock {
        /// Language tag (defaults to `"ocaml"`).
        lang: String,
        /// Preserved raw code body.
        code: String,
    },
    /// `{v verbatim v}` preformatted text block.
    Verbatim(String),
    /// `{ul {- ...}}` or `{ol {- ...}}` nested list.
    List {
        /// Bullet vs numbered list style.
        kind: OdocListKind,
        /// Ordered list items, each containing nested [`OdocBlock`]s.
        items: Vec<Vec<Self>>,
    },
    /// `{!modules: ModA ModB}` module index table.
    ModulesIndex(Vec<String>),
    /// Prose paragraph of inline markup nodes.
    Paragraph(Vec<OdocInline>),
}

/// Structured `odoc` / `ocamldoc` comment parsed from `(** ... *)` or `.mld` prose.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOcamlDoc {
    /// Raw descriptive prose text before `@` tags (trimmed).
    pub summary: String,
    /// Structured recursive `odoc` block AST parsed from `summary`.
    pub blocks: Vec<OdocBlock>,
    /// Multi-line `@param <name> <description>` tags.
    pub params: Vec<(String, String)>,
    /// Multi-line `@return` / `@returns <description>` tag.
    pub returns: Option<String>,
    /// Multi-line `@raise` / `@raises <Exn> <description>` tags.
    pub raises: Vec<(String, String)>,
    /// `@since <version>` tag.
    pub since: Option<String>,
    /// Multi-line `@deprecated <description>` tag.
    pub deprecated: Option<String>,
    /// `@canonical <Mod.Path>` tag.
    pub canonical: Option<String>,
    /// Whether `@inline` was present.
    pub inline_mode: OdocInlineMode,
    /// Ordered `@see <url|'file'|"doc"> <description>` tags.
    pub see: Vec<(OdocSeeTarget, String)>,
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
fn collect_type_decls(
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
fn unparse_type_expr(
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
fn format_struct_external_sig(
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
fn format_struct_module_sig(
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
fn format_rec_module_sig(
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
fn push_leaf_target(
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
fn mod_type_name_str(name: &ModTypeName) -> &str {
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
fn unparse_single_sig_node(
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
fn unparse_single_struct_node(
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
fn unparse_single_sig_kind(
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
fn unparse_single_struct_kind(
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
fn format_ocaml_val_ident(name: &str) -> String {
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
fn summarize_let_signature(unparsed: &str) -> String {
    unparsed
        .split_once(" = ")
        .map_or(unparsed, |(head, _)| head)
        .trim()
        .to_owned()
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

/// Parses a lexical [`Comment`] if it is a non-empty `(** ... *)` `odoc` comment.
///
/// # Arguments
/// * `comment` - Lexical [`Comment`].
///
/// # Returns
/// `Some(ParsedOcamlDoc)` for `(** ... *)` docstrings, `None` for standard `(* ... *)`, `(*** ... ***)`, or `(**/**)`.
fn parse_doc_comment(comment: &Comment) -> Option<ParsedOcamlDoc> {
    let raw = comment.text.trim();
    let body = raw.strip_prefix("(**")?.strip_suffix("*)")?;
    if body.starts_with('*') || body.trim() == "/" {
        return None;
    }
    Some(parse_odoc_text(body))
}

/// Active multi-line `@` tag accumulator during [`parse_odoc_text`].
enum ActiveTag {
    /// `@param <name> <desc>`
    Param(String, String),
    /// `@return <desc>` / `@returns <desc>`
    Return(String),
    /// `@raise <Exn> <desc>` / `@raises <Exn> <desc>`
    Raise(String, String),
    /// `@since <ver>`
    Since(String),
    /// `@deprecated <desc>`
    Deprecated(String),
    /// `@canonical <path>`
    Canonical(String),
    /// `@see <target> <desc>`
    See(OdocSeeTarget, String),
}

/// Parses raw `odoc` / `ocamldoc` body text (without outer `(**` / `*)`) into a [`ParsedOcamlDoc`].
///
/// Supports `{0..5 Title}` headings, `{[ code ]}` and `{@ocaml[ code ]}` fenced code blocks,
/// `{v verbatim v}` preformatted blocks, `{ul ...}` / `{ol ...}` nested lists, `{b ...}` / `{i ...}` /
/// `{e ...}` emphasis, balanced `[nested.[0] code]` spans, `{{:url}label}` external links,
/// `{!modules: ...}` index tables, semantic `{!Mod.Sub.sym}` xrefs, and multi-line `@` tags.
///
/// # Arguments
/// * `raw_body` - Raw inner text of a `(** ... *)` comment or `.mld` file.
///
/// # Returns
/// Structured [`ParsedOcamlDoc`].
#[must_use]
pub fn parse_odoc_text(raw_body: &str) -> ParsedOcamlDoc {
    let mut doc = ParsedOcamlDoc::default();
    let mut prose_lines: Vec<String> = Vec::new();
    let mut active_tag: Option<ActiveTag> = None;
    let mut in_code_or_verb: u8 = 0;

    for raw_line in raw_body.lines() {
        let line_clean = if in_code_or_verb == 0 {
            strip_comment_margin(raw_line)
        } else {
            raw_line
        };
        update_raw_fence_state(line_clean, &mut in_code_or_verb);

        if in_code_or_verb == 0 {
            match try_parse_tag_header(line_clean.trim(), &mut doc) {
                TagLineOutcome::NotATag => {}
                TagLineOutcome::StandaloneFlag => {
                    flush_active_tag(active_tag.take(), &mut doc);
                    continue;
                }
                TagLineOutcome::Opened(next_tag) => {
                    flush_active_tag(active_tag.take(), &mut doc);
                    active_tag = Some(next_tag);
                    continue;
                }
            }
        }

        if let Some(tag) = &mut active_tag {
            let trimmed_cont = line_clean.trim();
            if !trimmed_cont.is_empty() {
                append_tag_continuation(tag, trimmed_cont);
            }
        } else {
            prose_lines.push(line_clean.to_owned());
        }
    }
    flush_active_tag(active_tag, &mut doc);

    prose_lines.join("\n").trim().clone_into(&mut doc.summary);
    doc.blocks = parse_odoc_blocks(&doc.summary);
    doc
}

/// Strips optional leading `* ` margin decoration on non-code lines while preserving text content.
///
/// # Arguments
/// * `raw_line` - Raw line from comment body.
///
/// # Returns
/// Margin-cleaned slice.
fn strip_comment_margin(raw_line: &str) -> &str {
    let trimmed_start = raw_line.trim_start();
    if let Some(after_star) = trimmed_start.strip_prefix('*')
        && (after_star.is_empty() || after_star.starts_with(char::is_whitespace))
    {
        return after_star
            .strip_prefix(' ')
            .unwrap_or(after_star)
            .trim_end();
    }
    trimmed_start.trim_end()
}

/// Tracks whether line-by-line `@`-tag scanning is currently inside `{[ ... ]}`, `{@...[ ... ]}`, or `{v ... v}`.
///
/// # Arguments
/// * `line` - Current line text.
/// * `state` - `0` = normal prose, `1` = inside `{[` / `{@...[`, `2` = inside `{v`.
fn update_raw_fence_state(line: &str, state: &mut u8) {
    let mut rest = line;
    while !rest.is_empty() {
        if *state == 0 {
            if let Some(tail) = rest.strip_prefix("{[") {
                *state = 1;
                rest = tail;
                continue;
            }
            if let Some(after_at) = rest.strip_prefix("{@")
                && let Some((_, tail)) = after_at.split_once('[')
            {
                *state = 1;
                rest = tail;
                continue;
            }
            if let Some(tail) = rest.strip_prefix("{v")
                && (tail.is_empty() || tail.starts_with(char::is_whitespace))
            {
                *state = 2;
                rest = tail;
                continue;
            }
        } else if *state == 1 {
            if let Some(tail) = rest.strip_prefix("]}") {
                *state = 0;
                rest = tail;
                continue;
            }
        } else if let Some(tail) = rest.strip_prefix("v}") {
            *state = 0;
            rest = tail;
            continue;
        }
        let step = rest.chars().next().map_or(1, char::len_utf8);
        rest = rest.get(step..).unwrap_or("");
    }
}

/// Outcome of inspecting a line for a leading `odoc` `@` tag header.
enum TagLineOutcome {
    /// Ordinary prose line that does not start a recognized `@` tag.
    NotATag,
    /// Standalone `@inline` flag applied directly to [`ParsedOcamlDoc`].
    StandaloneFlag,
    /// Opened a stateful multi-line [`ActiveTag`].
    Opened(ActiveTag),
}

/// Inspects `trimmed` for an `odoc` `@` tag header and classifies the transition.
///
/// # Arguments
/// * `trimmed` - Trimmed line slice.
/// * `doc` - Mutable [`ParsedOcamlDoc`] (updated immediately on `@inline`).
///
/// # Returns
/// [`TagLineOutcome`] classification for `trimmed`.
fn try_parse_tag_header(trimmed: &str, doc: &mut ParsedOcamlDoc) -> TagLineOutcome {
    if !trimmed.starts_with('@') {
        return TagLineOutcome::NotATag;
    }
    let (tag_kw, rest) = split_first_word(trimmed);
    match tag_kw {
        "@param" => {
            let (pname, pdesc) = split_first_word(rest);
            TagLineOutcome::Opened(ActiveTag::Param(pname.to_owned(), pdesc.to_owned()))
        }
        "@return" | "@returns" => TagLineOutcome::Opened(ActiveTag::Return(rest.to_owned())),
        "@raise" | "@raises" => {
            let (ename, edesc) = split_first_word(rest);
            TagLineOutcome::Opened(ActiveTag::Raise(ename.to_owned(), edesc.to_owned()))
        }
        "@since" => TagLineOutcome::Opened(ActiveTag::Since(rest.to_owned())),
        "@deprecated" => TagLineOutcome::Opened(ActiveTag::Deprecated(rest.to_owned())),
        "@canonical" => TagLineOutcome::Opened(ActiveTag::Canonical(rest.to_owned())),
        "@inline" => {
            doc.inline_mode = OdocInlineMode::Inline;
            TagLineOutcome::StandaloneFlag
        }
        "@see" => {
            let (target, desc) = parse_see_target(rest);
            TagLineOutcome::Opened(ActiveTag::See(target, desc))
        }
        _ => TagLineOutcome::NotATag,
    }
}

/// Parses `@see <url> desc`, `@see 'file' desc`, or `@see "doc" desc`.
///
/// # Arguments
/// * `rest` - Trimmed text following `@see`.
///
/// # Returns
/// Pair `(OdocSeeTarget, description)`.
fn parse_see_target(rest: &str) -> (OdocSeeTarget, String) {
    let trimmed = rest.trim();
    if let Some(after_lt) = trimmed.strip_prefix('<')
        && let Some((url, tail)) = after_lt.split_once('>')
    {
        return (
            OdocSeeTarget::Url(url.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    if let Some(after_sq) = trimmed.strip_prefix('\'')
        && let Some((file, tail)) = after_sq.split_once('\'')
    {
        return (
            OdocSeeTarget::File(file.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    if let Some(after_dq) = trimmed.strip_prefix('"')
        && let Some((title, tail)) = after_dq.split_once('"')
    {
        return (
            OdocSeeTarget::Document(title.trim().to_owned()),
            tail.trim().to_owned(),
        );
    }
    let (head, tail) = split_first_word(trimmed);
    (OdocSeeTarget::Document(head.to_owned()), tail.to_owned())
}

/// Appends a non-empty continuation line onto an in-progress [`ActiveTag`].
///
/// # Arguments
/// * `tag` - Active multi-line tag accumulator.
/// * `cont` - Trimmed continuation line.
fn append_tag_continuation(tag: &mut ActiveTag, cont: &str) {
    let buf = match tag {
        ActiveTag::Param(_, d)
        | ActiveTag::Return(d)
        | ActiveTag::Raise(_, d)
        | ActiveTag::Since(d)
        | ActiveTag::Deprecated(d)
        | ActiveTag::Canonical(d)
        | ActiveTag::See(_, d) => d,
    };
    if !buf.is_empty() {
        buf.push(' ');
    }
    buf.push_str(cont);
}

/// Commits a completed [`ActiveTag`] into `doc`.
///
/// # Arguments
/// * `tag_opt` - Completed [`ActiveTag`], if any.
/// * `doc` - Destination [`ParsedOcamlDoc`].
fn flush_active_tag(tag_opt: Option<ActiveTag>, doc: &mut ParsedOcamlDoc) {
    let Some(tag) = tag_opt else {
        return;
    };
    match tag {
        ActiveTag::Param(name, desc) => doc.params.push((name, desc)),
        ActiveTag::Return(desc) => doc.returns = Some(desc),
        ActiveTag::Raise(exn, desc) => doc.raises.push((exn, desc)),
        ActiveTag::Since(ver) => doc.since = Some(ver),
        ActiveTag::Deprecated(desc) => doc.deprecated = Some(desc),
        ActiveTag::Canonical(path) => doc.canonical = Some(path),
        ActiveTag::See(target, desc) => doc.see.push((target, desc)),
    }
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

/// Recursively parses block-level `odoc` prose into [`OdocBlock`] nodes.
///
/// # Arguments
/// * `text` - Margin-cleaned `odoc` prose text.
///
/// # Returns
/// Ordered [`OdocBlock`] vector.
fn parse_odoc_blocks(text: &str) -> Vec<OdocBlock> {
    let mut blocks = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        if let Some((blk, tail)) = try_parse_special_block(rest) {
            blocks.push(blk);
            rest = tail.trim_start();
            continue;
        }
        let (para_raw, tail) = take_paragraph_slice(rest);
        blocks.push(OdocBlock::Paragraph(parse_odoc_inlines(para_raw.trim())));
        rest = tail.trim_start();
    }
    blocks
}

/// Attempts to parse a block-level `odoc` construct (`{0..5 ...}`, `{[...]}`, `{@...}`, `{v...v}`, `{ul...}`, `{ol...}`, `{!modules:...}`) at the start of `rest`.
///
/// # Arguments
/// * `rest` - Non-empty trimmed `odoc` slice.
///
/// # Returns
/// `Some((OdocBlock, remaining_tail))` when `rest` begins with a valid special block.
fn try_parse_special_block(rest: &str) -> Option<(OdocBlock, &str)> {
    if let Some(after_open) = rest.strip_prefix("{[")
        && let Some((code, tail)) = after_open.split_once("]}")
    {
        return Some((
            OdocBlock::CodeBlock {
                lang: String::from("ocaml"),
                code: trim_block_newlines(code),
            },
            tail,
        ));
    }
    if let Some(after_at) = rest.strip_prefix("{@")
        && let Some((lang_part, after_br)) = after_at.split_once('[')
        && !lang_part.is_empty()
        && lang_part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        && let Some((code, tail)) = after_br.split_once("]}")
    {
        return Some((
            OdocBlock::CodeBlock {
                lang: lang_part.to_owned(),
                code: trim_block_newlines(code),
            },
            tail,
        ));
    }
    if let Some(after_v) = rest.strip_prefix("{v")
        && let Some(after_ws) = after_v.strip_prefix(char::is_whitespace)
        && let Some((verb, tail)) = split_verbatim_close(after_ws)
    {
        return Some((OdocBlock::Verbatim(trim_block_newlines(verb)), tail));
    }
    if let Some(after_mods) = rest.strip_prefix("{!modules:")
        && let Some((inner, tail)) = find_balanced_brace_close(after_mods)
    {
        let mods: Vec<String> = inner.split_whitespace().map(str::to_owned).collect();
        return Some((OdocBlock::ModulesIndex(mods), tail));
    }
    if let Some((list_kind, body_start)) = match_list_prefix(rest)
        && let Some((inner, tail)) = find_balanced_brace_close(body_start)
    {
        let items = parse_odoc_list_items(inner);
        return Some((
            OdocBlock::List {
                kind: list_kind,
                items,
            },
            tail,
        ));
    }
    try_parse_heading_block(rest)
}

/// Splits `{v ... v}` verbatim body at the closing `v}` delimiter.
///
/// # Arguments
/// * `after_open_ws` - Slice immediately following `{v` and its opening whitespace character.
///
/// # Returns
/// `Some((verbatim_body, remaining_tail))` when `v}` is found.
fn split_verbatim_close(after_open_ws: &str) -> Option<(&str, &str)> {
    let idx = after_open_ws.find("v}")?;
    let body = after_open_ws.get(..idx).unwrap_or("");
    let tail = after_open_ws.get(idx.saturating_add(2)..).unwrap_or("");
    Some((body, tail))
}

/// Checks if `rest` starts with `{ul` or `{ol` followed by whitespace or `{`.
///
/// # Arguments
/// * `rest` - Candidate `odoc` slice.
///
/// # Returns
/// `Some((OdocListKind, inner_slice))` when matched.
fn match_list_prefix(rest: &str) -> Option<(OdocListKind, &str)> {
    for (prefix, kind) in [
        ("{ul", OdocListKind::Unordered),
        ("{ol", OdocListKind::Ordered),
    ] {
        if let Some(after) = rest.strip_prefix(prefix)
            && after
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace() || c == '{')
        {
            return Some((kind, after));
        }
    }
    None
}

/// Parses `{- ...}` and `{li ...}` items inside a `{ul ...}` or `{ol ...}` list body.
///
/// # Arguments
/// * `inner` - Inner text of `{ul ...}` or `{ol ...}`.
///
/// # Returns
/// Vector of parsed item [`OdocBlock`] lists.
fn parse_odoc_list_items(inner: &str) -> Vec<Vec<OdocBlock>> {
    let mut items = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        rest = rest.trim_start();
        let item_after = rest.strip_prefix("{-").or_else(|| {
            rest.strip_prefix("{li")
                .filter(|s| s.starts_with(|c: char| c.is_whitespace() || c == '}'))
        });
        if let Some((item_body, tail)) = item_after.and_then(find_balanced_brace_close) {
            items.push(parse_odoc_blocks(item_body.trim()));
            rest = tail;
        } else {
            let step = rest.chars().next().map_or(1, char::len_utf8);
            rest = rest.get(step..).unwrap_or("");
        }
    }
    items
}

/// Attempts to parse `{0 Title}` .. `{5 Title}` or `{1:custom_anchor Title}` at the start of `rest`.
///
/// # Arguments
/// * `rest` - Candidate `odoc` slice.
///
/// # Returns
/// `Some((OdocBlock::Heading, remaining_tail))` when matched.
fn try_parse_heading_block(rest: &str) -> Option<(OdocBlock, &str)> {
    let after_brace = rest.strip_prefix('{')?;
    let mut chars = after_brace.chars();
    let digit_ch = chars.next()?;
    let level: u8 = match digit_ch {
        '0' => 0,
        '1' => 1,
        '2' => 2,
        '3' => 3,
        '4' => 4,
        '5' => 5,
        _ => return None,
    };
    let next_ch = chars.next()?;
    if !next_ch.is_whitespace() && next_ch != ':' {
        return None;
    }
    let after_digit = after_brace.get(digit_ch.len_utf8()..)?;
    let (inner, tail) = find_balanced_brace_close(after_digit)?;
    let (custom_anchor, raw_title) = inner.strip_prefix(':').map_or_else(
        || (None, inner.trim()),
        |after_colon| {
            let (lbl, ttl) = split_first_word(after_colon);
            (Some(lbl.to_owned()), ttl)
        },
    );
    let title = parse_odoc_inlines(raw_title);
    let anchor = custom_anchor
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| slugify_anchor(&plain_text_of_inlines(&title)));
    Some((
        OdocBlock::Heading {
            level,
            anchor,
            title,
        },
        tail,
    ))
}

/// Consumes prose up to a blank line (`\n\s*\n`) or the start of a block-level `odoc` element.
///
/// # Arguments
/// * `rest` - Non-empty prose slice.
///
/// # Returns
/// `(paragraph_slice, remaining_tail)`.
fn take_paragraph_slice(rest: &str) -> (&str, &str) {
    let mut idx: usize = 0;
    let mut brace_depth: usize = 0;
    while let Some(sub) = rest.get(idx..).filter(|s| !s.is_empty()) {
        if brace_depth == 0 {
            if let Some(after_nl) = sub.strip_prefix('\n') {
                let next_line_trim = after_nl.trim_start_matches([' ', '\t', '\r']);
                if next_line_trim.starts_with('\n') {
                    return (rest.get(..idx).unwrap_or(""), next_line_trim);
                }
                let next_non_ws = after_nl.trim_start();
                if starts_special_block(next_non_ws) {
                    return (rest.get(..idx).unwrap_or(""), next_non_ws);
                }
            } else if idx > 0 && starts_special_block(sub) {
                return (rest.get(..idx).unwrap_or(""), sub);
            }
        }
        let ch = sub.chars().next().unwrap_or(' ');
        if ch == '\\' {
            let esc_step = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc_step);
            continue;
        }
        if let Some(after_open) = sub.strip_prefix('[')
            && let Some(span_len) = inline_bracket_span_len(after_open)
        {
            idx = idx.saturating_add(1_usize.saturating_add(span_len));
            continue;
        }
        match ch {
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => brace_depth = brace_depth.saturating_sub(1),
            _ => {}
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    (rest, "")
}

/// Computes the byte length (including closing `]`) of a balanced inline `[...]` span that does not cross a blank line or block fence.
///
/// # Arguments
/// * `after_open` - Slice immediately following `[`.
///
/// # Returns
/// `Some(byte_len_through_close_bracket)` if closed within the current paragraph, else `None`.
fn inline_bracket_span_len(after_open: &str) -> Option<usize> {
    let mut idx: usize = 0;
    let mut depth: usize = 1;
    while let Some(sub) = after_open.get(idx..).filter(|s| !s.is_empty()) {
        if let Some(after_nl) = sub.strip_prefix('\n')
            && (after_nl
                .trim_start_matches([' ', '\t', '\r'])
                .starts_with('\n')
                || starts_special_block(after_nl.trim_start()))
        {
            return None;
        }
        let ch = sub.chars().next()?;
        if ch == '\\' {
            let esc = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc);
            continue;
        }
        if ch == '[' {
            depth = depth.saturating_add(1);
        } else if ch == ']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx.saturating_add(1));
            }
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Reports whether `s` starts with a block-level `odoc` construct.
///
/// # Arguments
/// * `s` - Candidate slice.
///
/// # Returns
/// `true` if `s` opens a heading, code block, verbatim block, list, or `{!modules:...}` index.
fn starts_special_block(s: &str) -> bool {
    if s.starts_with("{[") || s.starts_with("{@") || s.starts_with("{!modules:") {
        return true;
    }
    if let Some(after_v) = s.strip_prefix("{v")
        && after_v.chars().next().is_some_and(char::is_whitespace)
    {
        return true;
    }
    if match_list_prefix(s).is_some() {
        return true;
    }
    if let Some(after_b) = s.strip_prefix('{') {
        let mut cs = after_b.chars();
        if let (Some('0'..='5'), Some(sep)) = (cs.next(), cs.next())
            && (sep.is_whitespace() || sep == ':')
        {
            return true;
        }
    }
    false
}

/// Finds the matching closing `}` for an already-opened `{`, honoring nested `{...}` and `[...]` code spans.
///
/// # Arguments
/// * `s` - Slice immediately after the opening `{` (or `{tag`).
///
/// # Returns
/// `Some((inside_before_close, remaining_after_close))` when balanced `}` is found.
fn find_balanced_brace_close(s: &str) -> Option<(&str, &str)> {
    let mut idx: usize = 0;
    let mut brace_depth: usize = 1;
    let mut bracket_depth: usize = 0;
    while let Some(sub) = s.get(idx..).filter(|r| !r.is_empty()) {
        let ch = sub.chars().next()?;
        if ch == '\\' {
            let esc = sub
                .chars()
                .take(2)
                .map(char::len_utf8)
                .sum::<usize>()
                .max(1);
            idx = idx.saturating_add(esc);
            continue;
        }
        if ch == '[' {
            bracket_depth = bracket_depth.saturating_add(1);
        } else if ch == ']' {
            bracket_depth = bracket_depth.saturating_sub(1);
        } else if bracket_depth == 0 && ch == '{' {
            brace_depth = brace_depth.saturating_add(1);
        } else if bracket_depth == 0 && ch == '}' {
            brace_depth = brace_depth.saturating_sub(1);
            if brace_depth == 0 {
                return Some((s.get(..idx)?, s.get(idx.saturating_add(1)..)?));
            }
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Finds the matching closing `]` for an already-opened `[` inline code span (supporting nested `[a.[0]]`).
///
/// # Arguments
/// * `after_open_bracket` - Slice immediately after `[`.
///
/// # Returns
/// `Some((code_content, remaining_after_close_bracket))` when balanced `]` is found.
fn find_balanced_bracket_close(after_open_bracket: &str) -> Option<(String, &str)> {
    let mut idx: usize = 0;
    let mut depth: usize = 1;
    let mut out = String::new();
    while let Some(sub) = after_open_bracket.get(idx..).filter(|r| !r.is_empty()) {
        let mut cs = sub.chars();
        let ch = cs.next()?;
        if ch == '\\'
            && let Some(escaped) = cs.next()
            && matches!(escaped, '[' | ']' | '{' | '}')
        {
            out.push(escaped);
            idx = idx.saturating_add(1_usize.saturating_add(escaped.len_utf8()));
            continue;
        }
        if ch == '[' {
            depth = depth.saturating_add(1);
            out.push('[');
        } else if ch == ']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                let tail = after_open_bracket.get(idx.saturating_add(1)..)?;
                return Some((out, tail));
            }
            out.push(']');
        } else {
            out.push(ch);
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    None
}

/// Recursively parses inline `odoc` markup (`[code]`, `{b ...}`, `{i ...}`, `{e ...}`, `{{:url}label}`, `{!ref}`, `{{!ref}label}`).
///
/// # Arguments
/// * `text` - Raw inline `odoc` slice.
///
/// # Returns
/// Vector of [`OdocInline`] elements.
#[must_use]
pub fn parse_odoc_inlines(text: &str) -> Vec<OdocInline> {
    let mut nodes: Vec<OdocInline> = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after_br) = rest.strip_prefix('[')
            && let Some((code, tail)) = find_balanced_bracket_close(after_br)
        {
            nodes.push(OdocInline::Code(code));
            rest = tail;
            continue;
        }
        if let Some((inl, tail)) = try_parse_brace_inline(rest) {
            nodes.push(inl);
            rest = tail;
            continue;
        }
        let ch = rest.chars().next().unwrap_or(' ');
        push_inline_char(&mut nodes, ch);
        rest = rest.get(ch.len_utf8()..).unwrap_or("");
    }
    nodes
}

/// Attempts to parse a `{...}` inline `odoc` element (`{{:url}label}`, `{{!ref}label}`, `{!ref}`, `{b ...}`, `{i ...}`, `{e ...}`).
///
/// # Arguments
/// * `rest` - Slice starting at `{`.
///
/// # Returns
/// `Some((OdocInline, remaining_tail))` when balanced inline markup matches.
fn try_parse_brace_inline(rest: &str) -> Option<(OdocInline, &str)> {
    if let Some(after_ext) = rest.strip_prefix("{{:")
        && let Some((url_raw, after_url)) = find_balanced_brace_close(after_ext)
        && let Some((lbl_raw, tail)) = find_balanced_brace_close(after_url)
    {
        let url = url_raw.trim().to_owned();
        let lbl_trim = lbl_raw.trim();
        let label = if lbl_trim.is_empty() {
            vec![OdocInline::Text(url.clone())]
        } else {
            parse_odoc_inlines(lbl_trim)
        };
        return Some((OdocInline::ExternalLink { url, label }, tail));
    }
    if let Some(after_lxref) = rest.strip_prefix("{{!")
        && let Some((target_raw, after_target)) = find_balanced_brace_close(after_lxref)
        && let Some((lbl_raw, tail)) = find_balanced_brace_close(after_target)
    {
        let lbl_trim = lbl_raw.trim();
        let label = (!lbl_trim.is_empty()).then(|| parse_odoc_inlines(lbl_trim));
        return Some((
            OdocInline::Xref {
                raw: target_raw.trim().to_owned(),
                label,
            },
            tail,
        ));
    }
    if let Some(after_xref) = rest.strip_prefix("{!")
        && !after_xref.starts_with("modules:")
        && let Some((target_raw, tail)) = find_balanced_brace_close(after_xref)
    {
        return Some((
            OdocInline::Xref {
                raw: target_raw.trim().to_owned(),
                label: None,
            },
            tail,
        ));
    }
    let after_b = rest.strip_prefix('{')?;
    let mut cs = after_b.chars();
    let style_ch = cs.next()?;
    let ws_ch = cs.next()?;
    if !ws_ch.is_whitespace() || !matches!(style_ch, 'b' | 'i' | 'e') {
        return None;
    }
    let body_slice = after_b.get(style_ch.len_utf8().saturating_add(ws_ch.len_utf8())..)?;
    let (inner, tail) = find_balanced_brace_close(body_slice)?;
    let parsed_inner = parse_odoc_inlines(inner.trim());
    let node = match style_ch {
        'b' => OdocInline::Bold(parsed_inner),
        'i' => OdocInline::Italic(parsed_inner),
        _ => OdocInline::Emphasis(parsed_inner),
    };
    Some((node, tail))
}

/// Appends `ch` onto the trailing [`OdocInline::Text`] element (or pushes a new `Text` node).
///
/// # Arguments
/// * `nodes` - Inline accumulator.
/// * `ch` - Character to append.
fn push_inline_char(nodes: &mut Vec<OdocInline>, ch: char) {
    if let Some(OdocInline::Text(existing)) = nodes.last_mut() {
        existing.push(ch);
    } else {
        nodes.push(OdocInline::Text(ch.to_string()));
    }
}

/// Strips leading and trailing blank lines (preserving internal indentation) from fenced code/verbatim blocks.
///
/// # Arguments
/// * `raw` - Raw inner block text.
///
/// # Returns
/// Trimmed multi-line block string.
fn trim_block_newlines(raw: &str) -> String {
    let no_lead = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    no_lead.trim_end().to_owned()
}

/// Extracts concatenated plain text from a slice of [`OdocInline`] elements.
///
/// # Arguments
/// * `inlines` - Slice of [`OdocInline`] nodes.
///
/// # Returns
/// Plain unformatted text string.
fn plain_text_of_inlines(inlines: &[OdocInline]) -> String {
    let mut out = String::new();
    for node in inlines {
        match node {
            OdocInline::Text(s) | OdocInline::Code(s) => out.push_str(s),
            OdocInline::Bold(inner) | OdocInline::Italic(inner) | OdocInline::Emphasis(inner) => {
                out.push_str(&plain_text_of_inlines(inner));
            }
            OdocInline::ExternalLink { label, .. } => {
                out.push_str(&plain_text_of_inlines(label));
            }
            OdocInline::Xref { raw, label } => {
                if let Some(lbl) = label {
                    out.push_str(&plain_text_of_inlines(lbl));
                } else {
                    out.push_str(strip_odoc_kind_prefix(raw));
                }
            }
        }
    }
    out.trim().to_owned()
}

/// Converts a heading title string into a URL-safe lowercase `#anchor` slug.
///
/// # Arguments
/// * `title` - Plain heading title.
///
/// # Returns
/// Lowercase hyphenated anchor string.
fn slugify_anchor(title: &str) -> String {
    let mut slug = String::with_capacity(title.len());
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_end_matches('-');
    if trimmed.is_empty() {
        String::from("section")
    } else {
        trimmed.to_owned()
    }
}

/// Strips optional `odoc` namespace prefixes (`val:`, `type:`, `module:`, `module-type:`, `class:`, `class-type:`, `exception:`, `field:`, `const:`, `section:`).
///
/// # Arguments
/// * `raw` - Raw `{!...}` target string.
///
/// # Returns
/// Unprefixed OCaml path slice.
fn strip_odoc_kind_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in [
        "module-type:",
        "class-type:",
        "exception:",
        "section:",
        "module:",
        "class:",
        "field:",
        "const:",
        "type:",
        "val:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    trimmed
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
fn format_doc_markdown_body(doc: &ParsedOcamlDoc) -> String {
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
