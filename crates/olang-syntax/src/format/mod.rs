// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Width-aware Wadler/Oppen OCaml 5.5.2 formatter with interior AST-span comment attachment.

use std::path::Path;

/// Expression layout, trailing-match/sequence parenthesization guards, and public entrypoints.
mod exprs_and_guards;

pub use exprs_and_guards::{
    format_implementation_with_comments, format_interface_with_comments,
    format_ocaml_source_preserving_comments, format_ocaml_source_with_config,
};

use crate::ast::{
    AstArena, AttrPayload, Attribute, ClassSigField, ClassType, ClassTypeDecl, Constant,
    ConstructorDecl, Expr, FunctorParam, LetBinding, ModExpr, ModType, ModuleBinding, PrivateFlag,
    RecFlag, RecordFieldDecl, SigItem, StructItem, TypeDecl, TypeDeclKind,
};
use crate::doc_ir::{DocIR, DocstringFormatPolicy, FormatStyleConfig};
use crate::unparse::{
    unparse_attrs_fragment, unparse_class_sig_field_fragment, unparse_ctor_decl_fragment,
    unparse_let_lhs_fragment, unparse_mod_binding_header, unparse_record_field_decl_fragment,
    unparse_sig_item_no_semi, unparse_struct_item_no_semi, unparse_type_decl_header,
};
use crate::{lexer::Comment, source_map::SourceMap};
use exprs_and_guards::{mod_type_name_str, prepend_comment_lines};
use olang_error::OlangResult;
use olang_types::compiler::{ModExprId, ModTypeId, SigItemId, StructItemId};
use olang_types::span::ByteOffset;

///
/// # Arguments
/// * `path` - Source file path.
///
/// # Returns
/// `true` if `path` has extension `"mli"`, or `false` otherwise (defaulting to `.ml` implementation).
pub(super) fn is_interface_path(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()) == Some("mli")
}

/// `[@@@ocamlformat "disable" | "enable"]` floating directive classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OcamlformatDirective {
    /// Suspend formatting and preserve raw source bytes verbatim.
    Disable,
    /// Resume Wadler/Oppen formatting after a disabled region.
    Enable,
}

/// Classifies a floating `[@@@ocamlformat "..."]` attribute if present.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `attr` - Candidate [`Attribute`].
///
/// # Returns
/// `Some(OcamlformatDirective)` for `"disable"` or `"enable"`, else `None`.
pub(super) fn classify_ocamlformat_attr(
    arena: &AstArena,
    attr: &Attribute,
) -> Option<OcamlformatDirective> {
    if attr.name.as_str() != "ocamlformat" {
        return None;
    }
    let AttrPayload::Expr(eid) = attr.payload else {
        return None;
    };
    let Expr::Constant(Constant::String(bytes)) = &arena.get(eid).ok()?.kind else {
        return None;
    };
    match bytes.as_slice() {
        b"disable" => Some(OcamlformatDirective::Disable),
        b"enable" => Some(OcamlformatDirective::Enable),
        _ => None,
    }
}

/// Normalizes comment text under `policy` (trimming trailing horizontal spaces on docstring lines when enabled).
///
/// # Arguments
/// * `raw` - Original comment slice (`(* ... *)` or `(** ... *)`).
/// * `policy` - [`DocstringFormatPolicy`].
///
/// # Returns
/// Normalized comment text.
pub(super) fn normalize_comment_text(raw: &str, policy: DocstringFormatPolicy) -> String {
    if policy == DocstringFormatPolicy::NormalizeWhitespace
        && raw.starts_with("(**")
        && raw != "(**)"
        && raw.contains('\n')
    {
        let lines: Vec<&str> = raw.lines().map(str::trim_end).collect();
        return lines.join("\n");
    }
    raw.to_owned()
}

/// Stateful AST-to-[`DocIR`] builder tracking span-ordered comment consumption.
pub(super) struct FormatBuilder<'a> {
    /// Syntax node arena.
    pub(super) arena: &'a AstArena,
    /// Physical line resolver.
    pub(super) source_map: &'a SourceMap,
    /// Optional LF-normalized preprocessed source buffer (for `[@@@ocamlformat "disable"]` slices).
    pub(super) preprocessed_src: Option<&'a str>,
    /// Layout style configuration.
    pub(super) config: &'a FormatStyleConfig,
    /// Captured lexical comments in byte-offset order.
    pub(super) comments: &'a [Comment],
    /// Per-comment consumption flags ensuring every comment is emitted exactly once at its innermost site.
    pub(super) consumed: Vec<bool>,
}

impl<'a> FormatBuilder<'a> {
    /// Creates a [`FormatBuilder`] initialized with all `comments` unconsumed.
    ///
    /// # Arguments
    /// * `arena` - Shared [`AstArena`].
    /// * `source_map` - [`SourceMap`].
    /// * `preprocessed_src` - Optional preprocessed text buffer.
    /// * `config` - [`FormatStyleConfig`].
    /// * `comments` - Ordered [`Comment`] slice.
    ///
    /// # Returns
    /// Fresh [`FormatBuilder`].
    pub(super) fn new(
        arena: &'a AstArena,
        source_map: &'a SourceMap,
        preprocessed_src: Option<&'a str>,
        config: &'a FormatStyleConfig,
        comments: &'a [Comment],
    ) -> Self {
        Self {
            arena,
            source_map,
            preprocessed_src,
            config,
            comments,
            consumed: vec![false; comments.len()],
        }
    }

    /// Marks all comments whose start offset falls in `[lo, hi)` as consumed (used for verbatim disabled spans).
    ///
    /// # Arguments
    /// * `lo` - Inclusive lower byte offset.
    /// * `hi` - Exclusive upper byte offset.
    pub(super) fn mark_comments_in_range_consumed(&mut self, lo: usize, hi: usize) {
        for (c, flag) in self.comments.iter().zip(self.consumed.iter_mut()) {
            if c.span.start().get() >= lo && c.span.start().get() < hi {
                *flag = true;
            }
        }
    }

    /// Collects all unconsumed comments ending at or before `limit_byte` (and starting at or after `min_byte`).
    ///
    /// # Arguments
    /// * `min_byte` - Inclusive lower byte bound of the enclosing container.
    /// * `limit_byte` - Inclusive upper byte bound (`comment.end <= limit_byte`).
    ///
    /// # Returns
    /// Ordered normalized comment strings consumed in `[min_byte, limit_byte]`.
    pub(super) fn take_comments_before(
        &mut self,
        min_byte: usize,
        limit_byte: usize,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for (c, flag) in self.comments.iter().zip(self.consumed.iter_mut()) {
            if c.span.start().get() >= min_byte && c.span.end().get() <= limit_byte && !*flag {
                *flag = true;
                out.push(normalize_comment_text(
                    &c.text,
                    self.config.parse_docstrings,
                ));
            }
        }
        out
    }

    /// Collects unconsumed comments sitting on the same physical line after `elem_end_byte` and before `next_start_byte`.
    ///
    /// # Arguments
    /// * `elem_end_byte` - End byte offset of the completed declaration, field, arm, or constructor.
    /// * `next_start_byte` - Start byte offset of the next sibling item (or container end).
    ///
    /// # Returns
    /// [`DocIR`] sequence of [`DocIR::LineSuffixComment`] nodes (or [`DocIR::Empty`]).
    pub(super) fn take_same_line_trailing_doc(
        &mut self,
        elem_end_byte: usize,
        next_start_byte: usize,
    ) -> DocIR {
        let end_line = self
            .source_map
            .physical_line(ByteOffset::new(elem_end_byte));
        let mut parts = Vec::new();
        for (c, flag) in self.comments.iter().zip(self.consumed.iter_mut()) {
            if c.span.start().get() >= elem_end_byte
                && c.span.start().get() < next_start_byte
                && self.source_map.physical_line(c.span.start()) == end_line
            {
                *flag = true;
                parts.push(DocIR::LineSuffixComment(normalize_comment_text(
                    &c.text,
                    self.config.parse_docstrings,
                )));
            }
        }
        DocIR::concat(parts)
    }

    /// Formats a sequence of [`StructItemId`]s inside `scope_bounds` (`(lo, hi)`).
    ///
    /// Preserves `[@@@ocamlformat "disable"]` spans verbatim, attaches leading/same-line/dangling
    /// comments, and emits `;;` **only** immediately before a non-initial [`StructItem::Eval`].
    ///
    /// # Arguments
    /// * `items` - Ordered [`StructItemId`] slice.
    /// * `scope_bounds` - Enclosing `(start_byte, end_byte)` container bounds.
    ///
    /// # Returns
    /// [`DocIR`] representing the formatted structure body.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_struct_item_list(
        &mut self,
        items: &[StructItemId],
        scope_bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        let mut parts: Vec<DocIR> = Vec::new();
        let mut idx: usize = 0;
        while let Some(&id) = items.get(idx) {
            let node = self.arena.get(id)?;
            if idx > 0 {
                parts.push(DocIR::HardLine);
                if matches!(node.kind, StructItem::Eval(_)) {
                    parts.push(DocIR::text(";;"));
                    parts.push(DocIR::HardLine);
                }
            }

            if let StructItem::FloatingAttr(attr) = &node.kind
                && classify_ocamlformat_attr(self.arena, attr)
                    == Some(OcamlformatDirective::Disable)
                && let Some(raw) = self.preprocessed_src
            {
                let start_b = node.span.start().get();
                let (end_idx, end_b) = self.find_struct_disable_end(items, idx, scope_bounds.1)?;
                let lead = self.take_comments_before(scope_bounds.0, start_b);
                for c in lead {
                    parts.push(DocIR::text(c));
                    parts.push(DocIR::HardLine);
                }
                self.mark_comments_in_range_consumed(start_b, end_b);
                let slice = raw.get(start_b..end_b).unwrap_or("").trim_end();
                parts.push(DocIR::text(slice));
                idx = end_idx.saturating_add(1);
                continue;
            }

            let next_start = items
                .get(idx.saturating_add(1))
                .and_then(|&nid| self.arena.get(nid).ok())
                .map_or(scope_bounds.1, |n| n.span.start().get());
            let item_doc = self.fmt_single_struct_item(id, scope_bounds.0)?;
            let trailing = self.take_same_line_trailing_doc(node.span.end().get(), next_start);
            parts.push(item_doc);
            parts.push(trailing);
            idx = idx.saturating_add(1);
        }

        let dangling = self.take_comments_before(scope_bounds.0, scope_bounds.1);
        for c in dangling {
            if !parts.is_empty() {
                parts.push(DocIR::HardLine);
            }
            parts.push(DocIR::text(c));
        }
        Ok(DocIR::concat(parts))
    }

    /// Locates the matching `[@@@ocamlformat "enable"]` (or block end) for a disabled structure region.
    ///
    /// # Arguments
    /// * `items` - Enclosing [`StructItemId`] slice.
    /// * `disable_idx` - Index of `[@@@ocamlformat "disable"]`.
    /// * `fallback_end` - Fallback end byte offset if no `"enable"` attribute follows.
    ///
    /// # Returns
    /// `(last_consumed_item_idx, exclusive_end_byte)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn find_struct_disable_end(
        &self,
        items: &[StructItemId],
        disable_idx: usize,
        fallback_end: usize,
    ) -> OlangResult<(usize, usize)> {
        let mut cur = disable_idx.saturating_add(1);
        let mut last_idx = disable_idx;
        let mut last_end = self
            .arena
            .get(
                items
                    .get(disable_idx)
                    .copied()
                    .unwrap_or(StructItemId::new(0)),
            )?
            .span
            .end()
            .get();
        while let Some(&id) = items.get(cur) {
            let node = self.arena.get(id)?;
            last_idx = cur;
            last_end = node.span.end().get();
            if let StructItem::FloatingAttr(attr) = &node.kind
                && classify_ocamlformat_attr(self.arena, attr) == Some(OcamlformatDirective::Enable)
            {
                return Ok((cur, last_end));
            }
            cur = cur.saturating_add(1);
        }
        let raw_len = self.preprocessed_src.map_or(last_end, str::len);
        Ok((last_idx, fallback_end.min(raw_len).max(last_end)))
    }

    /// Formats a sequence of [`SigItemId`]s inside `scope_bounds` (`(lo, hi)`) with zero `;;`.
    ///
    /// # Arguments
    /// * `items` - Ordered [`SigItemId`] slice.
    /// * `scope_bounds` - Enclosing `(start_byte, end_byte)` container bounds.
    ///
    /// # Returns
    /// [`DocIR`] representing the formatted signature body.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_sig_item_list(
        &mut self,
        items: &[SigItemId],
        scope_bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        let mut parts: Vec<DocIR> = Vec::new();
        for (idx, &id) in items.iter().enumerate() {
            let node = self.arena.get(id)?;
            if idx > 0 {
                parts.push(DocIR::HardLine);
            }
            let next_start = items
                .get(idx.saturating_add(1))
                .and_then(|&nid| self.arena.get(nid).ok())
                .map_or(scope_bounds.1, |n| n.span.start().get());
            let item_doc = self.fmt_single_sig_item(id, scope_bounds.0)?;
            let trailing = self.take_same_line_trailing_doc(node.span.end().get(), next_start);
            parts.push(item_doc);
            parts.push(trailing);
        }
        let dangling = self.take_comments_before(scope_bounds.0, scope_bounds.1);
        for c in dangling {
            if !parts.is_empty() {
                parts.push(DocIR::HardLine);
            }
            parts.push(DocIR::text(c));
        }
        Ok(DocIR::concat(parts))
    }

    /// Formats a single [`StructItemId`] with leading comments and recursive interior formatting.
    ///
    /// # Arguments
    /// * `id` - Target [`StructItemId`].
    /// * `min_byte` - Enclosing scope lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_single_struct_item(
        &mut self,
        id: StructItemId,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let node = self.arena.get(id)?;
        let start_b = node.span.start().get();
        let leading = self.take_comments_before(min_byte, start_b);
        let attrs_s = unparse_attrs_fragment(self.arena, &node.attrs)?;
        let body_doc = match &node.kind {
            StructItem::Eval(eid) => DocIR::concat(vec![
                self.fmt_expr(*eid, start_b, false)?,
                DocIR::text(attrs_s),
            ]),
            StructItem::Value { rec_flag, bindings } => {
                let kw = match rec_flag {
                    RecFlag::NonRecursive => "let ",
                    RecFlag::Recursive => "let rec ",
                };
                DocIR::concat(vec![
                    self.fmt_let_bindings(kw, bindings, start_b)?,
                    DocIR::text(attrs_s),
                ])
            }
            StructItem::Module(mb) => {
                let mb_doc = self.fmt_module_binding("module ", mb, start_b)?;
                DocIR::concat(vec![mb_doc, DocIR::text(attrs_s)])
            }
            StructItem::ModuleType {
                name,
                sig_ty: Some(mt),
            } => {
                let nm = mod_type_name_str(name);
                let mt_doc = self.fmt_mod_type(*mt, start_b)?;
                DocIR::concat(vec![
                    DocIR::text(format!("module type {nm} = ")),
                    mt_doc,
                    DocIR::text(attrs_s),
                ])
            }
            StructItem::Type { rec_flag, decls } => {
                let kw = match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                };
                DocIR::concat(vec![
                    self.fmt_type_decls(kw, decls, start_b, node.span.end().get())?,
                    DocIR::text(attrs_s),
                ])
            }
            StructItem::External(_)
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::RecModule(_)
            | StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::Open { .. }
            | StructItem::Include(_)
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {
                let inner = self.take_comments_before(start_b, node.span.end().get());
                let mut sub = Vec::new();
                for c in inner {
                    sub.push(DocIR::text(c));
                    sub.push(DocIR::HardLine);
                }
                sub.push(DocIR::text(unparse_struct_item_no_semi(self.arena, id)?));
                DocIR::concat(sub)
            }
        };
        Ok(prepend_comment_lines(leading, body_doc))
    }

    /// Formats a single [`SigItemId`] with leading comments and recursive interior formatting.
    ///
    /// # Arguments
    /// * `id` - Target [`SigItemId`].
    /// * `min_byte` - Enclosing scope lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_single_sig_item(
        &mut self,
        id: SigItemId,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let node = self.arena.get(id)?;
        let start_b = node.span.start().get();
        let leading = self.take_comments_before(min_byte, start_b);
        let attrs_s = unparse_attrs_fragment(self.arena, &node.attrs)?;
        let body_doc = match &node.kind {
            SigItem::Type { rec_flag, decls } => {
                let kw = match rec_flag {
                    RecFlag::Recursive => "type ",
                    RecFlag::NonRecursive => "type nonrec ",
                };
                DocIR::concat(vec![
                    self.fmt_type_decls(kw, decls, start_b, node.span.end().get())?,
                    DocIR::text(attrs_s),
                ])
            }
            SigItem::Module {
                name,
                params,
                sig_ty,
            } if params.is_empty() && matches!(self.arena.get(*sig_ty)?.kind, ModType::Sig(_)) => {
                let nm = name.as_ref().map_or("_", |u| u.as_str());
                let mt_doc = self.fmt_mod_type(*sig_ty, start_b)?;
                DocIR::concat(vec![
                    DocIR::text(format!("module {nm} : ")),
                    mt_doc,
                    DocIR::text(attrs_s),
                ])
            }
            SigItem::ModuleType {
                name,
                sig_ty: Some(mt),
            } => {
                let nm = mod_type_name_str(name);
                let mt_doc = self.fmt_mod_type(*mt, start_b)?;
                DocIR::concat(vec![
                    DocIR::text(format!("module type {nm} = ")),
                    mt_doc,
                    DocIR::text(attrs_s),
                ])
            }
            SigItem::Class(cts) => DocIR::concat(vec![
                self.fmt_class_type_decls("class ", cts, " : ", start_b)?,
                DocIR::text(attrs_s),
            ]),
            SigItem::ClassType(cts) => DocIR::concat(vec![
                self.fmt_class_type_decls("class type ", cts, " = ", start_b)?,
                DocIR::text(attrs_s),
            ]),
            SigItem::Value { .. }
            | SigItem::External(_)
            | SigItem::TypeExt(_)
            | SigItem::Exception(_)
            | SigItem::Module { .. }
            | SigItem::RecModule(_)
            | SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::Open { .. }
            | SigItem::Include(_)
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {
                let inner = self.take_comments_before(start_b, node.span.end().get());
                let mut sub = Vec::new();
                for c in inner {
                    sub.push(DocIR::text(c));
                    sub.push(DocIR::HardLine);
                }
                sub.push(DocIR::text(unparse_sig_item_no_semi(self.arena, id)?));
                DocIR::concat(sub)
            }
        };
        Ok(prepend_comment_lines(leading, body_doc))
    }

    /// Formats `let [rec] b1 = rhs1 and b2 = rhs2` using width-aware [`DocIR::Group`] indentation.
    ///
    /// # Arguments
    /// * `lead_kw` - `"let "` or `"let rec "`.
    /// * `bindings` - Non-empty [`LetBinding`] slice.
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_let_bindings(
        &mut self,
        lead_kw: &str,
        bindings: &[LetBinding],
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut parts = Vec::new();
        for (idx, lb) in bindings.iter().enumerate() {
            if idx > 0 {
                parts.push(DocIR::HardLine);
            }
            let b_lead = self.take_comments_before(min_byte, lb.span.start().get());
            let kw = if idx == 0 { lead_kw } else { "and " };
            let lhs = unparse_let_lhs_fragment(self.arena, lb)?;
            let rhs_doc = self.fmt_expr(lb.expr, lb.span.start().get(), false)?;
            let attrs_s = unparse_attrs_fragment(self.arena, &lb.attrs)?;
            let single = DocIR::group(DocIR::concat(vec![
                DocIR::text(format!("{kw}{lhs} =")),
                DocIR::indent(
                    self.config.indent_width,
                    DocIR::concat(vec![DocIR::SpaceOrLine, rhs_doc, DocIR::text(attrs_s)]),
                ),
            ]));
            parts.push(prepend_comment_lines(b_lead, single));
        }
        Ok(DocIR::concat(parts))
    }

    /// Formats a [`ModuleBinding`] (`module Name ... = ModExpr`), recursing into `struct ... end` bodies.
    ///
    /// # Arguments
    /// * `prefix_kw` - `"module "` or `"let module "`.
    /// * `mb` - [`ModuleBinding`].
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_module_binding(
        &mut self,
        prefix_kw: &str,
        mb: &ModuleBinding,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let lead = self.take_comments_before(min_byte, mb.span.start().get());
        let hdr = unparse_mod_binding_header(self.arena, mb)?;
        let me_doc = self.fmt_mod_expr(mb.expr, mb.span.start().get())?;
        let attrs_s = unparse_attrs_fragment(self.arena, &mb.attrs)?;
        let doc = DocIR::concat(vec![
            DocIR::text(format!("{prefix_kw}{hdr} = ")),
            me_doc,
            DocIR::text(attrs_s),
        ]);
        Ok(prepend_comment_lines(lead, doc))
    }

    /// Formats a [`ModExprId`] (`struct ... end`, `functor ... ->`, `(me : mt)`, etc.) with interior comments.
    ///
    /// # Arguments
    /// * `id` - [`ModExprId`].
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_mod_expr(&mut self, id: ModExprId, min_byte: usize) -> OlangResult<DocIR> {
        let node = self.arena.get(id)?;
        let start_b = node.span.start().get();
        let end_b = node.span.end().get();
        let lead = self.take_comments_before(min_byte, start_b);
        let body = match &node.kind {
            ModExpr::Struct(items) => {
                let inner = self.fmt_struct_item_list(items, (start_b, end_b))?;
                if matches!(inner, DocIR::Empty) {
                    DocIR::text("struct end")
                } else {
                    DocIR::concat(vec![
                        DocIR::text("struct"),
                        DocIR::indent(
                            self.config.indent_width,
                            DocIR::concat(vec![DocIR::HardLine, inner]),
                        ),
                        DocIR::HardLine,
                        DocIR::text("end"),
                    ])
                }
            }
            ModExpr::Functor {
                param: FunctorParam::Unit,
                body: sub,
            } => DocIR::concat(vec![
                DocIR::text("functor () -> "),
                self.fmt_mod_expr(*sub, start_b)?,
            ]),
            ModExpr::Constraint { expr, sig_ty } => DocIR::concat(vec![
                DocIR::text("("),
                self.fmt_mod_expr(*expr, start_b)?,
                DocIR::text(" : "),
                self.fmt_mod_type(*sig_ty, start_b)?,
                DocIR::text(")"),
            ]),
            ModExpr::Path(_)
            | ModExpr::Functor { .. }
            | ModExpr::Apply { .. }
            | ModExpr::Unpack { .. }
            | ModExpr::Extension { .. } => {
                let mut tmp = self.arena.clone();
                let tmp_id = tmp.alloc(StructItem::Include(id), node.span);
                let txt = unparse_struct_item_no_semi(&tmp, tmp_id)?;
                DocIR::text(txt.strip_prefix("include ").unwrap_or(&txt))
            }
        };
        Ok(prepend_comment_lines(lead, body))
    }

    /// Formats a [`ModTypeId`] (`sig ... end` and atomic/with/functor signatures) with interior comments.
    ///
    /// # Arguments
    /// * `id` - [`ModTypeId`].
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_mod_type(&mut self, id: ModTypeId, min_byte: usize) -> OlangResult<DocIR> {
        let node = self.arena.get(id)?;
        let start_b = node.span.start().get();
        let end_b = node.span.end().get();
        let lead = self.take_comments_before(min_byte, start_b);
        let body = if let ModType::Sig(items) = &node.kind {
            let inner = self.fmt_sig_item_list(items, (start_b, end_b))?;
            if matches!(inner, DocIR::Empty) {
                DocIR::text("sig end")
            } else {
                DocIR::concat(vec![
                    DocIR::text("sig"),
                    DocIR::indent(
                        self.config.indent_width,
                        DocIR::concat(vec![DocIR::HardLine, inner]),
                    ),
                    DocIR::HardLine,
                    DocIR::text("end"),
                ])
            }
        } else {
            let mut tmp = self.arena.clone();
            let tmp_id = tmp.alloc(SigItem::Include(id), node.span);
            let txt = unparse_sig_item_no_semi(&tmp, tmp_id)?;
            DocIR::text(txt.strip_prefix("include ").unwrap_or(&txt))
        };
        Ok(prepend_comment_lines(lead, body))
    }

    /// Formats `type [nonrec] d1 and d2` declarations with per-constructor and per-field comment attachment.
    ///
    /// # Arguments
    /// * `lead_kw` - `"type "` or `"type nonrec "`.
    /// * `decls` - [`TypeDecl`] slice.
    /// * `min_byte` - Enclosing lower byte bound.
    /// * `item_end_byte` - End byte offset of the `type` group.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_type_decls(
        &mut self,
        lead_kw: &str,
        decls: &[TypeDecl],
        min_byte: usize,
        item_end_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut parts = Vec::new();
        for (idx, decl) in decls.iter().enumerate() {
            if idx > 0 {
                parts.push(DocIR::HardLine);
            }
            let kw = if idx == 0 { lead_kw } else { "and " };
            let next_decl_start = decls
                .get(idx.saturating_add(1))
                .map_or(item_end_byte, |nd| nd.span.start().get());
            parts.push(self.fmt_single_type_decl(kw, decl, min_byte, next_decl_start)?);
        }
        Ok(DocIR::concat(parts))
    }

    /// Formats one [`TypeDecl`] (`Variant`, `Record`, or `Abstract`/`Open`/`External`) into [`DocIR`].
    ///
    /// # Arguments
    /// * `kw` - `"type "`, `"type nonrec "`, or `"and "`.
    /// * `decl` - [`TypeDecl`] to format.
    /// * `min_byte` - Enclosing lower byte bound.
    /// * `decl_bound_end` - Upper byte bound before the next `and` declaration.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_single_type_decl(
        &mut self,
        kw: &str,
        decl: &TypeDecl,
        min_byte: usize,
        decl_bound_end: usize,
    ) -> OlangResult<DocIR> {
        let start_b = decl.span.start().get();
        let lead = self.take_comments_before(min_byte, start_b);
        let repr_doc = match (&decl.kind, decl.constraints.is_empty()) {
            (TypeDeclKind::Variant(ctors), true) => {
                self.fmt_variant_ctors(ctors, start_b, decl_bound_end)?
            }
            (TypeDeclKind::Record(fields), true) => {
                self.fmt_record_field_decls(fields, start_b, decl.span.end().get())?
            }
            (
                TypeDeclKind::Variant(_)
                | TypeDeclKind::Record(_)
                | TypeDeclKind::Abstract
                | TypeDeclKind::Open
                | TypeDeclKind::External(_),
                _,
            ) => {
                let mut tmp = self.arena.clone();
                let tmp_id = tmp.alloc(
                    StructItem::Type {
                        rec_flag: RecFlag::Recursive,
                        decls: vec![decl.clone()],
                    },
                    decl.span,
                );
                let raw_txt = unparse_struct_item_no_semi(&tmp, tmp_id)?;
                let body_txt = raw_txt.strip_prefix("type ").unwrap_or(&raw_txt);
                return Ok(prepend_comment_lines(
                    lead,
                    DocIR::text(format!("{kw}{body_txt}")),
                ));
            }
        };

        let hdr = unparse_type_decl_header(self.arena, decl)?;
        let priv_s = if decl.private_flag == PrivateFlag::Private {
            "private "
        } else {
            ""
        };
        let attrs_s = unparse_attrs_fragment(self.arena, &decl.attrs)?;
        let full = DocIR::group(DocIR::concat(vec![
            DocIR::text(format!("{kw}{hdr} = {priv_s}")),
            repr_doc,
            DocIR::text(attrs_s),
        ]));
        Ok(prepend_comment_lines(lead, full))
    }

    /// Formats variant [`ConstructorDecl`]s with per-constructor leading and trailing comment attachment.
    ///
    /// # Arguments
    /// * `ctors` - Constructor slice.
    /// * `min_byte` - Declaration start byte.
    /// * `end_byte` - Declaration end byte.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn fmt_variant_ctors(
        &mut self,
        ctors: &[ConstructorDecl],
        min_byte: usize,
        end_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut items = Vec::new();
        for (idx, c) in ctors.iter().enumerate() {
            let c_lead = self.take_comments_before(min_byte, c.span.start().get());
            let next_start = ctors
                .get(idx.saturating_add(1))
                .map_or(end_byte, |nc| nc.span.start().get());
            let c_txt = unparse_ctor_decl_fragment(self.arena, c)?;
            let trailing = self.take_same_line_trailing_doc(c.span.end().get(), next_start);
            let sep = if idx == 0 {
                DocIR::IfBreak {
                    broken: Box::new(DocIR::concat(vec![DocIR::SpaceOrLine, DocIR::text("| ")])),
                    flat: Box::new(DocIR::Empty),
                }
            } else {
                DocIR::concat(vec![DocIR::SpaceOrLine, DocIR::text("| ")])
            };
            items.push(sep);
            items.push(prepend_comment_lines(
                c_lead,
                DocIR::concat(vec![DocIR::text(c_txt), trailing]),
            ));
        }
        Ok(DocIR::indent(
            self.config.indent_width,
            DocIR::concat(items),
        ))
    }

    /// Formats `{ f1 : t1; f2 : t2 }` record type fields with per-field comment attachment.
    ///
    /// # Arguments
    /// * `fields` - [`RecordFieldDecl`] slice.
    /// * `min_byte` - Declaration start byte.
    /// * `end_byte` - Declaration end byte.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid type IDs.
    pub(super) fn fmt_record_field_decls(
        &mut self,
        fields: &[RecordFieldDecl],
        min_byte: usize,
        end_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut inner = Vec::new();
        for (idx, rf) in fields.iter().enumerate() {
            let ty_span = self.arena.get(rf.ty)?.span;
            let rf_lead = self.take_comments_before(min_byte, ty_span.start().get());
            let next_start = fields
                .get(idx.saturating_add(1))
                .and_then(|nf| self.arena.get(nf.ty).ok())
                .map_or(end_byte, |n| n.span.start().get());
            if idx > 0 {
                inner.push(DocIR::SpaceOrLine);
            }
            let rf_txt = unparse_record_field_decl_fragment(self.arena, rf)?;
            let semi = if idx.saturating_add(1) < fields.len() {
                ";"
            } else {
                ""
            };
            let trailing = self.take_same_line_trailing_doc(ty_span.end().get(), next_start);
            inner.push(prepend_comment_lines(
                rf_lead,
                DocIR::concat(vec![DocIR::text(format!("{rf_txt}{semi}")), trailing]),
            ));
        }
        let dangling = self.take_comments_before(min_byte, end_byte);
        for c in dangling {
            inner.push(DocIR::HardLine);
            inner.push(DocIR::text(c));
        }
        Ok(DocIR::group(DocIR::concat(vec![
            DocIR::text("{"),
            DocIR::indent(
                self.config.indent_width,
                DocIR::concat(vec![DocIR::SpaceOrLine, DocIR::concat(inner)]),
            ),
            DocIR::SpaceOrLine,
            DocIR::text("}"),
        ])))
    }

    /// Formats `class [type] ... = object ... end` signature declarations with interior comments.
    ///
    /// # Arguments
    /// * `lead_kw` - `"class "` or `"class type "`.
    /// * `cts` - [`ClassTypeDecl`] slice.
    /// * `sep` - `" : "` or `" = "`.
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_class_type_decls(
        &mut self,
        lead_kw: &str,
        cts: &[ClassTypeDecl],
        sep: &str,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut parts = Vec::new();
        for (idx, ct) in cts.iter().enumerate() {
            if idx > 0 {
                parts.push(DocIR::HardLine);
            }
            let kw = if idx == 0 { lead_kw } else { "and " };
            let ct_node = self.arena.get(ct.body)?;
            if ct.params.is_empty()
                && ct.attrs.is_empty()
                && let ClassType::Signature {
                    self_ty: None,
                    fields,
                } = &ct_node.kind
            {
                let virt = match ct.virtual_flag {
                    crate::ast::VirtualFlag::Virtual => "virtual ",
                    crate::ast::VirtualFlag::Concrete => "",
                };
                let body_doc = self.fmt_class_sig_body(
                    fields,
                    (ct_node.span.start().get(), ct_node.span.end().get()),
                )?;
                parts.push(DocIR::concat(vec![
                    DocIR::text(format!("{kw}{virt}{}{sep}", ct.name.as_str())),
                    body_doc,
                ]));
            } else {
                let inner = self.take_comments_before(min_byte, ct.span.end().get());
                let mut tmp = self.arena.clone();
                let tmp_id = tmp.alloc(SigItem::ClassType(vec![ct.clone()]), ct.span);
                let raw = unparse_sig_item_no_semi(&tmp, tmp_id)?;
                let body = raw.strip_prefix("class type ").unwrap_or(&raw);
                let replaced = if sep == " : " {
                    body.replacen(" = ", " : ", 1)
                } else {
                    body.to_owned()
                };
                parts.push(prepend_comment_lines(
                    inner,
                    DocIR::text(format!("{kw}{replaced}")),
                ));
            }
        }
        Ok(DocIR::concat(parts))
    }

    /// Formats `object ... end` class signature fields with dangling empty-object comment support.
    ///
    /// # Arguments
    /// * `fields` - [`ClassSigField`] slice.
    /// * `bounds` - `(start_byte, end_byte)` of `object ... end`.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    pub(super) fn fmt_class_sig_body(
        &mut self,
        fields: &[ClassSigField],
        bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        let mut inner = Vec::new();
        for (idx, csf) in fields.iter().enumerate() {
            if idx > 0 {
                inner.push(DocIR::HardLine);
            }
            inner.push(DocIR::text(unparse_class_sig_field_fragment(
                self.arena, csf,
            )?));
        }
        let dangling = self.take_comments_before(bounds.0, bounds.1);
        for c in dangling {
            if !inner.is_empty() {
                inner.push(DocIR::HardLine);
            }
            inner.push(DocIR::text(c));
        }
        if inner.is_empty() {
            Ok(DocIR::text("object end"))
        } else {
            Ok(DocIR::concat(vec![
                DocIR::text("object"),
                DocIR::indent(
                    self.config.indent_width,
                    DocIR::concat(vec![DocIR::HardLine, DocIR::concat(inner)]),
                ),
                DocIR::HardLine,
                DocIR::text("end"),
            ]))
        }
    }
}
