// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Width-aware Wadler/Oppen OCaml 5.5.2 formatter with interior AST-span comment attachment.
//!
//! Translates parsed `.ml` and `.mli` syntax trees into [`crate::doc_ir::DocIR`] layouts under
//! [`crate::doc_ir::FormatStyleConfig`], attaching every `(* ... *)` and `(** ... *)` comment by
//! byte span to its innermost enclosing AST construct without emitting spurious trailing `;;`.

use std::path::Path;

use olang_error::OlangResult;
use olang_types::{
    compiler::{ExprId, ModExprId, ModTypeId, SigItemId, StructItemId},
    span::{ByteOffset, SourceSpan},
};

use crate::{
    ast::{
        ArrayKind, AstArena, AttrPayload, Attribute, CallArg, ClassSigField, ClassType,
        ClassTypeDecl, Constant, ConstructorDecl, Expr, FunctionExpr, FunctorParam,
        ImplementationUnit, InterfaceUnit, LetBinding, LocalDeclItem, MatchArm, MatchRhs, ModExpr,
        ModType, ModTypeName, ModuleBinding, ObjectBody, OverrideFlag, ParamLabel, PrivateFlag,
        RecFlag, RecordExprField, RecordFieldDecl, SigItem, StructItem, TypeDecl, TypeDeclKind,
    },
    doc_ir::{DocIR, DocstringFormatPolicy, FormatStyleConfig, render_doc_ir},
    lexer::{Comment, tokenize_with_comments},
    parser::{parse_implementation_tokens, parse_interface_tokens},
    preprocess::{PreprocessConfig, extract_leading_shebang, preprocess_source},
    source_map::SourceMap,
    unparse::{
        expr_needs_parens, unparse_attrs_fragment, unparse_class_field_fragment,
        unparse_class_sig_field_fragment, unparse_ctor_decl_fragment, unparse_expr_fragment,
        unparse_fun_header_fragment, unparse_let_lhs_fragment, unparse_mod_binding_header,
        unparse_pat_fragment, unparse_record_field_decl_fragment, unparse_sig_item_no_semi,
        unparse_struct_item_no_semi, unparse_type_decl_header,
    },
};

/// Reports whether `path` designates an OCaml `.mli` interface unit.
///
/// # Arguments
/// * `path` - Source file path.
///
/// # Returns
/// `true` if `path` has extension `"mli"`, or `false` otherwise (defaulting to `.ml` implementation).
fn is_interface_path(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()) == Some("mli")
}

/// `[@@@ocamlformat "disable" | "enable"]` floating directive classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OcamlformatDirective {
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
fn classify_ocamlformat_attr(arena: &AstArena, attr: &Attribute) -> Option<OcamlformatDirective> {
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
fn normalize_comment_text(raw: &str, policy: DocstringFormatPolicy) -> String {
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
struct FormatBuilder<'a> {
    /// Syntax node arena.
    arena: &'a AstArena,
    /// Physical line resolver.
    source_map: &'a SourceMap,
    /// Optional LF-normalized preprocessed source buffer (for `[@@@ocamlformat "disable"]` slices).
    preprocessed_src: Option<&'a str>,
    /// Layout style configuration.
    config: &'a FormatStyleConfig,
    /// Captured lexical comments in byte-offset order.
    comments: &'a [Comment],
    /// Per-comment consumption flags ensuring every comment is emitted exactly once at its innermost site.
    consumed: Vec<bool>,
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
    fn new(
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
    fn mark_comments_in_range_consumed(&mut self, lo: usize, hi: usize) {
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
    fn take_comments_before(&mut self, min_byte: usize, limit_byte: usize) -> Vec<String> {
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
    fn take_same_line_trailing_doc(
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
    fn fmt_struct_item_list(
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
    fn find_struct_disable_end(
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
    fn fmt_sig_item_list(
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
    fn fmt_single_struct_item(&mut self, id: StructItemId, min_byte: usize) -> OlangResult<DocIR> {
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
    fn fmt_single_sig_item(&mut self, id: SigItemId, min_byte: usize) -> OlangResult<DocIR> {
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
    fn fmt_let_bindings(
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
    fn fmt_module_binding(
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
    fn fmt_mod_expr(&mut self, id: ModExprId, min_byte: usize) -> OlangResult<DocIR> {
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
    fn fmt_mod_type(&mut self, id: ModTypeId, min_byte: usize) -> OlangResult<DocIR> {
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
    fn fmt_type_decls(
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
    fn fmt_single_type_decl(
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
    fn fmt_variant_ctors(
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
    fn fmt_record_field_decls(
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
    fn fmt_class_type_decls(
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
    fn fmt_class_sig_body(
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

    /// Formats an [`ExprId`] into width-aware [`DocIR`] with interior comment attachment.
    ///
    /// # Arguments
    /// * `id` - Target [`ExprId`].
    /// * `min_byte` - Enclosing lower byte bound for leading comments.
    /// * `need_parens` - Whether open/compound expressions must be wrapped in `(...)`.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_expr(&mut self, id: ExprId, min_byte: usize, need_parens: bool) -> OlangResult<DocIR> {
        let node = self.arena.get(id)?;
        let start_b = node.span.start().get();
        let end_b = node.span.end().get();
        let leading = self.take_comments_before(min_byte, start_b);
        let wrap = need_parens && expr_needs_parens(&node.kind);
        let core_doc = self.fmt_expr_core(id, (start_b, end_b))?;
        let wrapped = if wrap {
            DocIR::concat(vec![DocIR::text("("), core_doc, DocIR::text(")")])
        } else {
            core_doc
        };
        Ok(prepend_comment_lines(leading, wrapped))
    }

    /// Formats the inner body of an [`ExprId`] bounded by `bounds` (`(start_byte, end_byte)`).
    ///
    /// # Arguments
    /// * `id` - Target [`ExprId`].
    /// * `bounds` - `(start_byte, end_byte)` of `id`.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_expr_core(&mut self, id: ExprId, bounds: (usize, usize)) -> OlangResult<DocIR> {
        let (start_b, end_b) = bounds;
        let node = self.arena.get(id)?;
        match &node.kind {
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.fmt_let_in_expr(*rec_flag, bindings, *body, start_b),
            Expr::LetLocalItem { item, body } => self.fmt_local_in_expr(item, *body, start_b),
            Expr::Match { scrutinee, arms } => {
                let scr = self.fmt_expr(*scrutinee, start_b, false)?;
                let arms_doc = self.fmt_match_arms(arms, start_b, end_b)?;
                Ok(DocIR::group(DocIR::concat(vec![
                    DocIR::text("match "),
                    scr,
                    DocIR::text(" with"),
                    arms_doc,
                ])))
            }
            Expr::Try { body, arms } => {
                let b_doc = self.fmt_expr(*body, start_b, false)?;
                let arms_doc = self.fmt_match_arms(arms, start_b, end_b)?;
                Ok(DocIR::group(DocIR::concat(vec![
                    DocIR::text("try "),
                    b_doc,
                    DocIR::text(" with"),
                    arms_doc,
                ])))
            }
            Expr::Function(fn_expr) => self.fmt_function_expr(fn_expr, (start_b, end_b)),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.fmt_if_expr(*cond, *then_br, *else_br, start_b),
            Expr::Sequence { first, second } => self.fmt_sequence_expr(*first, *second, start_b),
            Expr::Record { base, fields } => self.fmt_record_expr(*base, fields, (start_b, end_b)),
            Expr::Array { kind, elems } => self.fmt_array_expr(*kind, elems, (start_b, end_b)),
            Expr::Tuple(slots) => self.fmt_tuple_expr(slots, start_b),
            Expr::ImmediateObject(body) => self.fmt_object_body(body, (start_b, end_b)),
            Expr::Apply { func, args } => self.fmt_apply_expr(*func, args, start_b),
            Expr::Ident(_)
            | Expr::Constant(_)
            | Expr::LetOp { .. }
            | Expr::Construct { .. }
            | Expr::PolyVariant { .. }
            | Expr::Field { .. }
            | Expr::SetField { .. }
            | Expr::Index { .. }
            | Expr::AtomicLoc { .. }
            | Expr::While { .. }
            | Expr::For { .. }
            | Expr::Constraint { .. }
            | Expr::Coerce { .. }
            | Expr::SendMethod { .. }
            | Expr::NewInstance(_)
            | Expr::SetInstVar { .. }
            | Expr::CloneObject(_)
            | Expr::PackModule { .. }
            | Expr::Assert(_)
            | Expr::Lazy(_)
            | Expr::Extension { .. }
            | Expr::Attributed { .. } => {
                let inner_comments = self.take_comments_before(start_b, end_b);
                let leaf = DocIR::text(unparse_expr_fragment(self.arena, id, false)?);
                Ok(prepend_comment_lines(inner_comments, leaf))
            }
        }
    }

    /// Formats `let [rec] ... in body` into [`DocIR`].
    ///
    /// # Arguments
    /// * `rec_flag` - [`RecFlag`].
    /// * `bindings` - [`LetBinding`] slice.
    /// * `body` - Continuation [`ExprId`].
    /// * `start_b` - Start byte of the `let` expression.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_let_in_expr(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
        body: ExprId,
        start_b: usize,
    ) -> OlangResult<DocIR> {
        let kw = match rec_flag {
            RecFlag::NonRecursive => "let ",
            RecFlag::Recursive => "let rec ",
        };
        let b_doc = self.fmt_let_bindings(kw, bindings, start_b)?;
        let body_doc = self.fmt_expr(body, start_b, false)?;
        Ok(DocIR::group(DocIR::concat(vec![
            b_doc,
            DocIR::SpaceOrLine,
            DocIR::text("in"),
            DocIR::SpaceOrLine,
            body_doc,
        ])))
    }

    /// Formats OCaml 5.5 `let <item> in body` into [`DocIR`].
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `body` - Continuation [`ExprId`].
    /// * `start_b` - Start byte of the expression.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_local_in_expr(
        &mut self,
        item: &LocalDeclItem,
        body: ExprId,
        start_b: usize,
    ) -> OlangResult<DocIR> {
        let hdr = self.fmt_local_decl_header(item, start_b)?;
        let body_doc = self.fmt_expr(body, start_b, false)?;
        Ok(DocIR::group(DocIR::concat(vec![
            hdr,
            DocIR::SpaceOrLine,
            DocIR::text("in"),
            DocIR::SpaceOrLine,
            body_doc,
        ])))
    }

    /// Formats `function | ...` and `fun ... -> ...` into [`DocIR`].
    ///
    /// # Arguments
    /// * `fn_expr` - [`FunctionExpr`].
    /// * `bounds` - `(start_byte, end_byte)` of the function expression.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_function_expr(
        &mut self,
        fn_expr: &FunctionExpr,
        bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        match fn_expr {
            FunctionExpr::Cases(arms) => {
                let arms_doc = self.fmt_match_arms(arms, bounds.0, bounds.1)?;
                Ok(DocIR::group(DocIR::concat(vec![
                    DocIR::text("function"),
                    arms_doc,
                ])))
            }
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                let hdr = unparse_fun_header_fragment(self.arena, params, *ret_ty)?;
                let b_doc = self.fmt_expr(*body, bounds.0, false)?;
                Ok(DocIR::group(DocIR::concat(vec![
                    DocIR::text(format!("{hdr} ->")),
                    DocIR::indent(
                        self.config.indent_width,
                        DocIR::concat(vec![DocIR::SpaceOrLine, b_doc]),
                    ),
                ])))
            }
        }
    }

    /// Formats `first; second` expression sequences into [`DocIR`].
    ///
    /// # Arguments
    /// * `first` - Left [`ExprId`].
    /// * `second` - Right [`ExprId`].
    /// * `start_b` - Enclosing start byte offset.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_sequence_expr(
        &mut self,
        first: ExprId,
        second: ExprId,
        start_b: usize,
    ) -> OlangResult<DocIR> {
        let first_node = self.arena.get(first)?;
        let guard_first = expr_needs_seq_lhs_parens(&first_node.kind);
        let f_doc = self.fmt_expr(first, start_b, guard_first)?;
        let s_doc = self.fmt_expr(second, first_node.span.end().get(), false)?;
        Ok(DocIR::group(DocIR::concat(vec![
            f_doc,
            DocIR::text(";"),
            DocIR::SpaceOrLine,
            s_doc,
        ])))
    }

    /// Formats `if cond then e1 [else e2]` with dangling-`else` and `;` parenthesization safety.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - `then` branch [`ExprId`].
    /// * `else_br` - Optional `else` branch [`ExprId`].
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_if_expr(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let c_doc = self.fmt_expr(cond, min_byte, false)?;
        let then_kind = &self.arena.get(then_br)?.kind;
        let guard_then = expr_needs_semi_guard(then_kind)
            || (else_br.is_some() && matches!(then_kind, Expr::IfThenElse { else_br: None, .. }));
        let t_doc = self.fmt_expr(then_br, min_byte, guard_then)?;
        let mut parts = vec![
            DocIR::text("if "),
            c_doc,
            DocIR::SpaceOrLine,
            DocIR::text("then"),
            DocIR::indent(
                self.config.indent_width,
                DocIR::concat(vec![DocIR::SpaceOrLine, t_doc]),
            ),
        ];
        if let Some(eb) = else_br {
            let else_kind = &self.arena.get(eb)?.kind;
            let guard_else = expr_needs_semi_guard(else_kind);
            let e_doc = self.fmt_expr(eb, min_byte, guard_else)?;
            parts.push(DocIR::SpaceOrLine);
            parts.push(DocIR::text("else"));
            parts.push(DocIR::indent(
                self.config.indent_width,
                DocIR::concat(vec![DocIR::SpaceOrLine, e_doc]),
            ));
        }
        Ok(DocIR::group(DocIR::concat(parts)))
    }

    /// Formats `| pat [when guard] -> rhs` match arms with per-arm leading, interior, and trailing comments.
    ///
    /// # Arguments
    /// * `arms` - [`MatchArm`] slice.
    /// * `min_byte` - Enclosing lower byte bound.
    /// * `end_byte` - Enclosing upper byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_match_arms(
        &mut self,
        arms: &[MatchArm],
        min_byte: usize,
        end_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut parts = Vec::new();
        for (idx, arm) in arms.iter().enumerate() {
            let arm_lead = self.take_comments_before(min_byte, arm.span.start().get());
            let next_start = arms
                .get(idx.saturating_add(1))
                .map_or(end_byte, |na| na.span.start().get());
            let pat_txt = unparse_pat_fragment(self.arena, arm.pat, false)?;
            let guard_doc = if let Some(g) = arm.guard {
                let g_kind = &self.arena.get(g)?.kind;
                let g_doc = self.fmt_expr(
                    g,
                    arm.span.start().get(),
                    expr_contains_trailing_match(g_kind),
                )?;
                DocIR::concat(vec![DocIR::text(" when "), g_doc])
            } else {
                DocIR::Empty
            };
            let rhs_doc = match arm.rhs {
                MatchRhs::RefutationDot => DocIR::text("."),
                MatchRhs::Expr(rhs_e) => {
                    let rhs_kind = &self.arena.get(rhs_e)?.kind;
                    let guard_rhs = expr_contains_trailing_match_in_arena(self.arena, rhs_kind);
                    self.fmt_expr(rhs_e, arm.span.start().get(), guard_rhs)?
                }
            };
            let trailing = self.take_same_line_trailing_doc(arm.span.end().get(), next_start);
            let single_arm = DocIR::group(DocIR::concat(vec![
                DocIR::text(format!("| {pat_txt}")),
                guard_doc,
                DocIR::text(" ->"),
                DocIR::indent(
                    self.config.indent_width,
                    DocIR::concat(vec![DocIR::SpaceOrLine, rhs_doc, trailing]),
                ),
            ]));
            parts.push(DocIR::SpaceOrLine);
            parts.push(prepend_comment_lines(arm_lead, single_arm));
        }
        Ok(DocIR::concat(parts))
    }

    /// Formats `{ [base with] f1 = e1; f2 = e2 }` record expressions with per-field comments.
    ///
    /// # Arguments
    /// * `base` - Optional functional-update base [`ExprId`].
    /// * `fields` - [`RecordExprField`] slice.
    /// * `bounds` - `(start_byte, end_byte)` of `{ ... }`.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[RecordExprField],
        bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        let mut inner = Vec::new();
        if let Some(b) = base {
            let b_kind = &self.arena.get(b)?.kind;
            inner.push(self.fmt_expr(b, bounds.0, expr_needs_semi_guard(b_kind))?);
            inner.push(DocIR::text(" with"));
            inner.push(DocIR::SpaceOrLine);
        }
        for (idx, rf) in fields.iter().enumerate() {
            if idx > 0 {
                inner.push(DocIR::SpaceOrLine);
            }
            let f_name = format_qual_lower(&rf.field);
            let semi = if idx.saturating_add(1) < fields.len() {
                ";"
            } else {
                ""
            };
            if let Some(val_id) = rf.value {
                let val_node = self.arena.get(val_id)?;
                let f_lead = self.take_comments_before(bounds.0, val_node.span.start().get());
                let next_start = fields
                    .get(idx.saturating_add(1))
                    .and_then(|nf| nf.value)
                    .and_then(|nid| self.arena.get(nid).ok())
                    .map_or(bounds.1, |n| n.span.start().get());
                let val_doc = self.fmt_expr(
                    val_id,
                    val_node.span.start().get(),
                    expr_needs_semi_guard(&val_node.kind),
                )?;
                let trailing =
                    self.take_same_line_trailing_doc(val_node.span.end().get(), next_start);
                inner.push(prepend_comment_lines(
                    f_lead,
                    DocIR::concat(vec![
                        DocIR::text(format!("{f_name} = ")),
                        val_doc,
                        DocIR::text(semi),
                        trailing,
                    ]),
                ));
            } else {
                inner.push(DocIR::text(format!("{f_name}{semi}")));
            }
        }
        let dangling = self.take_comments_before(bounds.0, bounds.1);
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

    /// Formats `[| e1; e2 |]` and `[|: e1; e2 :|]` array literals with dangling empty-array comment support.
    ///
    /// # Arguments
    /// * `kind` - [`ArrayKind`].
    /// * `elems` - Element [`ExprId`] slice.
    /// * `bounds` - `(start_byte, end_byte)` of the array literal.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_array_expr(
        &mut self,
        kind: ArrayKind,
        elems: &[ExprId],
        bounds: (usize, usize),
    ) -> OlangResult<DocIR> {
        let (open_d, close_d, empty_d) = match kind {
            ArrayKind::MutableOrInferred => ("[|", "|]", "[||]"),
            ArrayKind::ImmutableIarray => ("[|:", ":|]", "[|::|]"),
        };
        let mut inner = Vec::new();
        for (idx, &eid) in elems.iter().enumerate() {
            if idx > 0 {
                inner.push(DocIR::SpaceOrLine);
            }
            let enode = self.arena.get(eid)?;
            let semi = if idx.saturating_add(1) < elems.len() {
                ";"
            } else {
                ""
            };
            let edoc = self.fmt_expr(eid, bounds.0, expr_needs_semi_guard(&enode.kind))?;
            inner.push(DocIR::concat(vec![edoc, DocIR::text(semi)]));
        }
        let dangling = self.take_comments_before(bounds.0, bounds.1);
        for c in dangling {
            if !inner.is_empty() {
                inner.push(DocIR::HardLine);
            }
            inner.push(DocIR::text(c));
        }
        if inner.is_empty() {
            return Ok(DocIR::text(empty_d));
        }
        Ok(DocIR::group(DocIR::concat(vec![
            DocIR::text(open_d),
            DocIR::indent(
                self.config.indent_width,
                DocIR::concat(vec![DocIR::SpaceOrLine, DocIR::concat(inner)]),
            ),
            DocIR::SpaceOrLine,
            DocIR::text(close_d),
        ])))
    }

    /// Formats `(e1, ~lbl:e2, ...)` tuple expressions using width-aware [`DocIR::Group`] wrapping.
    ///
    /// # Arguments
    /// * `slots` - Tuple slot slice.
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_tuple_expr(
        &mut self,
        slots: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let mut inner = Vec::new();
        for (idx, (lbl, eid)) in slots.iter().enumerate() {
            if idx > 0 {
                inner.push(DocIR::text(","));
                inner.push(DocIR::SpaceOrLine);
            }
            let prefix = lbl
                .as_ref()
                .map_or_else(String::new, |l| format!("~{}:", l.as_str()));
            let sub_doc = self.fmt_expr(*eid, min_byte, true)?;
            inner.push(DocIR::concat(vec![DocIR::text(prefix), sub_doc]));
        }
        Ok(DocIR::group(DocIR::concat(vec![
            DocIR::text("("),
            DocIR::indent(self.config.indent_width, DocIR::concat(inner)),
            DocIR::text(")"),
        ])))
    }

    /// Formats `object ... end` immediate objects with per-field and dangling-comment preservation.
    ///
    /// # Arguments
    /// * `body` - [`ObjectBody`].
    /// * `bounds` - `(start_byte, end_byte)` of `object ... end`.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_object_body(&mut self, body: &ObjectBody, bounds: (usize, usize)) -> OlangResult<DocIR> {
        let self_hdr = if let Some(sp) = body.self_pat {
            let p_txt = unparse_pat_fragment(self.arena, sp, false)?;
            if matches!(
                self.arena.get(sp)?.kind,
                crate::ast::Pattern::Constraint { .. }
            ) {
                format!("object {p_txt}")
            } else {
                format!("object ({p_txt})")
            }
        } else {
            String::from("object")
        };
        let mut inner = Vec::new();
        for (idx, cf) in body.fields.iter().enumerate() {
            if idx > 0 {
                inner.push(DocIR::HardLine);
            }
            inner.push(DocIR::text(unparse_class_field_fragment(self.arena, cf)?));
        }
        let dangling = self.take_comments_before(bounds.0, bounds.1);
        for c in dangling {
            if !inner.is_empty() {
                inner.push(DocIR::HardLine);
            }
            inner.push(DocIR::text(c));
        }
        if inner.is_empty() {
            Ok(DocIR::text(format!("{self_hdr} end")))
        } else {
            Ok(DocIR::concat(vec![
                DocIR::text(self_hdr),
                DocIR::indent(
                    self.config.indent_width,
                    DocIR::concat(vec![DocIR::HardLine, DocIR::concat(inner)]),
                ),
                DocIR::HardLine,
                DocIR::text("end"),
            ]))
        }
    }

    /// Formats `func arg1 arg2 ...` applications with width-aware [`DocIR::Group`] line breaking.
    ///
    /// # Arguments
    /// * `func` - Callee [`ExprId`].
    /// * `args` - [`CallArg`] slice.
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_apply_expr(
        &mut self,
        func: ExprId,
        args: &[CallArg],
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        let f_doc = self.fmt_expr(func, min_byte, true)?;
        let mut arg_docs = Vec::with_capacity(args.len().saturating_mul(2));
        for arg in args {
            arg_docs.push(DocIR::SpaceOrLine);
            let lbl_prefix = match &arg.label {
                ParamLabel::Nolabel => String::new(),
                ParamLabel::Labeled(l) => format!("~{}:", l.as_str()),
                ParamLabel::Optional(l) => format!("?{}:", l.as_str()),
            };
            let a_doc = self.fmt_expr(arg.expr, min_byte, true)?;
            arg_docs.push(DocIR::concat(vec![DocIR::text(lbl_prefix), a_doc]));
        }
        Ok(DocIR::group(DocIR::concat(vec![
            f_doc,
            DocIR::indent(self.config.indent_width, DocIR::concat(arg_docs)),
        ])))
    }

    /// Formats an OCaml 5.5 [`LocalDeclItem`] header before `in`.
    ///
    /// # Arguments
    /// * `item` - [`LocalDeclItem`].
    /// * `min_byte` - Enclosing lower byte bound.
    ///
    /// # Returns
    /// Formatted [`DocIR`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena IDs.
    fn fmt_local_decl_header(
        &mut self,
        item: &LocalDeclItem,
        min_byte: usize,
    ) -> OlangResult<DocIR> {
        match item {
            LocalDeclItem::Module(mb) => self.fmt_module_binding("let module ", mb, min_byte),
            LocalDeclItem::Open {
                override_flag,
                expr,
            } => {
                let kw = match override_flag {
                    OverrideFlag::Fresh => "let open ",
                    OverrideFlag::Override => "let open! ",
                };
                Ok(DocIR::concat(vec![
                    DocIR::text(kw),
                    self.fmt_mod_expr(*expr, min_byte)?,
                ]))
            }
            LocalDeclItem::Type { .. }
            | LocalDeclItem::ModuleType { .. }
            | LocalDeclItem::Class(_)
            | LocalDeclItem::ClassType(_)
            | LocalDeclItem::Exception(_) => {
                let mut tmp = self.arena.clone();
                let unit_span = SourceSpan::from_ordered(ByteOffset::new(min_byte), 0);
                let u_id = tmp.alloc(Expr::Constant(Constant::Unit), unit_span);
                let let_id = tmp.alloc(
                    Expr::LetLocalItem {
                        item: Box::new(item.clone()),
                        body: u_id,
                    },
                    unit_span,
                );
                let full = unparse_expr_fragment(&tmp, let_id, false)?;
                Ok(DocIR::text(
                    full.strip_suffix(" in ()").unwrap_or(&full).to_owned(),
                ))
            }
        }
    }
}

/// Prepends `comments` (each terminated by [`DocIR::HardLine`]) onto `doc`.
///
/// # Arguments
/// * `comments` - Ordered comment strings.
/// * `doc` - Target [`DocIR`].
///
/// # Returns
/// Combined [`DocIR`].
fn prepend_comment_lines(comments: Vec<String>, doc: DocIR) -> DocIR {
    if comments.is_empty() {
        return doc;
    }
    let mut parts = Vec::with_capacity(comments.len().saturating_mul(2).saturating_add(1));
    for c in comments {
        parts.push(DocIR::text(c));
        parts.push(DocIR::HardLine);
    }
    parts.push(doc);
    DocIR::concat(parts)
}

/// Returns the surface identifier slice of a [`ModTypeName`].
///
/// # Arguments
/// * `name` - [`ModTypeName`].
///
/// # Returns
/// Borrowed `&str`.
fn mod_type_name_str(name: &ModTypeName) -> &str {
    match name {
        ModTypeName::Upper(u) => u.as_str(),
        ModTypeName::Lower(l) => l.as_str(),
    }
}

/// Formats a `QualIdent<LowerIdent>` as `M.N.x` or `x`.
///
/// # Arguments
/// * `q` - Qualified lowercase identifier.
///
/// # Returns
/// Formatted path string.
fn format_qual_lower(q: &crate::ast::QualIdent<olang_types::compiler::LowerIdent>) -> String {
    q.module_path.as_ref().map_or_else(
        || q.name.as_str().to_owned(),
        |mp| format!("{}.{}", format_mod_path(mp), q.name.as_str()),
    )
}

/// Formats a [`crate::ast::ModPath`] recursively.
///
/// # Arguments
/// * `mp` - [`crate::ast::ModPath`].
///
/// # Returns
/// Formatted module path string.
fn format_mod_path(mp: &crate::ast::ModPath) -> String {
    match mp {
        crate::ast::ModPath::Ident(u) => u.as_str().to_owned(),
        crate::ast::ModPath::Dot(base, sub) => {
            format!("{}.{}", format_mod_path(base), sub.as_str())
        }
        crate::ast::ModPath::Apply(f, a) => {
            format!("{}({})", format_mod_path(f), format_mod_path(a))
        }
    }
}

/// Reports whether `kind` swallows a following `;` if unparenthesized inside `;`-separated containers.
///
/// # Arguments
/// * `kind` - [`Expr`] variant.
///
/// # Returns
/// `true` if `kind` ends with an open expression tail (`Sequence`, `Let`, `Fun`, `Match`, `Try`).
const fn expr_needs_semi_guard(kind: &Expr) -> bool {
    matches!(
        kind,
        Expr::Sequence { .. }
            | Expr::Let { .. }
            | Expr::LetOp { .. }
            | Expr::LetLocalItem { .. }
            | Expr::Function(_)
            | Expr::Match { .. }
            | Expr::Try { .. }
    )
}

/// Reports whether `kind` requires `(...)` on the LHS of `first; second`.
///
/// # Arguments
/// * `kind` - [`Expr`] variant.
///
/// # Returns
/// `true` if `kind` would swallow `; second`.
const fn expr_needs_seq_lhs_parens(kind: &Expr) -> bool {
    expr_needs_semi_guard(kind) || matches!(kind, Expr::IfThenElse { .. })
}

/// Reports whether `kind` is directly a `match`, `try`, or `function` case list.
///
/// # Arguments
/// * `kind` - [`Expr`] variant.
///
/// # Returns
/// `true` if `|` would attach to `kind`.
const fn expr_contains_trailing_match(kind: &Expr) -> bool {
    matches!(
        kind,
        Expr::Match { .. } | Expr::Try { .. } | Expr::Function(FunctionExpr::Cases(_))
    )
}

/// Recursively checks whether `kind`'s rightmost open tail ends in an unparenthesized `match`/`try`/`function`.
///
/// # Arguments
/// * `arena` - Shared [`AstArena`].
/// * `kind` - [`Expr`] variant.
///
/// # Returns
/// `true` if a following `| arm` in an outer `match` would attach to an inner `match`/`try`/`function`.
fn expr_contains_trailing_match_in_arena(arena: &AstArena, kind: &Expr) -> bool {
    if expr_contains_trailing_match(kind) {
        return true;
    }
    let tail_id = match kind {
        Expr::Let { body, .. }
        | Expr::LetOp { body, .. }
        | Expr::LetLocalItem { body, .. }
        | Expr::Function(FunctionExpr::Fun { body, .. })
        | Expr::Sequence { second: body, .. } => Some(*body),
        Expr::IfThenElse {
            then_br, else_br, ..
        } => Some(else_br.unwrap_or(*then_br)),
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Function(FunctionExpr::Cases(_))
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Tuple(_)
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => None,
    };
    tail_id
        .and_then(|tid| arena.get(tid).ok())
        .is_some_and(|n| expr_contains_trailing_match_in_arena(arena, &n.kind))
}

/// Finalizes a rendered document string with optional leading `#!` shebang and trailing `\n`.
///
/// # Arguments
/// * `shebang` - Optional `#!...` interpreter line.
/// * `body` - Rendered [`DocIR`] output.
///
/// # Returns
/// Complete formatted file text.
fn finalize_formatted_buffer(shebang: Option<&str>, body: &str) -> String {
    let mut out = String::new();
    if let Some(sb) = shebang {
        out.push_str(sb);
        out.push('\n');
    }
    if !body.is_empty() {
        out.push_str(body);
        out.push('\n');
    }
    out
}

/// Formats a pre-parsed `.ml` [`ImplementationUnit`] using default [`FormatStyleConfig`].
///
/// # Arguments
/// * `shebang` - Optional `#!...` shebang line.
/// * `unit` - Parsed `.ml` [`ImplementationUnit`].
/// * `comments` - Ordered [`Comment`]s captured from the preprocessed buffer.
/// * `source_map` - [`SourceMap`] for physical line alignment.
///
/// # Returns
/// Width-aware comment-preserving OCaml `.ml` text without spurious `;;`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `unit` contains an invalid arena handle.
pub fn format_implementation_with_comments(
    shebang: Option<&str>,
    unit: &ImplementationUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<String> {
    let cfg = FormatStyleConfig::default();
    let mut builder = FormatBuilder::new(&unit.arena, source_map, None, &cfg, comments);
    let doc = builder.fmt_struct_item_list(&unit.items, (0, usize::MAX))?;
    let rendered = render_doc_ir(&doc, &cfg);
    Ok(finalize_formatted_buffer(shebang, &rendered))
}

/// Formats a pre-parsed `.mli` [`InterfaceUnit`] using default [`FormatStyleConfig`].
///
/// # Arguments
/// * `shebang` - Optional `#!...` shebang line.
/// * `unit` - Parsed `.mli` [`InterfaceUnit`].
/// * `comments` - Ordered [`Comment`]s captured from the preprocessed buffer.
/// * `source_map` - [`SourceMap`] for physical line alignment.
///
/// # Returns
/// Width-aware comment-preserving OCaml `.mli` text with zero `;;`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `unit` contains an invalid arena handle.
pub fn format_interface_with_comments(
    shebang: Option<&str>,
    unit: &InterfaceUnit,
    comments: &[Comment],
    source_map: &SourceMap,
) -> OlangResult<String> {
    let cfg = FormatStyleConfig::default();
    let mut builder = FormatBuilder::new(&unit.arena, source_map, None, &cfg, comments);
    let doc = builder.fmt_sig_item_list(&unit.items, (0, usize::MAX))?;
    let rendered = render_doc_ir(&doc, &cfg);
    Ok(finalize_formatted_buffer(shebang, &rendered))
}

/// Formats an OCaml 5.5.2 `.ml` or `.mli` source buffer under an explicit [`FormatStyleConfig`].
///
/// Preserves `#!` shebangs, interior `(* ... *)` / `(** ... *)` comments attached to their
/// innermost enclosing AST node, and `[@@@ocamlformat "disable"]` verbatim spans.
///
/// # Arguments
/// * `path` - Source `.ml` or `.mli` file path.
/// * `source` - Raw UTF-8 OCaml source text.
/// * `config` - [`FormatStyleConfig`] controlling `margin`, `indent_width`, and docstring normalization.
///
/// # Returns
/// Idempotently formatted OCaml source string.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on preprocessing, lexical, or syntax errors.
pub fn format_ocaml_source_with_config(
    path: &Path,
    source: &str,
    config: &FormatStyleConfig,
) -> OlangResult<String> {
    let shebang = extract_leading_shebang(source);
    let prep = preprocess_source(path, source, &PreprocessConfig::default(), None)?;
    let (tokens, comments, source_map) = tokenize_with_comments(path, source)?;
    if is_interface_path(path) {
        let (unit, resolved_sm) = parse_interface_tokens(tokens, source_map)?;
        let mut builder = FormatBuilder::new(
            &unit.arena,
            &resolved_sm,
            Some(&prep.text),
            config,
            &comments,
        );
        let doc = builder.fmt_sig_item_list(&unit.items, (0, usize::MAX))?;
        let rendered = render_doc_ir(&doc, config);
        Ok(finalize_formatted_buffer(shebang, &rendered))
    } else {
        let (unit, resolved_sm) = parse_implementation_tokens(tokens, source_map)?;
        let mut builder = FormatBuilder::new(
            &unit.arena,
            &resolved_sm,
            Some(&prep.text),
            config,
            &comments,
        );
        let doc = builder.fmt_struct_item_list(&unit.items, (0, usize::MAX))?;
        let rendered = render_doc_ir(&doc, config);
        Ok(finalize_formatted_buffer(shebang, &rendered))
    }
}

/// Formats an OCaml 5.5.2 `.ml` or `.mli` source buffer using [`FormatStyleConfig::default`].
///
/// Dispatches `.mli` paths through interface parsing and all other paths through implementation
/// parsing, guaranteeing idempotence:
/// `format_ocaml_source_preserving_comments(p, &formatted)? == formatted`.
///
/// # Arguments
/// * `path` - Source `.ml` or `.mli` file path.
/// * `source` - Raw UTF-8 OCaml source text.
///
/// # Returns
/// Canonically formatted OCaml text with all shebangs and interior comments preserved.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on preprocessing, lexical, or syntax errors.
pub fn format_ocaml_source_preserving_comments(path: &Path, source: &str) -> OlangResult<String> {
    format_ocaml_source_with_config(path, source, &FormatStyleConfig::default())
}
