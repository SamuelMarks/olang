// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.0-5.5 standard feature gates, scoped warning/alert filters, and attribute payload extractors.

use super::{SemaDiagnostic, TypeChecker};
use crate::resolve::DisambiguationOutcome;
use crate::resolve::Namespace;
use crate::resolve::value_name_key;
use crate::types::ExtractedDocstring;
use crate::types::ModuleSigBody;
use crate::types::PolyTagSpec;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::AlertDisposition;
use olang_error::warnings::AlertName;
use olang_error::warnings::OcamlWarningNumber;
use olang_error::warnings::WarningDisposition;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::StructItem;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::compiler::TypeVarId;
use olang_types::modes::DiagnosticKind;
use olang_types::span::SourceSpan;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Verifies that [`Self::standard`] enables a language feature introduced in `required`.
    ///
    /// # Arguments
    /// * `required` - Minimum [`olang_types::OcamlStandard`] supporting `feature`.
    /// * `feature` - Human-readable description of the gated construct.
    /// * `span` - Offending [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::UnsupportedOcamlStandard`] when `!self.standard.supports(required)`.
    pub fn require_standard(
        &self,
        required: olang_types::OcamlStandard,
        feature: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if !self.standard.supports(required) {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::UnsupportedOcamlStandard {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                feature: feature.to_owned(),
                required_standard: required.as_token(),
                active_standard: self.standard.as_token(),
            });
        }
        Ok(())
    }

    /// Enforces OCaml 5.5 era gating on `(module M : S)` function parameters when `S` is a
    /// non-package module type (`sig ... end` or functor) or when abstract types of `S` escape
    /// into `codomain`.
    ///
    /// # Arguments
    /// * `sig_ty` - Surface [`olang_types::compiler::ModTypeId`] annotation on the module parameter.
    /// * `sid` - Elaborated [`crate::types::SigId`] of `sig_ty`.
    /// * `codomain` - Optional arrow codomain [`TypeId`] checked for dependent abstract stamps.
    /// * `span` - Parameter or function [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::UnsupportedOcamlStandard`] when OCaml 5.5 modular explicits are used under `< V5_5`.
    pub(super) fn check_module_param_era(
        &self,
        sig_ty: olang_types::compiler::ModTypeId,
        sid: crate::types::SigId,
        codomain: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if self.standard.supports(olang_types::OcamlStandard::V5_5) {
            return Ok(());
        }
        let is_inline_mod_type = self.ast.get(sig_ty).is_ok_and(|mt_node| {
            !matches!(
                mt_node.kind,
                olang_syntax::ast::ModType::Path(_) | olang_syntax::ast::ModType::With { .. }
            )
        });
        let requires_55 = is_inline_mod_type
            || self.arena.get_sig(sid).is_ok_and(|sem| match sem {
                SemSig::Functor { .. } => true,
                SemSig::Structure(body) => codomain.is_some_and(|cod| {
                    let mut referenced = BTreeSet::new();
                    crate::cmi::collect_ty_referenced_stamps(
                        self.arena,
                        cod,
                        &mut BTreeSet::new(),
                        &mut BTreeSet::new(),
                        &mut referenced,
                    );
                    body.types.values().any(|st| {
                        referenced.contains(st)
                            && self
                                .arena
                                .get_type_decl(*st)
                                .is_some_and(|d| matches!(d.kind, SemTypeKind::Abstract))
                    })
                }),
            });
        if requires_55 {
            return self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "modular explicits",
                span,
            );
        }
        Ok(())
    }

    /// Emits a numbered OCaml semantic warning according to `self.warning_filters`.
    ///
    /// # Arguments
    /// * `span` - Offending [`SourceSpan`].
    /// * `code` - [`OcamlWarningNumber`] code.
    /// * `detail` - Human-readable warning message.
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if `code` is configured as [`WarningDisposition::FatalError`].
    pub fn emit_warning(
        &mut self,
        span: SourceSpan,
        code: OcamlWarningNumber,
        detail: impl Into<String>,
    ) -> OlangResult<()> {
        let loc = self.source_map.resolve_offset(span.start());
        let msg = detail.into();
        match self.warning_filters.disposition(code) {
            WarningDisposition::Suppressed => Ok(()),
            WarningDisposition::EmitWarning => {
                self.warnings.push(SemaDiagnostic::warning_with_code(
                    loc.file,
                    loc.line.get(),
                    loc.column.get(),
                    code,
                    msg,
                ));
                Ok(())
            }
            WarningDisposition::FatalError => Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("warning {} promoted to fatal error: {msg}", code.code()),
            }),
        }
    }

    /// Emits an OCaml `[@@deprecated]` (`W3`) or `[@@alert <name> "<msg>"]` diagnostic gated by
    /// `self.alert_filters` and `self.warning_filters`.
    ///
    /// # Arguments
    /// * `span` - Reference [`SourceSpan`].
    /// * `alert_category` - Alert category name (`"deprecated"`, `"unsafe"`, etc.).
    /// * `item_label` - Human-readable referenced item description.
    /// * `message` - Optional custom message attached to the alert attribute.
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if the alert or `W3` is configured as fatal.
    pub fn emit_alert(
        &mut self,
        span: SourceSpan,
        alert_category: &str,
        item_label: &str,
        message: &str,
    ) -> OlangResult<()> {
        let detail = if message.is_empty() {
            format!("alert {alert_category}: {item_label}")
        } else {
            format!("alert {alert_category}: {item_label}\n{message}")
        };
        if let Ok(aname) = AlertName::new(alert_category) {
            match self.alert_filters.disposition(&aname) {
                AlertDisposition::Suppressed => return Ok(()),
                AlertDisposition::FatalError => {
                    let loc = self.source_map.resolve_offset(span.start());
                    return Err(OlangError::PatternCheck {
                        file: loc.file,
                        line: loc.line.get(),
                        column: loc.column.get(),
                        reason: format!("alert {alert_category} promoted to fatal error: {detail}"),
                    });
                }
                AlertDisposition::EmitAlert => {}
            }
        }
        if alert_category == "deprecated" {
            let dep_msg = if message.is_empty() {
                format!("deprecated: {item_label}")
            } else {
                format!("deprecated: {item_label} — {message}")
            };
            return self.emit_warning(span, OcamlWarningNumber::DEPRECATED, dep_msg);
        }
        let loc = self.source_map.resolve_offset(span.start());
        self.warnings.push(SemaDiagnostic {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            kind: DiagnosticKind::Warning,
            message: format!("[alert {alert_category}] {detail}"),
        });
        Ok(())
    }

    /// Checks and emits any `[@@deprecated]` / `[@@alert]` annotations attached to `(ns, module_path, name)`.
    ///
    /// # Arguments
    /// * `ns` - Target [`Namespace`].
    /// * `module_path` - Optional qualifying [`ModPath`].
    /// * `name` - Unqualified identifier string.
    /// * `span` - Reference [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if a triggered alert is promoted to a fatal error.
    pub fn check_and_emit_item_alerts(
        &mut self,
        ns: Namespace,
        module_path: Option<&ModPath>,
        name: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let alerts = self.env.lookup_item_alerts(
            self.arena,
            (ns, module_path, name),
            self.source_map,
            span,
            self.symbols,
        );
        if alerts.is_empty() {
            return Ok(());
        }
        let label = module_path.map_or_else(
            || name.to_owned(),
            |mp| format!("{}.{name}", crate::resolve::format_mod_path(mp)),
        );
        for (cat, msg) in alerts {
            self.emit_alert(span, &cat, &label, &msg)?;
        }
        Ok(())
    }

    /// Emits `W40` (`name-out-of-scope`), `W41` (`ambiguous-name`), or `W42` (`disambiguated-name`)
    /// based on a constructor or record-field [`DisambiguationOutcome`].
    ///
    /// # Arguments
    /// * `outcome` - [`DisambiguationOutcome`] produced by [`crate::resolve::LexicalEnv`].
    /// * `kind_noun` - `"constructor"` or `"field"`.
    /// * `name` - Resolved identifier text.
    /// * `owner_name` - Owning type display name.
    /// * `span` - Reference [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the triggered disambiguation warning is promoted to fatal.
    pub fn emit_disambiguation_warning(
        &mut self,
        outcome: DisambiguationOutcome,
        kind_noun: &str,
        name: &str,
        owner_name: &str,
        span: SourceSpan,
    ) -> OlangResult<()> {
        match outcome {
            DisambiguationOutcome::Direct => Ok(()),
            DisambiguationOutcome::OutOfScope => self.emit_warning(
                span,
                OcamlWarningNumber::NAME_OUT_OF_SCOPE,
                format!(
                    "{name} was selected from type {owner_name}. It is not visible in the current scope."
                ),
            ),
            DisambiguationOutcome::Ambiguous => self.emit_warning(
                span,
                OcamlWarningNumber::AMBIGUOUS_NAME,
                format!("{kind_noun} {name} belongs to several types in scope"),
            ),
            DisambiguationOutcome::Disambiguated => self.emit_warning(
                span,
                OcamlWarningNumber::DISAMBIGUATED_NAME,
                format!(
                    "this use of {kind_noun} {name} relies on type-directed disambiguation (selected from {owner_name})"
                ),
            ),
        }
    }

    /// Opens `body` into `self.env` while tracking `W33`/`W66` unused opens and emitting `W44`/`W45`
    /// open-shadowing warnings on non-`open!` statements.
    ///
    /// # Arguments
    /// * `body` - Opened [`ModuleSigBody`].
    /// * `module_name` - Display name of the opened module.
    /// * `override_flag` - `Fresh` (`open`) vs `Override` (`open!`).
    /// * `span` - [`SourceSpan`] of the `open` statement.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W44` or `W45` is promoted to fatal.
    pub fn open_sig_body_with_warnings(
        &mut self,
        body: &ModuleSigBody,
        module_name: &str,
        override_flag: OverrideFlag,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let (shadowed_idents, shadowed_labels_ctors) =
            self.env
                .open_sig_body_tracked(body, module_name, override_flag, span);
        if override_flag == OverrideFlag::Fresh {
            for desc in shadowed_idents {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::OPEN_SHADOW_IDENTIFIER,
                    format!("this open statement shadows the {desc}"),
                )?;
            }
            for desc in shadowed_labels_ctors {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::OPEN_SHADOW_LABEL_CONSTRUCTOR,
                    format!("this open statement shadows the {desc}"),
                )?;
            }
        }
        Ok(())
    }

    /// Emits `W33` (`unused-open`) and `W66` (`unused-open-bang`) for all unused `open` statements
    /// in the innermost [`crate::resolve::LexicalEnv`] scope frame before popping it.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W33` or `W66` is promoted to fatal.
    pub fn emit_unused_opens_in_top_scope(&mut self) -> OlangResult<()> {
        for unused in self.env.take_unused_opens_in_top_scope() {
            match unused.override_flag {
                OverrideFlag::Fresh => self.emit_warning(
                    unused.span,
                    OcamlWarningNumber::UNUSED_OPEN,
                    format!("unused open {}.", unused.module_name),
                )?,
                OverrideFlag::Override => self.emit_warning(
                    unused.span,
                    OcamlWarningNumber::UNUSED_OPEN_BANG,
                    format!("unused open! {}.", unused.module_name),
                )?,
            }
        }
        Ok(())
    }

    /// Extracts `[@@deprecated ...]` and `[@@alert <cat> "<msg>"]` pairs from `attrs`, plus any
    /// `(** ... *)` `ocaml.doc` / `ocaml.text` docstrings into `self.docstrings`.
    ///
    /// # Arguments
    /// * `attrs` - Surface [`Attribute`] slice.
    /// * `item_name` - Optional item identifier for docstring attachment.
    /// * `fallback_span` - Item [`SourceSpan`].
    ///
    /// # Returns
    /// Extracted `(alert_category, message)` list.
    pub fn collect_item_alerts_and_docs(
        &mut self,
        attrs: &[Attribute],
        item_name: Option<&str>,
        fallback_span: SourceSpan,
    ) -> Vec<(String, String)> {
        let mut alerts = Vec::new();
        for attr in attrs {
            let raw = attr.name.as_str();
            if matches!(raw, "deprecated" | "ocaml.deprecated") {
                let msg = extract_attr_string_payload(self.ast, &attr.payload).unwrap_or_default();
                alerts.push((String::from("deprecated"), msg));
            } else if matches!(raw, "alert" | "ocaml.alert") {
                if let Some((cat, msg)) = extract_alert_attr_payload(self.ast, &attr.payload) {
                    alerts.push((cat, msg));
                }
            } else if matches!(raw, "ocaml.doc" | "doc" | "ocaml.text")
                && let Some(doc_body) = extract_attr_string_payload(self.ast, &attr.payload)
            {
                self.docstrings.push(ExtractedDocstring {
                    span: fallback_span,
                    item_name: item_name.map(str::to_owned),
                    body: doc_body,
                });
            }
        }
        alerts
    }

    /// Validates built-in compiler attributes on `attrs`, emitting `W54` (`duplicated-attribute`)
    /// on duplicate built-ins and `W53` (`misplaced-attribute`) on built-in attributes outside `allowed_builtins`.
    ///
    /// Unknown user/PPX attributes (`[@my_ppx]`, `[@attr]`) are ignored without warning.
    ///
    /// # Arguments
    /// * `attrs` - Surface [`Attribute`] slice.
    /// * `allowed_builtins` - Base built-in attribute names valid in this context (`"unboxed"`, `"inline"`, etc.).
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W53` or `W54` is promoted to fatal.
    pub fn validate_builtin_attributes(
        &mut self,
        attrs: &[Attribute],
        allowed_builtins: &[&str],
    ) -> OlangResult<()> {
        const KNOWN_BUILTINS: &[&str] = &[
            "unboxed",
            "untagged",
            "noalloc",
            "immediate",
            "immediate64",
            "tailcall",
            "tail_mod_cons",
            "atomic",
            "inline",
            "inlined",
            "specialise",
            "specialised",
            "local",
            "poll",
            "cold",
        ];
        let mut seen = BTreeSet::new();
        for attr in attrs {
            let raw = attr.name.as_str();
            if matches!(
                raw,
                "warning"
                    | "ocaml.warning"
                    | "w"
                    | "warnerror"
                    | "ocaml.warnerror"
                    | "warn_error"
                    | "ocaml.warn_error"
                    | "alert"
                    | "ocaml.alert"
                    | "deprecated"
                    | "ocaml.deprecated"
                    | "doc"
                    | "ocaml.doc"
                    | "ocaml.text"
            ) {
                continue;
            }
            let base = raw.strip_prefix("ocaml.").unwrap_or(raw);
            if !KNOWN_BUILTINS.contains(&base) {
                continue;
            }
            if !seen.insert(base) {
                self.emit_warning(
                    attr.span,
                    OcamlWarningNumber::DUPLICATED_ATTRIBUTE,
                    format!("the '{raw}' attribute is used more than once on this item"),
                )?;
            }
            if !allowed_builtins.contains(&base) {
                self.emit_warning(
                    attr.span,
                    OcamlWarningNumber::MISPLACED_ATTRIBUTE,
                    format!("the '{raw}' attribute cannot appear in this context"),
                )?;
            }
        }
        Ok(())
    }

    /// Runs `op` under any scoped `[@warning "..."]`, `[@warnerror "..."]`, or `[@alert "..."]`
    /// modifiers present in `attrs`, restoring the outer filter state afterward.
    ///
    /// # Arguments
    /// * `attrs` - Scoped [`Attribute`] slice.
    /// * `op` - Closure executed under the modified warning/alert filters.
    ///
    /// # Returns
    /// Result returned by `op`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a filter string is malformed or `op` fails.
    pub fn with_scoped_warning_attrs<R, F>(&mut self, attrs: &[Attribute], op: F) -> OlangResult<R>
    where
        F: FnOnce(&mut Self) -> OlangResult<R>,
    {
        let saved_w = self.warning_filters;
        let saved_a = self.alert_filters.clone();
        let res = self
            .apply_scoped_warning_attrs(attrs)
            .and_then(|()| op(self));
        self.warning_filters = saved_w;
        self.alert_filters = saved_a;
        res
    }

    /// Applies scoped `[@warning "..."]`, `[@warnerror "..."]`, and `[@alert "..."]` attributes in `attrs`.
    ///
    /// # Arguments
    /// * `attrs` - Scoped [`Attribute`] slice to apply onto active warning and alert filter sets.
    ///
    /// # Errors
    /// Returns [`OlangError`] if any warning, warn-error, or alert specification string is invalid.
    pub(super) fn apply_scoped_warning_attrs(&mut self, attrs: &[Attribute]) -> OlangResult<()> {
        for attr in attrs {
            let aname = attr.name.as_str();
            if matches!(aname, "warning" | "ocaml.warning" | "w") {
                if let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload) {
                    self.warning_filters.apply_warning_spec(&spec)?;
                }
            } else if matches!(
                aname,
                "warnerror" | "ocaml.warnerror" | "warn_error" | "ocaml.warn_error"
            ) {
                if let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload) {
                    self.warning_filters.apply_warn_error_spec(&spec)?;
                }
            } else if matches!(aname, "alert" | "ocaml.alert")
                && let Some(spec) = extract_attr_string_payload(self.ast, &attr.payload)
            {
                self.alert_filters.apply_alert_spec(&spec)?;
            }
        }
        Ok(())
    }
}

/// Extracts a string literal from an [`AttrPayload::Expr`] or single-eval [`AttrPayload::Structure`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some(string)` when `payload` holds a string or raw-string constant, else `None`.
#[must_use]
pub fn extract_attr_string_payload(ast: &AstArena, payload: &AttrPayload) -> Option<String> {
    let eid = extract_single_payload_expr(ast, payload)?;
    extract_expr_string_const(ast, eid)
}

/// Extracts the inner [`ExprId`] from [`AttrPayload::Expr`] or a single-item [`AttrPayload::Structure`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some(ExprId)` if `payload` wraps one expression, else `None`.
pub(super) fn extract_single_payload_expr(ast: &AstArena, payload: &AttrPayload) -> Option<ExprId> {
    match payload {
        AttrPayload::Expr(eid) => Some(*eid),
        AttrPayload::Structure(items) => {
            if let [single] = items.as_slice()
                && let StructItem::Eval(eid) = ast.get(*single).ok()?.kind
            {
                Some(eid)
            } else {
                None
            }
        }
        AttrPayload::Empty
        | AttrPayload::Signature(_)
        | AttrPayload::Type(_)
        | AttrPayload::Pattern { .. } => None,
    }
}

/// Extracts a string constant from `eid` if it is a string or raw-string literal.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `eid` - Candidate [`ExprId`].
///
/// # Returns
/// `Some(String)` if `eid` is a string constant.
pub(super) fn extract_expr_string_const(ast: &AstArena, eid: ExprId) -> Option<String> {
    if let Expr::Constant(c) = &ast.get(eid).ok()?.kind {
        match c {
            Constant::String(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
            Constant::RawString { body, .. } => Some(body.clone()),
            Constant::Int(..)
            | Constant::Float(_)
            | Constant::Char(_)
            | Constant::Bool(_)
            | Constant::Unit => None,
        }
    } else {
        None
    }
}

/// Extracts `(alert_category, message)` from `[@@alert unsafe "msg"]` or `[@@alert unsafe]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `Some((category, message))` if `payload` encodes an alert identifier and optional string message.
pub(super) fn extract_alert_attr_payload(
    ast: &AstArena,
    payload: &AttrPayload,
) -> Option<(String, String)> {
    let eid = extract_single_payload_expr(ast, payload)?;
    match &ast.get(eid).ok()?.kind {
        Expr::Ident(qv) => qv
            .module_path
            .is_none()
            .then(|| (value_name_key(&qv.name), String::new())),
        Expr::Apply { func, args } => {
            if let Expr::Ident(qv) = &ast.get(*func).ok()?.kind
                && qv.module_path.is_none()
            {
                let msg = args
                    .first()
                    .and_then(|ca| extract_expr_string_const(ast, ca.expr))
                    .unwrap_or_default();
                Some((value_name_key(&qv.name), msg))
            } else {
                None
            }
        }
        Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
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
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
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
    }
}

/// Evaluates `[@tailcall]`, `[@tailcall true]`, or `[@tailcall false]` payload expectation.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `payload` - [`AttrPayload`].
///
/// # Returns
/// `false` iff `payload` explicitly passes boolean `false`; `true` otherwise.
pub(super) fn extract_tailcall_bool_payload(ast: &AstArena, payload: &AttrPayload) -> bool {
    !extract_single_payload_expr(ast, payload)
        .and_then(|eid| ast.get(eid).ok())
        .is_some_and(|node| matches!(node.kind, Expr::Constant(Constant::Bool(BoolLit::False))))
}

/// Collects all [`Attribute`]s attached along the root spine of `pat_id` (`AstNode::attrs` + `Pattern::Attributed`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Inspected [`PatId`].
///
/// # Returns
/// Flattened [`Attribute`] list.
///
/// # Errors
/// Returns [`OlangError`] on invalid [`PatId`] handles.
pub(super) fn collect_pattern_attrs(ast: &AstArena, pat_id: PatId) -> OlangResult<Vec<Attribute>> {
    let node = ast.get(pat_id)?;
    let mut out = node.attrs.clone();
    match &node.kind {
        Pattern::Attributed { pat, attrs } => {
            out.extend(attrs.iter().cloned());
            out.extend(collect_pattern_attrs(ast, *pat)?);
        }
        Pattern::Constraint { pat, .. } => {
            out.extend(collect_pattern_attrs(ast, *pat)?);
        }
        Pattern::Any
        | Pattern::Var(_)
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
        | Pattern::Open { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(out)
}

/// Checks whether a function body `body_id` syntactically supplies a subsequent positional parameter (`fun x -> ...` or `function ...`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `body_id` - Function body [`ExprId`].
///
/// # Returns
/// `Ok(true)` if `body_id` immediately abstracts a positional argument.
///
/// # Errors
/// Returns [`OlangError`] on invalid [`ExprId`] handles.
pub(super) fn body_supplies_positional_param(ast: &AstArena, body_id: ExprId) -> OlangResult<bool> {
    let node = ast.get(body_id)?;
    match &node.kind {
        Expr::Function(FunctionExpr::Cases(_)) => Ok(true),
        Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
            if params.iter().any(|p| {
                matches!(
                    p,
                    FuncParam::Val {
                        label: ParamLabel::Nolabel,
                        ..
                    } | FuncParam::Module { .. }
                )
            }) {
                return Ok(true);
            }
            body_supplies_positional_param(ast, *body)
        }
        Expr::Attributed { expr, .. } | Expr::Constraint { expr, .. } => {
            body_supplies_positional_param(ast, *expr)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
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
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => Ok(false),
    }
}

/// Computes the arrow arity of a diverging polymorphic [`TypeScheme`] (e.g. `raise : exn -> 'a` -> `Some(1)`),
/// returning `Some(arity)` iff the return type is a quantified variable `'r` absent from all parameter domains.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `scheme` - Candidate [`TypeScheme`].
///
/// # Returns
/// `Ok(Some(arity))` for diverging schemes (`arity >= 1`), else `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn diverging_scheme_arity(
    arena: &TypeArena,
    scheme: &TypeScheme,
) -> OlangResult<Option<usize>> {
    if scheme.vars.is_empty() {
        return Ok(None);
    }
    let mut domains = Vec::new();
    let mut cursor = scheme.body;
    loop {
        let root = arena.peel_head_type(cursor);
        match arena.get(root)? {
            Ty::Arrow {
                domain, codomain, ..
            } => {
                domains.push(*domain);
                cursor = *codomain;
            }
            Ty::Var(ret_v) => {
                if !domains.is_empty() && scheme.vars.contains(ret_v) {
                    let mut dom_vars = BTreeSet::new();
                    for d in domains.iter().copied() {
                        collect_free_type_vars(arena, d, &mut dom_vars, &mut BTreeSet::new())?;
                    }
                    if !dom_vars.contains(ret_v) {
                        return Ok(Some(domains.len()));
                    }
                }
                return Ok(None);
            }
            Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => return Ok(None),
        }
    }
}

/// Collects all [`TypeVarId`]s reachable inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `out` - Destination [`TypeVarId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn collect_free_type_vars(
    arena: &TypeArena,
    ty: TypeId,
    out: &mut BTreeSet<TypeVarId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)?.clone() {
        Ty::Var(v) => {
            out.insert(v);
        }
        Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(items) => {
            for (_, s) in items {
                collect_free_type_vars(arena, s, out, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_type_vars(arena, domain, out, visited)?;
            collect_free_type_vars(arena, codomain, out, visited)?;
        }
        Ty::ModArrow { codomain, .. } => {
            collect_free_type_vars(arena, codomain, out, visited)?;
        }
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_type_vars(arena, a, out, visited)?;
            }
        }
        Ty::Poly(sc) => collect_free_type_vars(arena, sc.body, out, visited)?,
        Ty::PolyVariant(rid) => {
            for spec in arena.repr_poly_row(rid)?.1.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => collect_free_type_vars(arena, *p, out, visited)?,
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_type_vars(arena, *p, out, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            for entry in arena.repr_obj_row(oid)?.1.methods.values() {
                collect_free_type_vars(arena, entry.ty, out, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_free_type_vars(arena, ct, out, visited)?;
            }
        }
    }
    Ok(())
}

/// Extracted parameter slots and final return type of a pure all-labeled function spine.
pub(super) struct PureLabeledSpine {
    /// Ordered `(label_name, domain_ty)` parameter slots along the labeled arrow spine.
    pub(super) slots: Vec<(String, TypeId)>,
    /// Terminal concrete non-arrow return [`TypeId`].
    pub(super) ret_ty: TypeId,
}

/// Checks if `fn_ty` is a pure all-labeled function spine eligible for `W6` (`labels-omitted`).
///
/// Matches `~l1:t1 -> ... -> ~lk:tk -> ret` where `k == arg_count >= 1`, zero positional
/// parameters exist, and `ret` is a concrete non-arrow/non-var type.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `fn_ty` - Callee [`TypeId`].
/// * `arg_count` - Number of positional arguments at the call site.
///
/// # Returns
/// `Ok(Some(PureLabeledSpine))` when `fn_ty` is a pure labeled spine of length `arg_count`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn extract_pure_labeled_total_spine(
    arena: &TypeArena,
    fn_ty: TypeId,
    arg_count: usize,
) -> OlangResult<Option<PureLabeledSpine>> {
    let mut slots = Vec::with_capacity(arg_count);
    let mut cursor = fn_ty;
    loop {
        let root = arena.peel_head_type(cursor);
        match arena.get(root)? {
            Ty::Arrow {
                label: ParamLabel::Labeled(lbl),
                domain,
                codomain,
            } => {
                slots.push((lbl.as_str().to_owned(), *domain));
                cursor = *codomain;
            }
            Ty::Arrow {
                label: ParamLabel::Optional(_),
                codomain,
                ..
            } => {
                cursor = *codomain;
            }
            Ty::Arrow {
                label: ParamLabel::Nolabel,
                ..
            }
            | Ty::ModArrow { .. }
            | Ty::Var(_) => return Ok(None),
            Ty::Prim(_)
            | Ty::Tuple(_)
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => {
                if slots.len() == arg_count {
                    return Ok(Some(PureLabeledSpine {
                        slots,
                        ret_ty: root,
                    }));
                }
                return Ok(None);
            }
        }
    }
}
