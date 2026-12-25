// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Tuples, ADT/poly-variant constructors, records, projections, custom indexing, and Bigarray `.{}`.

use super::TypeChecker;
use crate::gadts::instantiate_ctor_expr;
use crate::ocaml55_typing::check_poly_argument;
use crate::ocaml55_typing::expected_head_is_iarray;
use crate::resolve::Namespace;
use crate::resolve::SymbolTable;
use crate::resolve::arr;
use crate::resolve::arr2;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::PolyRowState;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::ResolvedIndexOp;
use crate::types::Ty;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::CustomIndexOp;
use olang_syntax::ast::Expr;
use olang_syntax::ast::IndexBracket;
use olang_syntax::ast::IndexOpAccess;
use olang_syntax::ast::IndexOpArity;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordExprField;
use olang_syntax::ast::ValueName;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::OperatorIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Checks a tuple expression (`(1, 2)` or `(~x:1, ~y:2)`).
    ///
    /// # Arguments
    /// * `items` - Tuple element `(Option<LabelIdent>, ExprId)` slice.
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Tuple expression [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Tuple`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on element type errors or labeled tuples under `< V5_4`.
    pub(super) fn check_tuple_expr(
        &mut self,
        items: &[(Option<LabelIdent>, ExprId)],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if items.iter().any(|(lbl, _)| lbl.is_some()) {
            self.require_standard(olang_types::OcamlStandard::V5_4, "labeled tuples", span)?;
        }
        let exp_slots = if let Some(exp) = expected {
            let root = self.arena.repr(exp)?;
            if let Ty::Tuple(s) = self.arena.get(root)?.clone()
                && s.len() == items.len()
            {
                Some(s)
            } else {
                None
            }
        } else {
            None
        };
        let mut out = Vec::with_capacity(items.len());
        for (idx, (lbl, eid)) in items.iter().enumerate() {
            let slot_exp = exp_slots.as_ref().and_then(|s| s.get(idx)).map(|(_, t)| *t);
            out.push((lbl.clone(), self.check_expr(*eid, slot_exp)?));
        }
        Ok(self.arena.alloc(Ty::Tuple(out)))
    }

    /// Checks a variant or list constructor expression (`None`, `Some 1`, `[]`, `h :: t`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead<ExprId>`].
    /// * `arg` - Optional payload [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on payload arity or type mismatch.
    pub(super) fn check_construct_expr(
        &mut self,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        match ctor {
            ConstructorHead::Nil => {
                if let Some(cinfo) =
                    self.try_resolve_custom_list_ctor(UpperIdent::nil_ctor(), expected, span)?
                {
                    self.verify_not_private_ctor_value(&cinfo, span)?;
                    let inst = instantiate_ctor_expr(self.arena, &cinfo, self.level)?;
                    if let Some(exp_ty) = expected {
                        let site = span_to_site(self.source_map, span);
                        let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
                    }
                    return Ok(inst.ret_ty);
                }
                let (_, elem_ty) = self.arena.fresh_var(self.level);
                Ok(self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::LIST,
                    display_name: String::from("list"),
                    args: vec![elem_ty],
                }))
            }
            ConstructorHead::Cons(hd, tl) => {
                if let Some(cinfo) =
                    self.try_resolve_custom_list_ctor(UpperIdent::cons_ctor(), expected, span)?
                {
                    return self.check_custom_cons_expr(&cinfo, (*hd, *tl), expected, span);
                }
                let hd_ty = self.check_expr(*hd, None)?;
                let list_ty = self.arena.alloc(Ty::Constr {
                    stamp: builtin_stamps::LIST,
                    display_name: String::from("list"),
                    args: vec![hd_ty],
                });
                let tl_ty = self.check_expr(*tl, Some(list_ty))?;
                let tl_site = span_to_site(self.source_map, self.ast.get(*tl)?.span);
                unify(self.arena, tl_ty, list_ty, UnifyMode::Standard, &tl_site)?;
                Ok(list_ty)
            }
            ConstructorHead::Named(qctor) => {
                self.check_named_construct_expr(qctor, arg, expected, span)
            }
        }
    }

    /// Checks a `hd :: tl` expression against a custom 2-argument variant or GADT `( :: )` constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved custom `( :: )` [`CtorInfo`].
    /// * `hd_tl` - Pair `(hd_expr, tl_expr)`.
    /// * `expected` - Optional expected [`TypeId`] driving GADT return index propagation.
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated constructor result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on private constructor, arity, or argument type mismatch.
    pub(super) fn check_custom_cons_expr(
        &mut self,
        cinfo: &CtorInfo,
        hd_tl: (ExprId, ExprId),
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        self.verify_not_private_ctor_value(cinfo, span)?;
        let inst = instantiate_ctor_expr(self.arena, cinfo, self.level)?;
        if let Some(exp_ty) = expected {
            let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
        }
        let CtorPayload::Tuple(arg_tys) = &inst.payload else {
            return Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' arity mismatch", cinfo.name),
            ));
        };
        let [hd_exp, tl_exp] = arg_tys.as_slice() else {
            return Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' requires 2 arguments", cinfo.name),
            ));
        };
        let actual_hd = self.check_expr(hd_tl.0, Some(*hd_exp))?;
        let hd_site = span_to_site(self.source_map, self.ast.get(hd_tl.0)?.span);
        unify(
            self.arena,
            actual_hd,
            *hd_exp,
            UnifyMode::Standard,
            &hd_site,
        )?;
        let actual_tl = self.check_expr(hd_tl.1, Some(*tl_exp))?;
        let tl_site = span_to_site(self.source_map, self.ast.get(hd_tl.1)?.span);
        unify(
            self.arena,
            actual_tl,
            *tl_exp,
            UnifyMode::Standard,
            &tl_site,
        )?;
        Ok(inst.ret_ty)
    }

    /// Resolves and checks a named variant, GADT, or extensible constructor expression (`Some 1`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `qctor` - Qualified constructor [`QualIdent<UpperIdent>`].
    /// * `arg` - Optional payload [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for type-directed disambiguation.
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated constructor result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound/private constructors or payload arity/type mismatch.
    pub(super) fn check_named_construct_expr(
        &mut self,
        qctor: &QualIdent<UpperIdent>,
        arg: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let expected_owner = if let Some(exp_ty) = expected {
            self.head_stamp_of(exp_ty)?
        } else {
            None
        };
        let (cinfo, disambig) = self.env.resolve_ctor_with_expected_and_diag(
            self.arena,
            qctor,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.emit_disambiguation_warning(
            disambig,
            "constructor",
            &cinfo.name,
            &cinfo.owner_name,
            span,
        )?;
        self.check_and_emit_item_alerts(
            Namespace::Constructor,
            qctor.module_path.as_ref(),
            qctor.name.as_str(),
            span,
        )?;
        self.verify_not_private_ctor_value(&cinfo, span)?;
        let inst = instantiate_ctor_expr(self.arena, &cinfo, self.level)?;
        if let Some(exp_ty) = expected {
            let _ = unify(self.arena, inst.ret_ty, exp_ty, UnifyMode::Standard, &site);
        }
        match (&inst.payload, arg) {
            (CtorPayload::Nullary, None) => Ok(inst.ret_ty),
            (CtorPayload::Tuple(arg_tys), Some(arg_expr)) => {
                let exp_arg = if let [single] = arg_tys.as_slice() {
                    *single
                } else {
                    let slots: Vec<_> = arg_tys.iter().map(|&t| (None, t)).collect();
                    self.arena.alloc(Ty::Tuple(slots))
                };
                let actual_arg = self.check_expr(arg_expr, Some(exp_arg))?;
                let arg_site = span_to_site(self.source_map, self.ast.get(arg_expr)?.span);
                unify(
                    self.arena,
                    actual_arg,
                    exp_arg,
                    UnifyMode::Standard,
                    &arg_site,
                )?;
                Ok(inst.ret_ty)
            }
            (CtorPayload::InlineRecord(ifields), Some(arg_expr)) => {
                let Expr::Record { base, fields } = self.ast.get(arg_expr)?.kind.clone() else {
                    return Err(site.mismatch(
                        self.arena,
                        inst.ret_ty,
                        inst.ret_ty,
                        "inline record constructor requires '{ ... }' argument",
                    ));
                };
                let _ =
                    self.check_record_expr(base, &fields, Some(inst.ret_ty), span, Some(ifields))?;
                Ok(inst.ret_ty)
            }
            (CtorPayload::Nullary, Some(_))
            | (CtorPayload::Tuple(_) | CtorPayload::InlineRecord(_), None) => Err(site.mismatch(
                self.arena,
                inst.ret_ty,
                inst.ret_ty,
                format!("constructor '{}' arity mismatch", cinfo.name),
            )),
        }
    }

    /// Rejects direct value construction of a `private` variant or `+= private` extensible constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved [`CtorInfo`].
    /// * `span` - Construction [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::PrivateTypeViolation`] when `cinfo` belongs to a `private` type/extension.
    pub(super) fn verify_not_private_ctor_value(
        &self,
        cinfo: &CtorInfo,
        span: SourceSpan,
    ) -> OlangResult<()> {
        if self
            .arena
            .is_private_ext_ctor(cinfo.owner_stamp, &cinfo.name)
            || self
                .arena
                .get_type_decl(cinfo.owner_stamp)
                .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: cinfo.owner_name.clone(),
                reason: format!(
                    "cannot create values of private type via constructor '{}'",
                    cinfo.name
                ),
            });
        }
        Ok(())
    }

    /// Checks a polymorphic variant constructor expression (`` `Tag `` or `` `Tag payload ``).
    ///
    /// # Arguments
    /// * `tag` - Backtick tag name.
    /// * `arg` - Optional payload [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Open [`Ty::PolyVariant`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit hash collision or payload errors.
    pub(super) fn check_poly_variant_expr(
        &mut self,
        tag: &str,
        arg: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let _ = span;
        let spec = if let Some(pexpr) = arg {
            PolyTagSpec::Single(self.check_expr(pexpr, None)?)
        } else {
            PolyTagSpec::Nullary
        };
        let mut tags = BTreeMap::new();
        tags.insert(tag.to_owned(), spec);
        Ok(self
            .arena
            .alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Open,
                tags,
                gt_tags: BTreeSet::new(),
                row_tail: None,
                link: None,
                level: self.level,
            })
            .1)
    }

    /// Checks a record literal `{ f = e }` or functional update `{ base with f = e }`, including
    /// higher-rank polymorphic record fields (like `Effect.Deep.effc`)!
    ///
    /// # Arguments
    /// * `base` - Optional base record [`ExprId`].
    /// * `fields` - [`RecordExprField`] slice.
    /// * `expected` - Optional expected [`TypeId`] (enabling type-directed record disambiguation!).
    /// * `span` - Record [`SourceSpan`].
    /// * `inline_fields` - Optional inline-record field slice.
    ///
    /// # Returns
    /// Record [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound/missing fields or field type mismatch.
    pub(super) fn check_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[RecordExprField],
        expected: Option<TypeId>,
        span: SourceSpan,
        inline_fields: Option<&[FieldInfo]>,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let rec_ty = if let Some(b_id) = base {
            self.check_expr_non_tail(b_id, expected)?
        } else {
            expected.unwrap_or_else(|| self.arena.fresh_var(self.level).1)
        };

        let mut pre_owner = if inline_fields.is_none() {
            self.head_stamp_of(rec_ty)?
        } else {
            None
        };
        let pre_disambiguated = if inline_fields.is_none() && pre_owner.is_none() {
            let qfields: Vec<&QualIdent<LowerIdent>> = fields.iter().map(|rf| &rf.field).collect();
            let (winner, pre_flag) = self.disambiguate_record_field_set(&qfields, span)?;
            pre_owner = winner;
            pre_flag
        } else {
            false
        };

        let mut seen_labels = BTreeSet::new();
        for rf in fields {
            if !seen_labels.insert(rf.field.name.as_str().to_owned()) {
                return Err(site.mismatch(
                    self.arena,
                    rec_ty,
                    rec_ty,
                    format!("duplicate record field '{}'", rf.field.name.as_str()),
                ));
            }
            let expected_fty = self.resolve_record_expr_field_ty(
                &rf.field,
                rec_ty,
                inline_fields,
                (pre_owner, pre_disambiguated),
                span,
            )?;
            self.check_record_expr_field_value(rf, expected_fty, span)?;
        }
        self.verify_record_completeness(base.is_some(), &seen_labels, inline_fields, rec_ty, span)?;
        Ok(rec_ty)
    }

    /// Resolves a single record expression field label against `inline_fields` or `self.env`, unifying `rec_ty`.
    ///
    /// # Arguments
    /// * `field` - Qualified field label [`QualIdent<LowerIdent>`].
    /// * `rec_ty` - Enclosing record [`TypeId`].
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `disambig_ctx` - Pair `(pre_owner, pre_disambiguated)` from candidate-set disambiguation.
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Returns
    /// Instantiated expected [`TypeId`] for `field`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on unknown fields, private record construction, or owner mismatch.
    pub(super) fn resolve_record_expr_field_ty(
        &mut self,
        field: &QualIdent<LowerIdent>,
        rec_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        disambig_ctx: (Option<StampId>, bool),
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if let Some(ifields) = inline_fields {
            return ifields
                .iter()
                .find(|f| f.name == field.name.as_str())
                .map(|f| f.field_ty)
                .ok_or_else(|| {
                    crate::resolve::name_err(
                        self.source_map,
                        span,
                        field.name.as_str(),
                        "label",
                        "unknown inline record field",
                    )
                });
        }
        let (pre_owner, pre_disambiguated) = disambig_ctx;
        let site = span_to_site(self.source_map, span);
        let expected_owner = pre_owner.or(self.head_stamp_of(rec_ty)?);
        let mut construction_scratch = SymbolTable::new();
        let (finfo, disambig) = self.env.resolve_field_with_diag(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            &mut construction_scratch,
        )?;
        if !pre_disambiguated {
            self.emit_disambiguation_warning(
                disambig,
                "field",
                &finfo.name,
                &finfo.owner_name,
                span,
            )?;
        }
        self.check_and_emit_item_alerts(
            Namespace::Label,
            field.module_path.as_ref(),
            field.name.as_str(),
            span,
        )?;
        if self
            .arena
            .get_type_decl(finfo.owner_stamp)
            .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: finfo.owner_name.clone(),
                reason: String::from(
                    "cannot create or functionally update values of a private record type",
                ),
            });
        }
        let (inst_rec, inst_fty) = self.instantiate_field(&finfo)?;
        unify(self.arena, rec_ty, inst_rec, UnifyMode::Standard, &site)?;
        Ok(inst_fty)
    }

    /// Checks the explicit value or punned identifier binding of a [`RecordExprField`] against `expected_fty`.
    ///
    /// # Arguments
    /// * `rf` - Surface [`RecordExprField`].
    /// * `expected_fty` - Expected field [`TypeId`] (possibly [`Ty::Poly`]).
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound punned variable or value type mismatch.
    pub(super) fn check_record_expr_field_value(
        &mut self,
        rf: &RecordExprField,
        expected_fty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let site = span_to_site(self.source_map, span);
        let froot = self.arena.repr(expected_fty)?;
        let expected_poly = if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            Some(scheme)
        } else {
            None
        };
        if let Some(val_expr) = rf.value {
            let val_span = self.ast.get(val_expr)?.span;
            if let Some(scheme) = expected_poly {
                check_poly_argument(self, val_expr, &scheme, val_span)?;
            } else {
                let vty = self.check_expr(val_expr, Some(expected_fty))?;
                let vsite = span_to_site(self.source_map, val_span);
                unify(self.arena, vty, expected_fty, UnifyMode::Standard, &vsite)?;
            }
        } else {
            let pun_scheme = self.env.resolve_value(
                self.arena,
                &QualIdent {
                    module_path: None,
                    name: ValueName::Ident(rf.field.name.clone()),
                },
                self.source_map,
                span,
                self.symbols,
            )?;
            let target_ty = expected_poly.map_or(expected_fty, |sc| {
                self.arena.skolemize_poly_check(&sc).unwrap_or(expected_fty)
            });
            let raw_pun = self.arena.instantiate(&pun_scheme, self.level)?;
            let pun_ty = if let Some(Ty::Poly(inner)) = self
                .arena
                .repr(raw_pun)
                .ok()
                .and_then(|r| self.arena.get(r).ok())
                .cloned()
            {
                self.arena
                    .instantiate(&inner, self.level)
                    .unwrap_or(raw_pun)
            } else {
                raw_pun
            };
            unify(self.arena, pun_ty, target_ty, UnifyMode::Standard, &site)?;
        }
        Ok(())
    }

    /// Enforces complete field sets on fresh record literals (`base.is_none()`) and emits `W23` on redundant `with` updates.
    ///
    /// # Arguments
    /// * `has_base` - Whether `{ base with ... }` was written.
    /// * `seen_labels` - Field names initialized in this record expression.
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `rec_ty` - Resolved record [`TypeId`].
    /// * `span` - Record [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::TypeMismatch`] if `has_base == false` omits required fields.
    pub(super) fn verify_record_completeness(
        &mut self,
        has_base: bool,
        seen_labels: &BTreeSet<String>,
        inline_fields: Option<&[FieldInfo]>,
        rec_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let decl_fields: Vec<String> = match inline_fields {
            Some(ifields) => ifields.iter().map(|f| f.name.clone()).collect(),
            None => self
                .head_stamp_of(rec_ty)?
                .into_iter()
                .filter_map(|st| self.arena.get_type_decl(st))
                .flat_map(TypeDeclInfo::record_fields)
                .map(|f| f.name.clone())
                .collect(),
        };
        if !has_base {
            let site = span_to_site(self.source_map, span);
            for req in &decl_fields {
                if !seen_labels.contains(req) {
                    return Err(site.mismatch(
                        self.arena,
                        rec_ty,
                        rec_ty,
                        format!("missing required record field '{req}'"),
                    ));
                }
            }
        } else if seen_labels.len() == decl_fields.len() {
            self.emit_warning(
                span,
                OcamlWarningNumber::USELESS_RECORD_WITH,
                "all the fields are explicitly listed in this record: the 'with' clause is useless",
            )?;
        }
        Ok(())
    }

    /// Resolves a record field for `base.field` or `base.field <- v`.
    ///
    /// Supports constructor-scoped inline records when `expected_owner` belongs to
    /// `self.inline_record_stamps` without exposing inline record labels in ambient `self.env.fields`.
    ///
    /// # Arguments
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `expected_owner` - Optional head [`StampId`] of `base`.
    /// * `span` - Projection/assignment [`SourceSpan`].
    ///
    /// # Returns
    /// Resolved [`FieldInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is unbound.
    pub(super) fn resolve_proj_field(
        &mut self,
        field: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        span: SourceSpan,
    ) -> OlangResult<FieldInfo> {
        if field.module_path.is_none()
            && let Some(owner_st) = expected_owner
            && self.inline_record_stamps.contains(&owner_st)
            && let Some(found) = self
                .arena
                .get_type_decl(owner_st)
                .into_iter()
                .flat_map(TypeDeclInfo::record_fields)
                .find(|f| f.name == field.name.as_str())
        {
            return Ok(found.clone());
        }
        let (finfo, disambig) = self.env.resolve_field_with_diag(
            self.arena,
            field,
            expected_owner,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.emit_disambiguation_warning(disambig, "field", &finfo.name, &finfo.owner_name, span)?;
        self.check_and_emit_item_alerts(
            Namespace::Label,
            field.module_path.as_ref(),
            field.name.as_str(),
            span,
        )?;
        Ok(finfo)
    }

    /// Checks record field projection `base.field`, instantiating higher-rank polymorphic fields!
    ///
    /// # Arguments
    /// * `base` - Base [`ExprId`].
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `span` - Projection [`SourceSpan`].
    ///
    /// # Returns
    /// Projected field [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is unbound or incompatible with `base`.
    pub(super) fn check_field_proj_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<LowerIdent>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let base_ty = self.check_expr(base, None)?;
        let expected_owner = self.head_stamp_of(base_ty)?;
        let finfo = self.resolve_proj_field(field, expected_owner, span)?;
        let (rec_ty, fty) = self.instantiate_field(&finfo)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, base_ty, rec_ty, UnifyMode::Standard, &site)?;
        let froot = self.arena.repr(fty)?;
        if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            return self.arena.instantiate(&scheme, self.level);
        }
        Ok(fty)
    }

    /// Checks mutable record field assignment `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Base [`ExprId`].
    /// * `field` - Qualified field [`LowerIdent`].
    /// * `value` - Assigned [`ExprId`].
    /// * `span` - Assignment [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `field` is immutable or `value` mismatches.
    pub(super) fn check_set_field_expr(
        &mut self,
        base: ExprId,
        field: &QualIdent<LowerIdent>,
        value: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let base_ty = self.check_expr(base, None)?;
        let expected_owner = self.head_stamp_of(base_ty)?;
        let finfo = self.resolve_proj_field(field, expected_owner, span)?;
        if self
            .arena
            .get_type_decl(finfo.owner_stamp)
            .is_some_and(|d| d.private_flag == PrivateFlag::Private)
        {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PrivateTypeViolation {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                type_name: finfo.owner_name.clone(),
                reason: format!(
                    "cannot assign field '{}' of private record type",
                    finfo.name
                ),
            });
        }
        if finfo.mutability == MutableFlag::Immutable {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("mutable record field"),
                actual_ty: finfo.name,
                detail: String::from("record field is not mutable"),
            });
        }
        let (rec_ty, fty) = self.instantiate_field(&finfo)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, base_ty, rec_ty, UnifyMode::Standard, &site)?;
        let val_span = self.ast.get(value)?.span;
        let froot = self.arena.repr(fty)?;
        if let Ty::Poly(scheme) = self.arena.get(froot)?.clone() {
            check_poly_argument(self, value, &scheme, val_span)?;
        } else {
            let vty = self.check_expr(value, Some(fty))?;
            let vsite = span_to_site(self.source_map, val_span);
            unify(self.arena, vty, fty, UnifyMode::Standard, &vsite)?;
        }
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks array/iarray/string/bytes/`Bigarray` indexing and user-defined custom indexing operators
    /// (`base.(i)`, `base.[i]`, `base.{i1, ..., iN}`, `base.%(i)`, `base.M.%(i1; i2) <- v`).
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`] for recording [`Self::resolved_index_ops`].
    /// * `syntax` - `(bracket, op_module_path, custom_op)` descriptor.
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Element/result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on mutating an immutable `iarray`/`string`, unbound custom operator, or type mismatch.
    pub(super) fn check_index_expr(
        &mut self,
        expr_id: ExprId,
        syntax: (IndexBracket, Option<&ModPath>, Option<&OperatorIdent>),
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (bracket, op_module_path, custom_op) = syntax;
        let arity = if indices.len() > 1 {
            IndexOpArity::MultiIndex
        } else {
            IndexOpArity::Single
        };
        let access = if assign.is_some() {
            IndexOpAccess::Set
        } else {
            IndexOpAccess::Get
        };
        let custom_desc = CustomIndexOp {
            op: custom_op.cloned(),
            bracket,
            arity,
            access,
        };
        let canonical = custom_desc.canonical_name();
        let use_custom = custom_op.is_some()
            || op_module_path.is_some()
            || self.env.has_unqualified_value(&canonical)
            || (matches!(bracket, IndexBracket::Paren | IndexBracket::Bracket)
                && indices.len() > 1);
        if use_custom {
            return self.check_custom_index_op_expr(
                expr_id,
                (op_module_path, custom_desc),
                base,
                indices,
                assign,
                span,
            );
        }

        let site = span_to_site(self.source_map, span);
        let base_ty = self.check_expr(base, None)?;
        if bracket == IndexBracket::Brace {
            return self.check_bigarray_brace_expr(expr_id, base_ty, indices, assign, span);
        }

        let int_ty = self.arena.alloc(Ty::Prim(PrimTy::Int));
        for &idx_e in indices {
            let ity = self.check_expr(idx_e, Some(int_ty))?;
            unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
        }
        let elem_ty = match bracket {
            IndexBracket::Paren => {
                let (_, ety) = self.arena.fresh_var(self.level);
                if expected_head_is_iarray(self, Some(base_ty))? {
                    if assign.is_some() {
                        return Err(site.mismatch(
                            self.arena,
                            base_ty,
                            base_ty,
                            "cannot mutate immutable iarray via '.() <-'",
                        ));
                    }
                    let iarr_ty = self.arena.alloc(Ty::Constr {
                        stamp: builtin_stamps::IARRAY,
                        display_name: String::from("iarray"),
                        args: vec![ety],
                    });
                    unify(self.arena, base_ty, iarr_ty, UnifyMode::Standard, &site)?;
                } else {
                    let arr_ty = self.arena.alloc(Ty::Constr {
                        stamp: builtin_stamps::ARRAY,
                        display_name: String::from("array"),
                        args: vec![ety],
                    });
                    unify(self.arena, base_ty, arr_ty, UnifyMode::Standard, &site)?;
                }
                ety
            }
            IndexBracket::Bracket | IndexBracket::Brace => {
                let expected_seq = if assign.is_some() {
                    self.arena.alloc(Ty::Prim(PrimTy::Bytes))
                } else {
                    self.arena.alloc(Ty::Prim(PrimTy::String))
                };
                unify(
                    self.arena,
                    base_ty,
                    expected_seq,
                    UnifyMode::Standard,
                    &site,
                )?;
                self.arena.alloc(Ty::Prim(PrimTy::Char))
            }
        };
        if let Some(rhs) = assign {
            let rty = self.check_expr(rhs, Some(elem_ty))?;
            unify(self.arena, rty, elem_ty, UnifyMode::Standard, &site)?;
            return Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)));
        }
        Ok(elem_ty)
    }

    /// Resolves and checks a user-defined custom indexing operator (`.%()`, `.M.%(;..)<-`, `( .{} )`).
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
    /// * `op_spec` - `(op_module_path, CustomIndexOp)`.
    /// * `base` - Container [`ExprId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`] of the custom indexing operator call.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the custom operator is unbound or operand types mismatch.
    pub(super) fn check_custom_index_op_expr(
        &mut self,
        expr_id: ExprId,
        op_spec: (Option<&ModPath>, CustomIndexOp),
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (op_mod, custom_desc) = op_spec;
        let arity = custom_desc.arity;
        let access = custom_desc.access;
        let op_name = custom_desc.canonical_name();
        let mod_path_str = op_mod.map(crate::resolve::format_mod_path);
        let qval = QualIdent {
            module_path: op_mod.cloned(),
            name: ValueName::IndexOperator(custom_desc),
        };
        let scheme =
            self.env
                .resolve_value(self.arena, &qval, self.source_map, span, self.symbols)?;
        let op_fn_ty = self.arena.instantiate(&scheme, self.level)?;
        let site = span_to_site(self.source_map, span);
        let base_ty = self.check_expr(base, None)?;
        let idx_arg_ty = if let (IndexOpArity::Single, [single_idx]) = (arity, indices) {
            self.check_expr(*single_idx, None)?
        } else {
            let (_, elem_idx_ty) = self.arena.fresh_var(self.level);
            for &idx_e in indices {
                let ity = self.check_expr(idx_e, Some(elem_idx_ty))?;
                unify(self.arena, ity, elem_idx_ty, UnifyMode::Standard, &site)?;
            }
            self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::ARRAY,
                display_name: String::from("array"),
                args: vec![elem_idx_ty],
            })
        };
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let expected_fn_ty = if let Some(rhs_e) = assign {
            let rhs_ty = self.check_expr(rhs_e, None)?;
            let step2 = arr(self.arena, rhs_ty, out_ty);
            let step1 = arr(self.arena, idx_arg_ty, step2);
            arr(self.arena, base_ty, step1)
        } else {
            arr2(self.arena, base_ty, idx_arg_ty, out_ty)
        };
        unify(
            self.arena,
            op_fn_ty,
            expected_fn_ty,
            UnifyMode::Standard,
            &site,
        )?;
        self.resolved_index_ops.insert(
            expr_id,
            ResolvedIndexOp {
                module_path: mod_path_str,
                operator_name: op_name,
                arity,
                access,
            },
        );
        Ok(out_ty)
    }

    /// Checks `Bigarray` `.{i1, ..., iN}` and `.{...} <- v` against `Bigarray.{Array1, Array2, Array3, Genarray}`.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
    /// * `base_ty` - Inferred container [`TypeId`].
    /// * `indices` - Index [`ExprId`] slice.
    /// * `assign` - Optional RHS [`ExprId`].
    /// * `span` - Expression [`SourceSpan`].
    ///
    /// # Returns
    /// Unified element [`TypeId`] (or `unit` on `<-` assignment).
    ///
    /// # Errors
    /// Returns [`OlangError`] on container, index, or assigned value mismatch.
    pub(super) fn check_bigarray_brace_expr(
        &mut self,
        expr_id: ExprId,
        base_ty: TypeId,
        indices: &[ExprId],
        assign: Option<ExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let int_ty = self.arena.alloc(Ty::Prim(PrimTy::Int));
        let int_arr_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::ARRAY,
            display_name: String::from("array"),
            args: vec![int_ty],
        });
        let (submod, idx_param_tys, arity) = match indices {
            [only_idx] => {
                let idx0_ty = self.check_expr(*only_idx, None)?;
                let idx_root = self.arena.repr(idx0_ty)?;
                let base_root = self.arena.repr(base_ty)?;
                let is_array_idx = matches!(
                    self.arena.get(idx_root)?,
                    Ty::Constr { stamp, .. } if *stamp == builtin_stamps::ARRAY
                );
                let is_genarray_base = matches!(
                    self.arena.get(base_root)?,
                    Ty::Constr { stamp, display_name, .. }
                        if *stamp == builtin_stamps::BA_GENARRAY
                            || display_name.ends_with("Genarray.t")
                );
                if is_array_idx || is_genarray_base {
                    unify(self.arena, idx0_ty, int_arr_ty, UnifyMode::Standard, &site)?;
                    ("Genarray", vec![int_arr_ty], IndexOpArity::MultiIndex)
                } else {
                    unify(self.arena, idx0_ty, int_ty, UnifyMode::Standard, &site)?;
                    ("Array1", vec![int_ty], IndexOpArity::Single)
                }
            }
            [i1, i2] => {
                for &ie in [i1, i2] {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                ("Array2", vec![int_ty, int_ty], IndexOpArity::MultiIndex)
            }
            [i1, i2, i3] => {
                for &ie in [i1, i2, i3] {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                (
                    "Array3",
                    vec![int_ty, int_ty, int_ty],
                    IndexOpArity::MultiIndex,
                )
            }
            many => {
                for &ie in many {
                    let ity = self.check_expr(ie, Some(int_ty))?;
                    unify(self.arena, ity, int_ty, UnifyMode::Standard, &site)?;
                }
                ("Genarray", vec![int_arr_ty], IndexOpArity::MultiIndex)
            }
        };

        let (op_str, access) = if assign.is_some() {
            ("set", IndexOpAccess::Set)
        } else {
            ("get", IndexOpAccess::Get)
        };
        let ba_mod = ModPath::Dot(
            Box::new(ModPath::Ident(UpperIdent::new("Bigarray")?)),
            UpperIdent::new(submod)?,
        );
        let qop = QualIdent {
            module_path: Some(ba_mod),
            name: ValueName::Ident(LowerIdent::new(op_str)?),
        };
        let scheme =
            self.env
                .resolve_value(self.arena, &qop, self.source_map, span, self.symbols)?;
        let fn_ty = self.arena.instantiate(&scheme, self.level)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let mut tail = if let Some(rhs_e) = assign {
            let rhs_ty = self.check_expr(rhs_e, None)?;
            arr(self.arena, rhs_ty, out_ty)
        } else {
            out_ty
        };
        for &idx_t in idx_param_tys.iter().rev() {
            tail = arr(self.arena, idx_t, tail);
        }
        let expected_fn = arr(self.arena, base_ty, tail);
        unify(self.arena, fn_ty, expected_fn, UnifyMode::Standard, &site)?;
        self.resolved_index_ops.insert(
            expr_id,
            ResolvedIndexOp {
                module_path: Some(format!("Bigarray.{submod}")),
                operator_name: String::from(op_str),
                arity,
                access,
            },
        );
        Ok(out_ty)
    }
}
