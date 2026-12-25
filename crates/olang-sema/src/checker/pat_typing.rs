// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pattern type inference, GADT/record/variant pattern checking, and asymmetric or-pattern checks.

use super::{PatBindings, TypeChecker};
use crate::gadts::instantiate_ctor_pat;
use crate::gadts::unify_ctor_pattern_head;
use crate::ocaml55_typing::check_effect_arm_pattern;
use crate::ocaml55_typing::check_tuple_pattern;
use crate::ocaml55_typing::expected_head_is_iarray;
use crate::resolve::DisambiguationOutcome;
use crate::resolve::Namespace;
use crate::resolve::value_name_key;
use crate::rows::expand_poly_type_dispatch;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::PolyRowState;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::SemSig;
use crate::types::Ty;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::is_unifiable_speculative;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::OverrideFlag;
use olang_syntax::ast::PackageType;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordPatField;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Checks a [`Pattern`] against `scrutinee_ty`, returning all bound variables and GADT existentials.
    ///
    /// # Arguments
    /// * `pat_id` - Surface [`PatId`].
    /// * `scrutinee_ty` - Expected [`TypeId`] of the matched value.
    /// * `inline_fields` - Optional inline-record field slice when inside `Ctor { ... }`.
    ///
    /// # Returns
    /// [`PatBindings`] introduced by `pat_id`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern type mismatch, mismatched or-pattern variables, or unbound constructors.
    pub fn check_pattern(
        &mut self,
        pat_id: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
    ) -> OlangResult<PatBindings> {
        self.pat_types.insert(pat_id, scrutinee_ty);
        let node = self.ast.get(pat_id)?.clone();
        let site = span_to_site(self.source_map, node.span);
        match node.kind {
            Pattern::Any => Ok(PatBindings::default()),
            Pattern::Var(vname) => {
                let key = value_name_key(&vname);
                let sym = self.symbols.record_def(
                    Namespace::Value,
                    &key,
                    Some(self.source_map.resolve_offset(node.span.start())),
                    None,
                );
                let mut b = PatBindings::default();
                b.vars.insert(key, (scrutinee_ty, sym));
                Ok(b)
            }
            Pattern::Alias { pat, alias } => {
                self.check_alias_pattern(pat, &alias, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Constant(c) => {
                let cty = self.constant_type(&c);
                unify(self.arena, cty, scrutinee_ty, UnifyMode::Standard, &site)?;
                Ok(PatBindings::default())
            }
            Pattern::Interval { lo, hi } => {
                let lty = self.constant_type(&lo);
                let hty = self.constant_type(&hi);
                unify(self.arena, lty, hty, UnifyMode::Standard, &site)?;
                unify(self.arena, lty, scrutinee_ty, UnifyMode::Standard, &site)?;
                Ok(PatBindings::default())
            }
            Pattern::Tuple { items, closed } => {
                check_tuple_pattern(self, &items, closed, scrutinee_ty, node.span)
            }
            Pattern::Construct {
                ctor,
                type_vars,
                arg,
            } => self.check_construct_pattern(&ctor, &type_vars, arg, scrutinee_ty, node.span),
            Pattern::PolyVariant { tag, arg } => {
                self.check_poly_variant_pattern(tag.as_str(), arg, scrutinee_ty, node.span)
            }
            Pattern::Record { fields, closed } => {
                self.check_record_pattern(&fields, closed, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Array { kind: ak, elems } => {
                self.check_array_pattern(ak, &elems, scrutinee_ty, node.span)
            }
            Pattern::Or { left, right } => {
                self.check_or_pattern(left, right, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Constraint { pat, ty } => {
                self.check_constraint_pattern(pat, ty, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::TypeDispatch(qtype) => {
                self.check_type_dispatch_pattern(&qtype, scrutinee_ty, node.span)
            }
            Pattern::Lazy(inner) => self.check_lazy_pattern(inner, scrutinee_ty, node.span),
            Pattern::UnpackModule { name, sig_ty } => self.check_unpack_module_pattern(
                name.as_ref(),
                sig_ty.as_ref(),
                scrutinee_ty,
                node.span,
            ),
            Pattern::Exception(ex_pat) => {
                let exn_ty = self.arena.alloc(Ty::Prim(PrimTy::Exn));
                self.check_pattern(ex_pat, exn_ty, None)
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                check_effect_arm_pattern(self, eff_pat, cont_pat, scrutinee_ty, node.span)
            }
            Pattern::Open { module_path, pat } => {
                self.check_open_pattern(&module_path, pat, scrutinee_ty, inline_fields, node.span)
            }
            Pattern::Attributed { pat, attrs } => {
                self.validate_builtin_attributes(&attrs, &[])?;
                self.with_scoped_warning_attrs(&attrs, |tc| {
                    tc.check_pattern(pat, scrutinee_ty, inline_fields)
                })
            }
            Pattern::Extension { name, payload } => {
                Err(self.extension_error(name.as_str(), &payload, node.span))
            }
        }
    }

    /// Checks a backtick polymorphic variant pattern (`` `Tag `` or `` `Tag sub_pat ``).
    ///
    /// # Arguments
    /// * `tag` - Backtick tag name.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on 31-bit hash collision or row unification mismatch.
    pub(super) fn check_poly_variant_pattern(
        &mut self,
        tag: &str,
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let mut b = PatBindings::default();
        let spec = if let Some(sub_pat) = arg {
            let (_, pty) = self.arena.fresh_var(self.level);
            b = self.check_pattern(sub_pat, pty, None)?;
            let is_wild_or_var =
                matches!(self.ast.get(sub_pat)?.kind, Pattern::Any | Pattern::Var(_));
            let sroot = self.arena.repr(scrutinee_ty)?;
            if is_wild_or_var
                && let Ty::PolyVariant(rid) = self.arena.get(sroot)?.clone()
                && let (_, srow) = self.arena.repr_poly_row(rid)?
                && srow.kind == PolyVariantKind::Closed
                && let Some(PolyTagSpec::Conjunctive { empty_present, .. }) = srow.tags.get(tag)
            {
                PolyTagSpec::Conjunctive {
                    empty_present: *empty_present,
                    payloads: vec![pty],
                }
            } else {
                PolyTagSpec::Single(pty)
            }
        } else {
            PolyTagSpec::Nullary
        };
        let mut tags = BTreeMap::new();
        tags.insert(tag.to_owned(), spec);
        let (_, row_ty) = self.arena.alloc_poly_row(PolyRowState {
            kind: PolyVariantKind::Open,
            tags,
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, row_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(b)
    }

    /// Checks `pat as alias`, narrowing `#type as alias` to `[ #type ]`.
    ///
    /// # Arguments
    /// * `pat` - Inner [`PatId`].
    /// * `alias` - Bound [`LowerIdent`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner pattern mismatch.
    pub(super) fn check_alias_pattern(
        &mut self,
        pat: PatId,
        alias: &LowerIdent,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let mut b = self.check_pattern(pat, scrutinee_ty, inline_fields)?;
        let alias_ty = if let Pattern::TypeDispatch(qtype) = &self.ast.get(pat)?.kind {
            let (stamp, _) = self.env.resolve_type_stamp(
                self.arena,
                qtype,
                self.source_map,
                span,
                self.symbols,
            )?;
            let tags = expand_poly_type_dispatch(self.arena, stamp, self.source_map, span)?;
            self.arena
                .alloc_poly_row(PolyRowState {
                    kind: PolyVariantKind::Exact,
                    tags,
                    gt_tags: BTreeSet::new(),
                    row_tail: None,
                    link: None,
                    level: self.level,
                })
                .1
        } else {
            scrutinee_ty
        };
        let sym = self.symbols.record_def(
            Namespace::Value,
            alias.as_str(),
            Some(self.source_map.resolve_offset(span.start())),
            None,
        );
        b.insert_unique(
            alias.as_str().to_owned(),
            (alias_ty, sym),
            self.source_map,
            span,
        )?;
        Ok(b)
    }

    /// Checks `(pat : ty)` type-constrained patterns (preserving OCaml 5.5 `'a. ...` polytypes!).
    ///
    /// # Arguments
    /// * `pat` - Inner [`PatId`].
    /// * `ty` - Annotation [`TypeExprId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    pub(super) fn check_constraint_pattern(
        &mut self,
        pat: PatId,
        ty: TypeExprId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let annot_ty = self.lower_type_expr(ty)?;
        let root_annot = self.arena.repr(annot_ty)?;
        if matches!(self.arena.get(root_annot)?, Ty::Poly(_)) {
            self.require_standard(
                olang_types::OcamlStandard::V5_5,
                "polymorphic function parameters",
                span,
            )?;
            return self.check_pattern(pat, annot_ty, inline_fields);
        }
        let site = span_to_site(self.source_map, span);
        unify(
            self.arena,
            annot_ty,
            scrutinee_ty,
            UnifyMode::Standard,
            &site,
        )?;
        self.check_pattern(pat, annot_ty, inline_fields)
    }

    /// Checks `#type` polymorphic variant dispatch patterns.
    ///
    /// # Arguments
    /// * `qtype` - Qualified type [`LowerIdent`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Empty [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `qtype` is not an exact polymorphic variant alias.
    pub(super) fn check_type_dispatch_pattern(
        &mut self,
        qtype: &QualIdent<LowerIdent>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let (stamp, _) =
            self.env
                .resolve_type_stamp(self.arena, qtype, self.source_map, span, self.symbols)?;
        let tags = expand_poly_type_dispatch(self.arena, stamp, self.source_map, span)?;
        let (_, row_ty) = self.arena.alloc_poly_row(PolyRowState {
            kind: PolyVariantKind::Open,
            tags,
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, row_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(PatBindings::default())
    }

    /// Checks `lazy inner` patterns against `'a lazy_t`.
    ///
    /// # Arguments
    /// * `inner` - Forced payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    pub(super) fn check_lazy_pattern(
        &mut self,
        inner: PatId,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let (_, val_ty) = self.arena.fresh_var(self.level);
        let b = self.check_pattern(inner, val_ty, None)?;
        let lzy_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LAZY_T,
            display_name: String::from("lazy_t"),
            args: vec![val_ty],
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, lzy_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(b)
    }

    /// Checks `ModPath.(pat)` local module open patterns.
    ///
    /// # Arguments
    /// * `module_path` - Opened [`olang_syntax::ast::ModPath`].
    /// * `pat` - Inner [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound module or pattern errors.
    pub(super) fn check_open_pattern(
        &mut self,
        module_path: &ModPath,
        pat: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        self.require_standard(
            olang_types::OcamlStandard::V5_2,
            "local open patterns `M.(...)`",
            span,
        )?;
        let (_, sig_id, mod_disp) = self.env.resolve_mod_path(
            self.arena,
            module_path,
            self.source_map,
            span,
            self.symbols,
        )?;
        self.env.push_scope();
        let open_res = (|| -> OlangResult<PatBindings> {
            if let SemSig::Structure(sbody) = self.arena.get_sig(sig_id)?.clone() {
                self.open_sig_body_with_warnings(&sbody, &mod_disp, OverrideFlag::Fresh, span)?;
            }
            let out = self.check_pattern(pat, scrutinee_ty, inline_fields)?;
            self.emit_unused_opens_in_top_scope()?;
            Ok(out)
        })();
        self.env.pop_scope();
        open_res
    }

    /// Checks `left | right` disjunctive patterns, enforcing identical variable sets.
    ///
    /// # Arguments
    /// * `left` - Left [`PatId`].
    /// * `right` - Right [`PatId`].
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `inline_fields` - Optional inline record [`FieldInfo`] slice.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Unified [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError::PatternCheck`] if bound variable sets differ.
    pub(super) fn check_or_pattern(
        &mut self,
        left: PatId,
        right: PatId,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let pre_eqs = self.arena.active_skolem_equations();
        let snap_left = self.arena.snapshot();
        let mut lb = self.check_pattern(left, scrutinee_ty, inline_fields)?;
        let left_eqs = self.arena.active_skolem_equations();
        self.arena.rollback_skolems_only(snap_left);

        let snap_right = self.arena.snapshot();
        let rb = self.check_pattern(right, scrutinee_ty, inline_fields)?;
        let right_eqs = self.arena.active_skolem_equations();
        self.arena.rollback_skolems_only(snap_right);

        if lb.vars.keys().collect::<Vec<_>>() != rb.vars.keys().collect::<Vec<_>>() {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from(
                    "both sides of an or-pattern '|' must bind the exact same variables",
                ),
            });
        }
        for (sk_id, l_rhs) in left_eqs {
            if pre_eqs.get(&sk_id) != Some(&l_rhs)
                && let Some(&r_rhs) = right_eqs.get(&sk_id)
                && self.arena.format_type(l_rhs) == self.arena.format_type(r_rhs)
                && is_unifiable_speculative(self.arena, l_rhs, r_rhs, UnifyMode::Standard)
            {
                self.arena.bind_skolem_equation(sk_id, l_rhs);
            }
        }
        let site = span_to_site(self.source_map, span);
        for (&(lty, _), &(rty, _)) in lb.vars.values().zip(rb.vars.values()) {
            unify(self.arena, lty, rty, UnifyMode::Standard, &site)?;
        }
        lb.existentials.extend(rb.existentials);
        Ok(lb)
    }

    /// Checks `[| p1; ... |]` and `[|: p1; ... :|]` array patterns.
    ///
    /// # Arguments
    /// * `ak` - [`olang_syntax::ast::ArrayKind`].
    /// * `elems` - Element [`PatId`] slice.
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Combined [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on element or container mismatch.
    pub(super) fn check_array_pattern(
        &mut self,
        ak: olang_syntax::ast::ArrayKind,
        elems: &[PatId],
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let is_iarr = match ak {
            olang_syntax::ast::ArrayKind::ImmutableIarray => {
                self.require_standard(
                    olang_types::OcamlStandard::V5_4,
                    "immutable `iarray` patterns",
                    span,
                )?;
                true
            }
            olang_syntax::ast::ArrayKind::MutableOrInferred => {
                expected_head_is_iarray(self, Some(scrutinee_ty))?
            }
        };
        let (_, elem_ty) = self.arena.fresh_var(self.level);
        let mut combined = PatBindings::default();
        for &ep in elems {
            let sub_b = self.check_pattern(ep, elem_ty, None)?;
            combined.merge_disjoint(sub_b, self.source_map, span)?;
        }
        let (stamp, name) = if is_iarr {
            (builtin_stamps::IARRAY, "iarray")
        } else {
            (builtin_stamps::ARRAY, "array")
        };
        let arr_ty = self.arena.alloc(Ty::Constr {
            stamp,
            display_name: String::from(name),
            args: vec![elem_ty],
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, arr_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        Ok(combined)
    }

    /// Checks `(module M : S)` first-class module unpacking patterns.
    ///
    /// # Arguments
    /// * `name` - Optional bound module [`olang_types::compiler::UpperIdent`].
    /// * `sig_ty` - Optional [`PackageType`].
    /// * `scrutinee_ty` - Expected [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Empty [`PatBindings`] (module binding is inserted directly into `self.env`).
    ///
    /// # Errors
    /// Returns [`OlangError`] if `sig_ty` is omitted or mismatched.
    pub(super) fn check_unpack_module_pattern(
        &mut self,
        name: Option<&UpperIdent>,
        sig_ty: Option<&PackageType>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let Some(pkg) = sig_ty else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from("(module M : S) pattern requires a package signature"),
            });
        };
        let (pkg_ty, sig_id) = self.lower_package_type_with_sig(pkg, span)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, pkg_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
        if let Some(uname) = name {
            let mstamp = self.arena.fresh_stamp();
            self.env.insert_module(uname.as_str(), mstamp, sig_id, None);
        }
        Ok(PatBindings::default())
    }

    /// Allocates `'a` and `'a list` and unifies `'a list` with `scrutinee_ty`.
    ///
    /// # Arguments
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `site` - Diagnostic [`crate::unify::UnifySite`].
    ///
    /// # Returns
    /// Pair `(elem_ty, list_ty)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on list unification failure.
    pub(super) fn unify_list_scrutinee(
        &mut self,
        scrutinee_ty: TypeId,
        site: &crate::unify::UnifySite,
    ) -> OlangResult<(TypeId, TypeId)> {
        let (_, elem_ty) = self.arena.fresh_var(self.level);
        let list_ty = self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LIST,
            display_name: String::from("list"),
            args: vec![elem_ty],
        });
        unify(self.arena, list_ty, scrutinee_ty, UnifyMode::Standard, site)?;
        Ok((elem_ty, list_ty))
    }

    /// Probes whether `[]` or `( :: )` resolves to a custom user/stdlib variant or GADT constructor
    /// (such as `Printf.Args.t` or `Format.Args.t`) rather than built-in `'a list`.
    ///
    /// # Arguments
    /// * `ident` - [`UpperIdent::nil_ctor`] (`"[]"`) or [`UpperIdent::cons_ctor`] (`"( :: )"`).
    /// * `expected_ty` - Optional expected expression or scrutinee [`TypeId`].
    /// * `span` - Expression or pattern [`SourceSpan`].
    ///
    /// # Returns
    /// `Ok(Some(cinfo))` when a non-`list` constructor matches; `Ok(None)` for standard `'a list`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles.
    pub(super) fn try_resolve_custom_list_ctor(
        &mut self,
        ident: UpperIdent,
        expected_ty: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<Option<CtorInfo>> {
        let expected_owner = if let Some(exp) = expected_ty {
            self.head_stamp_of(exp)?
        } else {
            None
        };
        if expected_owner == Some(builtin_stamps::LIST) {
            return Ok(None);
        }
        let qctor = QualIdent {
            module_path: None,
            name: ident,
        };
        Ok(self
            .env
            .resolve_ctor_with_expected(
                self.arena,
                &qctor,
                expected_owner,
                self.source_map,
                span,
                self.symbols,
            )
            .ok())
    }

    /// Checks a variant/list constructor pattern (`None`, `Some x`, `h :: t`, `VCons (x, xs)`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead<PatId>`].
    /// * `type_vars` - Explicit `(type a)` existential binders.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on constructor arity or GADT return index mismatch.
    pub(super) fn check_construct_pattern(
        &mut self,
        ctor: &ConstructorHead<PatId>,
        type_vars: &[LowerIdent],
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        match ctor {
            ConstructorHead::Nil => {
                if let Some(cinfo) = self.try_resolve_custom_list_ctor(
                    UpperIdent::nil_ctor(),
                    Some(scrutinee_ty),
                    span,
                )? {
                    let inst = instantiate_ctor_pat(
                        self.arena,
                        self.env,
                        &cinfo,
                        type_vars,
                        self.level,
                        self.scope_depth,
                    )?;
                    unify_ctor_pattern_head(
                        self.arena,
                        cinfo.gadt_flag,
                        inst.ret_ty,
                        scrutinee_ty,
                        &site,
                    )?;
                    let mut bindings = PatBindings::default();
                    bindings.existentials.extend(inst.minted_existentials);
                    return Ok(bindings);
                }
                let _ = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                Ok(PatBindings::default())
            }
            ConstructorHead::Cons(hd_pat, tl_pat) => {
                if let Some(cinfo) = self.try_resolve_custom_list_ctor(
                    UpperIdent::cons_ctor(),
                    Some(scrutinee_ty),
                    span,
                )? {
                    return self.check_custom_cons_pattern(
                        &cinfo,
                        type_vars,
                        (*hd_pat, *tl_pat),
                        scrutinee_ty,
                        span,
                    );
                }
                let (elem_ty, list_ty) = self.unify_list_scrutinee(scrutinee_ty, &site)?;
                let mut hb = self.check_pattern(*hd_pat, elem_ty, None)?;
                let tb = self.check_pattern(*tl_pat, list_ty, None)?;
                hb.merge_disjoint(tb, self.source_map, span)?;
                Ok(hb)
            }
            ConstructorHead::Named(qctor) => {
                self.check_named_construct_pattern(qctor, type_vars, arg, scrutinee_ty, span)
            }
        }
    }

    /// Checks a `hd :: tl` pattern against a custom 2-argument variant or GADT `( :: )` constructor.
    ///
    /// # Arguments
    /// * `cinfo` - Resolved custom `( :: )` [`CtorInfo`].
    /// * `type_vars` - Explicit GADT existential binders.
    /// * `hd_tl` - Pair `(hd_pat, tl_pat)`.
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// Merged [`PatBindings`] including GADT existentials.
    ///
    /// # Errors
    /// Returns [`OlangError`] on arity or GADT index mismatch.
    pub(super) fn check_custom_cons_pattern(
        &mut self,
        cinfo: &CtorInfo,
        type_vars: &[LowerIdent],
        hd_tl: (PatId, PatId),
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let inst = instantiate_ctor_pat(
            self.arena,
            self.env,
            cinfo,
            type_vars,
            self.level,
            self.scope_depth,
        )?;
        unify_ctor_pattern_head(
            self.arena,
            cinfo.gadt_flag,
            inst.ret_ty,
            scrutinee_ty,
            &site,
        )?;
        let CtorPayload::Tuple(arg_tys) = &inst.payload else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("constructor '{}' payload arity mismatch", cinfo.name),
            });
        };
        let [head_arg_ty, tail_arg_ty] = arg_tys.as_slice() else {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: format!("constructor '{}' requires 2 arguments", cinfo.name),
            });
        };
        let mut hb = self.check_pattern(hd_tl.0, *head_arg_ty, None)?;
        let tb = self.check_pattern(hd_tl.1, *tail_arg_ty, None)?;
        hb.merge_disjoint(tb, self.source_map, span)?;
        hb.existentials.extend(inst.minted_existentials);
        Ok(hb)
    }

    /// Checks a named variant, GADT, or extensible constructor pattern (`Some x`, `Inline { ... }`).
    ///
    /// # Arguments
    /// * `qctor` - Qualified constructor [`QualIdent<UpperIdent>`].
    /// * `type_vars` - Explicit GADT existential binders.
    /// * `arg` - Optional payload [`PatId`].
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on constructor arity or GADT return index mismatch.
    pub(super) fn check_named_construct_pattern(
        &mut self,
        qctor: &QualIdent<UpperIdent>,
        type_vars: &[LowerIdent],
        arg: Option<PatId>,
        scrutinee_ty: TypeId,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let expected_owner = self.head_stamp_of(scrutinee_ty)?;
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
        let inst = instantiate_ctor_pat(
            self.arena,
            self.env,
            &cinfo,
            type_vars,
            self.level,
            self.scope_depth,
        )?;
        unify_ctor_pattern_head(
            self.arena,
            cinfo.gadt_flag,
            inst.ret_ty,
            scrutinee_ty,
            &site,
        )?;
        let mut bindings = match (&inst.payload, arg) {
            (CtorPayload::Nullary, None) => PatBindings::default(),
            (CtorPayload::Tuple(arg_tys), Some(arg_pat)) => {
                let expected_arg = if let [single] = arg_tys.as_slice() {
                    *single
                } else {
                    let slots: Vec<_> = arg_tys.iter().map(|&t| (None, t)).collect();
                    self.arena.alloc(Ty::Tuple(slots))
                };
                self.check_pattern(arg_pat, expected_arg, None)?
            }
            (CtorPayload::InlineRecord(ifields), Some(arg_pat)) => {
                let pat_ty = if matches!(self.ast.get(arg_pat)?.kind, Pattern::Record { .. }) {
                    inst.ret_ty
                } else {
                    ifields.first().map_or(inst.ret_ty, |first_f| {
                        self.arena.alloc(Ty::Constr {
                            stamp: first_f.owner_stamp,
                            display_name: first_f.owner_name.clone(),
                            args: first_f.owner_args.clone(),
                        })
                    })
                };
                self.check_pattern(arg_pat, pat_ty, Some(ifields))?
            }
            _ => {
                let loc = self.source_map.resolve_offset(span.start());
                return Err(OlangError::PatternCheck {
                    file: loc.file,
                    line: loc.line.get(),
                    column: loc.column.get(),
                    reason: format!("constructor '{}' payload arity mismatch", cinfo.name),
                });
            }
        };
        bindings.existentials.extend(inst.minted_existentials);
        Ok(bindings)
    }

    /// Checks a record or inline-record destructuring pattern (`{ x; y = p; _ }`).
    ///
    /// Supports candidate-set multi-field record disambiguation (`W40`..`W42`) and `W9`
    /// (`missing-record-field-pattern`) when `closed == ClosedFlag::Closed`.
    ///
    /// # Arguments
    /// * `fields` - [`RecordPatField`] slice.
    /// * `closed` - `Closed` vs `Open` (`; _`).
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record fields.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Returns
    /// [`PatBindings`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on unbound fields or field type mismatch.
    pub(super) fn check_record_pattern(
        &mut self,
        fields: &[RecordPatField],
        closed: ClosedFlag,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<PatBindings> {
        let site = span_to_site(self.source_map, span);
        let mut expected_owner = self.head_stamp_of(scrutinee_ty)?;
        let pre_disambiguated = if inline_fields.is_none() && expected_owner.is_none() {
            let qfields: Vec<&QualIdent<LowerIdent>> = fields.iter().map(|rf| &rf.field).collect();
            let (winner, pre_flag) = self.disambiguate_record_field_set(&qfields, span)?;
            expected_owner = winner;
            pre_flag
        } else {
            false
        };
        let mut combined = PatBindings::default();
        let mut matched_names = BTreeSet::new();
        for rf in fields {
            matched_names.insert(rf.field.name.as_str().to_owned());
            let fty = if let Some(ifields) = inline_fields {
                ifields
                    .iter()
                    .find(|f| f.name == rf.field.name.as_str())
                    .map(|f| f.field_ty)
                    .ok_or_else(|| {
                        crate::resolve::name_err(
                            self.source_map,
                            span,
                            rf.field.name.as_str(),
                            "label",
                            "unknown inline record field",
                        )
                    })?
            } else {
                let cur_owner = expected_owner.or(self.head_stamp_of(scrutinee_ty)?);
                let (finfo, disambig) = self.env.resolve_field_with_diag(
                    self.arena,
                    &rf.field,
                    cur_owner,
                    self.source_map,
                    span,
                    self.symbols,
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
                    rf.field.module_path.as_ref(),
                    rf.field.name.as_str(),
                    span,
                )?;
                let (rec_ty, field_ty) = self.instantiate_field(&finfo)?;
                unify(self.arena, rec_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
                field_ty
            };
            if let Some(sub_pat) = rf.pat {
                let sub_b = self.check_pattern(sub_pat, fty, None)?;
                combined.merge_disjoint(sub_b, self.source_map, span)?;
            } else {
                let sym = self.symbols.record_def(
                    Namespace::Value,
                    rf.field.name.as_str(),
                    Some(self.source_map.resolve_offset(span.start())),
                    None,
                );
                combined.insert_unique(
                    rf.field.name.as_str().to_owned(),
                    (fty, sym),
                    self.source_map,
                    span,
                )?;
            }
        }
        if closed == ClosedFlag::Closed {
            self.emit_missing_record_pat_fields_warning(
                &matched_names,
                scrutinee_ty,
                inline_fields,
                span,
            )?;
        }
        Ok(combined)
    }

    /// Disambiguates a multi-field record candidate set when no expected owner stamp is known yet.
    ///
    /// # Arguments
    /// * `qfields` - Qualified field identifiers written in the record pattern or literal.
    /// * `span` - Enclosing record [`SourceSpan`].
    ///
    /// # Returns
    /// Pair `(winning_owner_stamp, was_disambiguated_warning_emitted)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on fatal disambiguation warnings (`W40`..`W42`).
    pub(super) fn disambiguate_record_field_set(
        &mut self,
        qfields: &[&QualIdent<LowerIdent>],
        span: SourceSpan,
    ) -> OlangResult<(Option<StampId>, bool)> {
        if let Some((winner, outcome)) = self.env.disambiguate_record_fields(
            self.arena,
            qfields,
            self.source_map,
            span,
            self.symbols,
        )? {
            let owner_name = self
                .arena
                .get_type_decl(winner)
                .map_or_else(String::new, |d| d.display_name.clone());
            let first_lbl = qfields.first().map_or("", |qf| qf.name.as_str());
            self.emit_disambiguation_warning(outcome, "field", first_lbl, &owner_name, span)?;
            return Ok((Some(winner), outcome != DisambiguationOutcome::Direct));
        }
        Ok((None, false))
    }

    /// Emits `W9` (`missing-record-field-pattern`) for unbound fields in a closed record pattern.
    ///
    /// # Arguments
    /// * `matched_names` - Set of field labels matched in the pattern.
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `inline_fields` - Optional inline-record [`FieldInfo`] slice.
    /// * `span` - Pattern [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W9` is promoted to a fatal warning-error.
    pub(super) fn emit_missing_record_pat_fields_warning(
        &mut self,
        matched_names: &BTreeSet<String>,
        scrutinee_ty: TypeId,
        inline_fields: Option<&[FieldInfo]>,
        span: SourceSpan,
    ) -> OlangResult<()> {
        let decl_fields: Vec<String> = match inline_fields {
            Some(ifields) => ifields.iter().map(|f| f.name.clone()).collect(),
            None => self
                .head_stamp_of(scrutinee_ty)?
                .into_iter()
                .filter_map(|st| self.arena.get_type_decl(st))
                .flat_map(TypeDeclInfo::record_fields)
                .map(|f| f.name.clone())
                .collect(),
        };
        let missing: Vec<String> = decl_fields
            .into_iter()
            .filter(|df| !matched_names.contains(df))
            .collect();
        if !missing.is_empty() {
            self.emit_warning(
                span,
                OcamlWarningNumber::MISSING_RECORD_FIELD_PATTERN,
                format!(
                    "the following labels are not bound in this record pattern: {}",
                    missing.join(", ")
                ),
            )?;
        }
        Ok(())
    }
}

/// Collects pattern variables bound at different structural paths across `Pattern::Or` alternatives (`W57`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`PatId`].
///
/// # Returns
/// Sorted set of asymmetrically positioned or-pattern variable names.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn collect_asymmetric_or_vars(
    ast: &AstArena,
    pat_id: PatId,
) -> OlangResult<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    collect_asymmetric_or_vars_inner(ast, pat_id, &mut out)?;
    Ok(out)
}

/// Recursive helper collecting asymmetric `Or` pattern variables into `out`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Current [`PatId`].
/// * `out` - Destination variable name set.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn collect_asymmetric_or_vars_inner(
    ast: &AstArena,
    pat_id: PatId,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Or { left, right } => {
            let mut lpaths = BTreeMap::new();
            let mut rpaths = BTreeMap::new();
            collect_pat_var_paths(ast, *left, String::new(), &mut lpaths)?;
            collect_pat_var_paths(ast, *right, String::new(), &mut rpaths)?;
            for (v, lp) in &lpaths {
                if rpaths.get(v) != Some(lp) {
                    out.insert(v.clone());
                }
            }
            collect_asymmetric_or_vars_inner(ast, *left, out)?;
            collect_asymmetric_or_vars_inner(ast, *right, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                collect_asymmetric_or_vars_inner(ast, *p, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_asymmetric_or_vars_inner(ast, *hd, out)?;
                collect_asymmetric_or_vars_inner(ast, *tl, out)?;
            }
            if let Some(a) = arg {
                collect_asymmetric_or_vars_inner(ast, *a, out)?;
            }
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(p) = rf.pat {
                    collect_asymmetric_or_vars_inner(ast, p, out)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for p in elems {
                collect_asymmetric_or_vars_inner(ast, *p, out)?;
            }
        }
        Pattern::Alias { pat, .. }
        | Pattern::PolyVariant { arg: Some(pat), .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat)
        | Pattern::Open { pat, .. }
        | Pattern::Attributed { pat, .. } => collect_asymmetric_or_vars_inner(ast, *pat, out)?,
        Pattern::Effect { eff_pat, cont_pat } => {
            collect_asymmetric_or_vars_inner(ast, *eff_pat, out)?;
            collect_asymmetric_or_vars_inner(ast, *cont_pat, out)?;
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}

/// Records the structural access path of each variable bound in `pat_id` (`"tup0"`, `"ctor:Some"`, etc.).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Current [`PatId`].
/// * `prefix` - Structural path prefix.
/// * `paths` - Destination `var_name -> path` map.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn collect_pat_var_paths(
    ast: &AstArena,
    pat_id: PatId,
    prefix: String,
    paths: &mut BTreeMap<String, String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Var(vn) => {
            paths.insert(value_name_key(vn), prefix);
        }
        Pattern::Alias { pat, alias } => {
            paths.insert(alias.as_str().to_owned(), prefix.clone());
            collect_pat_var_paths(ast, *pat, prefix, paths)?;
        }
        Pattern::Tuple { items, .. } => {
            for (i, (_, p)) in items.iter().enumerate() {
                collect_pat_var_paths(ast, *p, format!("{prefix}.t{i}"), paths)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => match ctor {
            ConstructorHead::Nil => {}
            ConstructorHead::Cons(hd, tl) => {
                collect_pat_var_paths(ast, *hd, format!("{prefix}.hd"), paths)?;
                collect_pat_var_paths(ast, *tl, format!("{prefix}.tl"), paths)?;
            }
            ConstructorHead::Named(qc) => {
                if let Some(a) = arg {
                    collect_pat_var_paths(
                        ast,
                        *a,
                        format!("{prefix}.c:{}", qc.name.as_str()),
                        paths,
                    )?;
                }
            }
        },
        Pattern::PolyVariant {
            tag,
            arg: Some(sub),
        } => {
            collect_pat_var_paths(ast, *sub, format!("{prefix}.pv:{}", tag.as_str()), paths)?;
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                let fp = format!("{prefix}.f:{}", rf.field.name.as_str());
                if let Some(sub) = rf.pat {
                    collect_pat_var_paths(ast, sub, fp, paths)?;
                } else {
                    paths.insert(rf.field.name.as_str().to_owned(), fp);
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for (i, p) in elems.iter().enumerate() {
                collect_pat_var_paths(ast, *p, format!("{prefix}.a{i}"), paths)?;
            }
        }
        Pattern::Or { left, .. } => collect_pat_var_paths(ast, *left, prefix, paths)?,
        Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => collect_pat_var_paths(ast, *pat, prefix, paths)?,
        Pattern::Lazy(pat) => collect_pat_var_paths(ast, *pat, format!("{prefix}.lazy"), paths)?,
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}
