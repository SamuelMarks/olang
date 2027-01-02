// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core expression dispatch, constants, identifiers, sequences, loops, coercions, and object sends.

use super::TypeChecker;
use super::expr_control_effects::MatchArmContext;
use super::standards_and_diag::{diverging_scheme_arity, extract_tailcall_bool_payload};
use crate::classes::check_immediate_object;
use crate::classes::check_new_instance;
use crate::classes::check_subtype;
use crate::format_gadt::extract_expected_format6;
use crate::format_gadt::synthesize_format6_gadt;
use crate::gadts::check_no_scope_escape;
use crate::modules::check_mod_expr;
use crate::ocaml55_typing::check_array_expr;
use crate::ocaml55_typing::check_atomic_loc_expr;
use crate::ocaml55_typing::check_let_local_item;
use crate::resolve::Namespace;
use crate::resolve::SymbolTable;
use crate::resolve::value_name_key;
use crate::types::ObjMethodEntry;
use crate::types::ObjRowState;
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::is_unifiable_speculative;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::PackageType;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::ValueName;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::ModExprId;
use olang_types::compiler::TypeExprId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;

impl TypeChecker<'_> {
    /// Checks a surface [`Constant`] against an optional `expected` [`TypeId`], synthesizing
    /// compile-time `CamlinternalFormatBasics` GADT AST trees for `format6` literals.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`] for recording [`Self::format_gadt_ast`].
    /// * `c` - Surface [`Constant`].
    /// * `expected` - Optional expected [`TypeId`] from an enclosing call or annotation.
    /// * `span` - Constant [`SourceSpan`].
    ///
    /// # Returns
    /// Elaborated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::FormatStringInvalid`] on malformed format specifiers or [`OlangError`] on invalid handles.
    pub(super) fn check_constant_expr(
        &mut self,
        expr_id: ExprId,
        c: &Constant,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let fmt_bytes: Option<&[u8]> = match c {
            Constant::String(bytes) => Some(bytes.as_slice()),
            Constant::RawString { body, .. } => Some(body.as_bytes()),
            Constant::Int(_, _)
            | Constant::Float(_)
            | Constant::Char(_)
            | Constant::Bool(_)
            | Constant::Unit => None,
        };
        if let (Some(bytes), Some(exp_ty)) = (fmt_bytes, expected)
            && let Some(shape) = extract_expected_format6(self.arena, exp_ty)?
        {
            let (fmt_ty, gadt_node) = synthesize_format6_gadt(
                self.arena,
                self.level,
                bytes,
                &shape,
                self.source_map,
                span,
            )?;
            self.format_gadt_ast.insert(expr_id, gadt_node);
            return Ok(fmt_ty);
        }
        Ok(self.constant_type(c))
    }
}

impl TypeChecker<'_> {
    /// Dispatches expression type-checking over [`Expr`] variants.
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing [`ExprId`].
    /// * `kind` - Surface [`Expr`].
    /// * `span` - Expression [`SourceSpan`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on semantic errors.
    pub(super) fn check_expr_kind(
        &mut self,
        expr_id: ExprId,
        kind: &Expr,
        span: SourceSpan,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        match kind {
            Expr::Ident(qval) => self.check_ident_expr(qval, span, expected),
            Expr::Constant(c) => self.check_constant_expr(expr_id, c, expected, span),
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => self.check_let_expr(*rec_flag, bindings, *body, expected),
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.check_let_op_expr(let_op, first, ands, *body, span),
            Expr::LetLocalItem { item, body } => {
                check_let_local_item(self, item, *body, expected, span)
            }
            Expr::Function(fn_expr) => self.check_function_expr(fn_expr, expected, span),
            Expr::Apply { func, args } => self.check_apply_expr(*func, args, span),
            Expr::Match { scrutinee, arms } => {
                self.check_match_expr(*scrutinee, arms, expected, span)
            }
            Expr::Try { body, arms } => self.check_try_expr(*body, arms, expected, span),
            Expr::Tuple(items) => self.check_tuple_expr(items, expected, span),
            Expr::Construct { ctor, arg } => self.check_construct_expr(ctor, *arg, expected, span),
            Expr::PolyVariant { tag, arg } => {
                self.check_poly_variant_expr(tag.as_str(), *arg, span)
            }
            Expr::Record { base, fields } => {
                self.check_record_expr(*base, fields, expected, span, None)
            }
            Expr::Field { base, field } => self.check_field_proj_expr(*base, field, span),
            Expr::SetField { base, field, value } => {
                self.check_set_field_expr(*base, field, *value, span)
            }
            Expr::Index {
                bracket,
                op_module_path,
                custom_op,
                base,
                indices,
                assign,
            } => self.check_index_expr(
                expr_id,
                (*bracket, op_module_path.as_ref(), custom_op.as_ref()),
                *base,
                indices,
                *assign,
                span,
            ),
            Expr::AtomicLoc { base, field } => check_atomic_loc_expr(self, *base, field, span),
            Expr::Array { kind, elems } => check_array_expr(self, *kind, elems, expected, span),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.check_if_expr(*cond, *then_br, *else_br, expected, span),
            Expr::Sequence { first, second } => self.check_sequence_expr(*first, *second, expected),
            Expr::While { cond, body } => self.check_while_expr(*cond, *body, span),
            Expr::For {
                var,
                start,
                finish,
                body,
                ..
            } => self.check_for_expr(var.as_ref(), *start, *finish, *body, span),
            Expr::Constraint { expr, ty } => self.check_constraint_expr(*expr, *ty, span),
            Expr::Coerce {
                expr,
                ground,
                target,
            } => self.check_coerce_expr(*expr, *ground, *target, span),
            Expr::SendMethod { recv, method_name } => {
                self.check_send_method_expr(*recv, method_name.as_str(), span)
            }
            Expr::NewInstance(qcls) => check_new_instance(self, qcls, span),
            Expr::SetInstVar { name, value } => {
                self.check_set_inst_var_expr(name.as_str(), *value, span)
            }
            Expr::CloneObject(updates) => self.check_clone_object_expr(updates, span),
            Expr::ImmediateObject(obody) => check_immediate_object(self, obody, span),
            Expr::PackModule { expr, sig_ty } => {
                self.check_pack_module_expr(*expr, sig_ty.as_ref(), expected, span)
            }
            Expr::Assert(cond) => self.check_assert_expr(*cond, span),
            Expr::Lazy(inner) => self.check_lazy_expr(*inner),
            Expr::Attributed { expr, attr } => self.check_attributed_expr(*expr, attr, expected),
            Expr::Extension { name, payload } => {
                self.check_extension_expr(name.as_str(), payload, span)
            }
        }
    }

    /// Checks a `match scrutinee with | ...` expression, disabling tail-call context when handler arms are present.
    ///
    /// # Arguments
    /// * `scrutinee` - Scrutinee [`ExprId`].
    /// * `arms` - Ordered [`MatchArm`] slice.
    /// * `expected` - Optional expected result [`TypeId`].
    /// * `span` - Match expression [`SourceSpan`].
    ///
    /// # Returns
    /// Unified arm result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on scrutinee, pattern, or arm body type errors.
    pub(super) fn check_match_expr(
        &mut self,
        scrutinee: ExprId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let scrut_ty = self.check_expr_non_tail(scrutinee, None)?;
        let has_handler_arms = arms.iter().any(|arm| {
            self.ast
                .get(arm.pat)
                .is_ok_and(|n| matches!(n.kind, Pattern::Effect { .. } | Pattern::Exception(_)))
        });
        let saved_tail = self.in_tail_position;
        if has_handler_arms {
            self.in_tail_position = false;
        }
        let res = self.check_match_arms(scrut_ty, arms, expected, span, MatchArmContext::MatchExpr);
        self.in_tail_position = saved_tail;
        res
    }

    /// Checks an imperative sequence `first; second`, emitting statement warnings on `first`.
    ///
    /// # Arguments
    /// * `first` - Left-hand side statement [`ExprId`].
    /// * `second` - Continuation [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for `second`.
    ///
    /// # Returns
    /// Inferred [`TypeId`] of `second`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on sub-expression errors or fatal statement warnings.
    pub(super) fn check_sequence_expr(
        &mut self,
        first: ExprId,
        second: ExprId,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let first_span = self.ast.get(first)?.span;
        let first_ty = self.check_expr_non_tail(first, None)?;
        self.check_statement_warnings(first, first_ty, first_span, true)?;
        self.check_expr(second, expected)
    }

    /// Checks `expr [@attr]`, enforcing `W51` (`wrong-tailcall-expectation`), `W53`
    /// (`misplaced-attribute`), `W54` (`duplicated-attribute`), and scoped `[@warning]` / `[@alert]`.
    ///
    /// # Arguments
    /// * `expr` - Inner [`ExprId`].
    /// * `attr` - Attached [`Attribute`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] of `expr`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner expression errors or fatal warnings.
    pub(super) fn check_attributed_expr(
        &mut self,
        expr: ExprId,
        attr: &Attribute,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let mut chain_attrs = vec![attr.clone()];
        let mut inner = expr;
        while let Expr::Attributed {
            expr: next_e,
            attr: next_a,
        } = self.ast.get(inner)?.kind.clone()
        {
            chain_attrs.push(next_a);
            inner = next_e;
        }
        let inner_kind = &self.ast.get(inner)?.kind;
        let inner_is_apply = matches!(inner_kind, Expr::Apply { .. });
        let inner_is_callee = matches!(inner_kind, Expr::Ident(_) | Expr::Field { .. });
        let allowed: &[&str] = if inner_is_apply {
            &[
                "tailcall",
                "tail_mod_cons",
                "inlined",
                "specialised",
                "poll",
            ]
        } else if inner_is_callee {
            &[
                "tailcall",
                "tail_mod_cons",
                "inline",
                "inlined",
                "specialise",
                "specialised",
                "local",
                "poll",
                "cold",
            ]
        } else {
            &["inline", "specialise", "local", "poll", "cold"]
        };
        self.validate_builtin_attributes(&chain_attrs, allowed)?;

        let in_tail = self.in_tail_position;
        self.with_scoped_warning_attrs(&chain_attrs, |tc| {
            if inner_is_apply {
                for a in &chain_attrs {
                    if matches!(a.name.as_str(), "tailcall" | "ocaml.tailcall") {
                        let expect_tail = extract_tailcall_bool_payload(tc.ast, &a.payload);
                        if expect_tail != in_tail {
                            tc.emit_warning(
                                a.span,
                                OcamlWarningNumber::WRONG_TAILCALL_EXPECTATION,
                                if expect_tail {
                                    "expected tailcall, but this call is not in tail position."
                                } else {
                                    "expected non-tailcall, but this call is in tail position."
                                },
                            )?;
                        }
                    }
                }
            }
            tc.check_expr(inner, expected)
        })
    }

    /// Emits statement-context warnings `W21` (`nonreturning-statement`), `W5`
    /// (`ignored-partial-application`), and `W10` (`non-unit-statement`).
    ///
    /// # Arguments
    /// * `stmt_expr` - Evaluated statement [`ExprId`].
    /// * `stmt_ty` - Inferred statement [`TypeId`].
    /// * `stmt_span` - Statement [`SourceSpan`].
    /// * `is_sequence_lhs` - `true` when `stmt_expr` precedes `; second` (`W21` + `W10` apply).
    ///
    /// # Errors
    /// Returns [`OlangError`] if a triggered warning is promoted to fatal.
    pub(super) fn check_statement_warnings(
        &mut self,
        stmt_expr: ExprId,
        stmt_ty: TypeId,
        stmt_span: SourceSpan,
        is_sequence_lhs: bool,
    ) -> OlangResult<()> {
        if is_sequence_lhs && self.expr_definitely_diverges(stmt_expr)? {
            self.emit_warning(
                stmt_span,
                OcamlWarningNumber::NONRETURNING_STATEMENT,
                "this statement never returns (or has an unsound type.).",
            )?;
            return Ok(());
        }
        let head = self.arena.peel_head_type(stmt_ty);
        let node = self.arena.get(head)?.clone();
        if matches!(node, Ty::Arrow { .. } | Ty::ModArrow { .. }) {
            return self.emit_warning(
                stmt_span,
                OcamlWarningNumber::IGNORED_PARTIAL_APPLICATION,
                "this function application is partial, maybe some arguments are missing.",
            );
        }
        if is_sequence_lhs {
            let unit_ty = self.arena.alloc(Ty::Prim(PrimTy::Unit));
            if is_unifiable_speculative(self.arena, stmt_ty, unit_ty, UnifyMode::Standard) {
                let site = span_to_site(self.source_map, stmt_span);
                let _ = unify(self.arena, stmt_ty, unit_ty, UnifyMode::Standard, &site);
            } else {
                self.emit_warning(
                    stmt_span,
                    OcamlWarningNumber::NON_UNIT_STATEMENT,
                    "this expression should have type unit.",
                )?;
            }
        }
        Ok(())
    }

    /// Reports whether `expr_id` statically diverges with a polymorphic unconstrained return type
    /// (`assert false`, or full application of `raise` / `failwith` / `invalid_arg` / `exit`).
    ///
    /// # Arguments
    /// * `expr_id` - Candidate [`ExprId`].
    ///
    /// # Returns
    /// `Ok(true)` if `expr_id` is a diverging statement/callee.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid AST handles.
    pub(super) fn expr_definitely_diverges(&mut self, expr_id: ExprId) -> OlangResult<bool> {
        let mut cur = expr_id;
        while let Expr::Attributed { expr: inner, .. } | Expr::Constraint { expr: inner, .. } =
            self.ast.get(cur)?.kind.clone()
        {
            cur = inner;
        }
        match self.ast.get(cur)?.kind.clone() {
            Expr::Assert(cond) => Ok(matches!(
                self.ast.get(cond)?.kind,
                Expr::Constant(Constant::Bool(BoolLit::False))
            )),
            Expr::Apply { func, args } => {
                if let Expr::Ident(qval) = self.ast.get(func)?.kind.clone() {
                    let mut scratch = SymbolTable::new();
                    let dummy_span = self.ast.get(func)?.span;
                    let scheme = self.env.resolve_value(
                        self.arena,
                        &qval,
                        self.source_map,
                        dummy_span,
                        &mut scratch,
                    )?;
                    if let Some(arity) = diverging_scheme_arity(self.arena, &scheme)? {
                        return Ok(args.len() >= arity);
                    }
                }
                Ok(false)
            }
            Expr::Ident(_)
            | Expr::Constant(_)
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
            | Expr::Lazy(_)
            | Expr::Extension { .. }
            | Expr::Attributed { .. } => Ok(false),
        }
    }
}

impl TypeChecker<'_> {
    /// Checks a value identifier reference `qval`, instantiating outer schemes and `Ty::Poly` parameters.
    ///
    /// # Arguments
    /// * `qval` - Qualified [`ValueName`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Instantiated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if unbound.
    pub(super) fn check_ident_expr(
        &mut self,
        qval: &QualIdent<ValueName>,
        span: SourceSpan,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let scheme =
            self.env
                .resolve_value(self.arena, qval, self.source_map, span, self.symbols)?;
        let key = value_name_key(&qval.name);
        self.check_and_emit_item_alerts(Namespace::Value, qval.module_path.as_ref(), &key, span)?;
        let inst = self.arena.instantiate(&scheme, self.level)?;
        let root = self.arena.repr(inst)?;
        if let Ty::Poly(inner_poly) = self.arena.get(root)?.clone() {
            let keep_poly = if let Some(exp) = expected {
                let eroot = self.arena.repr(exp)?;
                matches!(self.arena.get(eroot)?, Ty::Poly(_))
            } else {
                false
            };
            if !keep_poly {
                return self.arena.instantiate(&inner_poly, self.level);
            }
        }
        Ok(inst)
    }

    /// Checks a `let [rec] ... in body` expression.
    ///
    /// # Arguments
    /// * `rec_flag` - `Recursive` vs `NonRecursive`.
    /// * `bindings` - [`LetBinding`] slice.
    /// * `body` - Continuation [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    ///
    /// # Returns
    /// Body [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on binding or body errors.
    pub(super) fn check_let_expr(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
        body: ExprId,
        expected: Option<TypeId>,
    ) -> OlangResult<TypeId> {
        let pat_depth = self.scope_depth.saturating_add(1);
        self.env.push_scope();
        let saved_tail = self.in_tail_position;
        self.in_tail_position = false;
        let bind_res = self.check_let_bindings_detailed(rec_flag, bindings);
        self.in_tail_position = saved_tail;
        let (_, sym_records) = match bind_res {
            Ok(pair) => pair,
            Err(err) => {
                self.env.pop_scope();
                return Err(err);
            }
        };
        let pre_counts: Vec<usize> = sym_records
            .iter()
            .map(|rec| self.symbols.ref_count_for(rec.sym))
            .collect();
        let res = self.check_expr(body, expected);
        self.env.pop_scope();
        let body_ty = res?;
        for (rec, before) in sym_records.into_iter().zip(pre_counts) {
            if !rec.name.starts_with('_') && self.symbols.ref_count_for(rec.sym) == before {
                let bname = rec.name;
                let bspan = rec.span;
                self.with_scoped_warning_attrs(&rec.attrs, |tc| {
                    tc.emit_warning(
                        bspan,
                        OcamlWarningNumber::UNUSED_VAR,
                        format!("unused variable {bname}."),
                    )
                })?;
            }
        }
        check_no_scope_escape(
            self.arena,
            body_ty,
            pat_depth,
            self.source_map,
            self.ast.get(body)?.span,
        )?;
        Ok(body_ty)
    }

    /// Checks `try body with arms`.
    ///
    /// # Arguments
    /// * `body` - Protected [`ExprId`].
    /// * `arms` - Exception [`MatchArm`] slice.
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Unified result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on mismatch.
    pub(super) fn check_try_expr(
        &mut self,
        body: ExprId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let body_ty = self.check_expr_non_tail(body, expected)?;
        let exn_ty = self.arena.alloc(Ty::Prim(PrimTy::Exn));
        let arm_ty =
            self.check_match_arms(exn_ty, arms, Some(body_ty), span, MatchArmContext::TryWith)?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, arm_ty, body_ty, UnifyMode::Standard, &site)?;
        Ok(body_ty)
    }

    /// Checks `(expr : ty)` type constraint expressions.
    ///
    /// # Arguments
    /// * `expr` - Constrained [`ExprId`].
    /// * `ty` - Annotation [`TypeExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Annotation [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on type mismatch.
    pub(super) fn check_constraint_expr(
        &mut self,
        expr: ExprId,
        ty: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let annot = self.lower_type_expr(ty)?;
        let actual = self.check_expr(expr, Some(annot))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, actual, annot, UnifyMode::Standard, &site)?;
        Ok(annot)
    }

    /// Checks `(expr [: ground] :> target)` explicit subtyping coercions.
    ///
    /// # Arguments
    /// * `expr` - Coerced [`ExprId`].
    /// * `ground` - Optional ground [`TypeExprId`].
    /// * `target` - Target supertype [`TypeExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Target [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `expr` is not a subtype of `target`.
    pub(super) fn check_coerce_expr(
        &mut self,
        expr: ExprId,
        ground: Option<TypeExprId>,
        target: TypeExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        let actual = self.check_expr(expr, None)?;
        if let Some(gid) = ground {
            let gty = self.lower_type_expr(gid)?;
            unify(self.arena, actual, gty, UnifyMode::Standard, &site)?;
        }
        let tty = self.lower_type_expr(target)?;
        check_subtype(self.arena, actual, tty, &site)?;
        Ok(tty)
    }

    /// Checks `{< f = v >}` functional object cloning expressions.
    ///
    /// # Arguments
    /// * `updates` - `(LowerIdent, ExprId)` slice.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Enclosing `self` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on instance variable type mismatch.
    pub(super) fn check_clone_object_expr(
        &mut self,
        updates: &[(LowerIdent, ExprId)],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let Some(self_ty) = self.active_self_ty else {
            return Err(crate::resolve::name_err(
                self.source_map,
                span,
                "{< ... >}",
                "ivar",
                "functional object copy '{< ... >}' is only valid inside a class or object body",
            ));
        };
        let site = span_to_site(self.source_map, span);
        for (iname, uexpr) in updates {
            let Some((ivar_ty, _, _)) = self.env.lookup_inst_var(iname.as_str()) else {
                return Err(crate::resolve::name_err(
                    self.source_map,
                    span,
                    iname.as_str(),
                    "ivar",
                    "unbound instance variable in '{< ... >}' functional object copy",
                ));
            };
            let uty = self.check_expr(*uexpr, Some(ivar_ty))?;
            unify(self.arena, uty, ivar_ty, UnifyMode::Standard, &site)?;
        }
        Ok(self_ty)
    }

    /// Checks `assert cond` (`assert false` diverges with polymorphic `'a`, else returns `unit`).
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `'a` for `assert false` or `unit`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cond` is not `bool`.
    pub(super) fn check_assert_expr(
        &mut self,
        cond: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr(cond, Some(bty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &site)?;
        if matches!(
            self.ast.get(cond)?.kind,
            Expr::Constant(Constant::Bool(BoolLit::False))
        ) {
            return Ok(self.arena.fresh_var(self.level).1);
        }
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `lazy inner` expressions (`'a lazy_t`).
    ///
    /// # Arguments
    /// * `inner` - Thunk [`ExprId`].
    ///
    /// # Returns
    /// `'a lazy_t` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on inner expression errors.
    pub(super) fn check_lazy_expr(&mut self, inner: ExprId) -> OlangResult<TypeId> {
        let vty = self.check_expr(inner, None)?;
        Ok(self.arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LAZY_T,
            display_name: String::from("lazy_t"),
            args: vec![vty],
        }))
    }

    /// Checks `while cond do body done` loop expressions.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `cond` does not unify with `bool`.
    pub(super) fn check_while_expr(
        &mut self,
        cond: ExprId,
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr_non_tail(cond, Some(bty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &site)?;
        let body_span = self.ast.get(body)?.span;
        let body_ty = self.check_expr_non_tail(body, None)?;
        self.check_statement_warnings(body, body_ty, body_span, false)?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `for var = start to/downto finish do body done` loop expressions.
    ///
    /// # Arguments
    /// * `var` - Optional loop index [`LowerIdent`].
    /// * `start` - Lower/initial bound [`ExprId`].
    /// * `finish` - Upper/terminal bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if bounds do not unify with `int`.
    pub(super) fn check_for_expr(
        &mut self,
        var: Option<&LowerIdent>,
        start: ExprId,
        finish: ExprId,
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let ity = self.arena.alloc(Ty::Prim(PrimTy::Int));
        let sty = self.check_expr_non_tail(start, Some(ity))?;
        let fty = self.check_expr_non_tail(finish, Some(ity))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, sty, ity, UnifyMode::Standard, &site)?;
        unify(self.arena, fty, ity, UnifyMode::Standard, &site)?;
        self.env.push_scope();
        let loop_var_sym = if let Some(v) = var {
            let scheme = TypeScheme::mono(ity);
            let sym = self.symbols.record_def(
                Namespace::Value,
                v.as_str(),
                Some(self.source_map.resolve_offset(span.start())),
                Some(scheme.clone()),
            );
            self.env.insert_value(v.as_str(), scheme, Some(sym));
            Some((v.as_str().to_owned(), sym))
        } else {
            None
        };
        let body_span = self.ast.get(body)?.span;
        let res = self.check_expr_non_tail(body, None);
        self.env.pop_scope();
        let body_ty = res?;
        self.check_statement_warnings(body, body_ty, body_span, false)?;
        if let Some((vname, vsym)) = loop_var_sym
            && !vname.starts_with('_')
            && !self.symbols.is_referenced(vsym)
        {
            self.emit_warning(
                span,
                OcamlWarningNumber::UNUSED_FOR_INDEX,
                format!("unused for-loop index {vname}."),
            )?;
        }
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `recv#method_name` object method dispatch.
    ///
    /// # Arguments
    /// * `recv` - Receiver [`ExprId`].
    /// * `method_name` - Method identifier.
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// Method return [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `recv` lacks `method_name`.
    pub(super) fn check_send_method_expr(
        &mut self,
        recv: ExprId,
        method_name: &str,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let checked_recv_ty = self.check_expr(recv, None)?;
        let recv_ty = if let Some((self_names, internal_ty)) = &self.active_internal_self
            && let Expr::Ident(qv) = &self.ast.get(recv)?.kind
            && qv.module_path.is_none()
            && self_names.contains(&value_name_key(&qv.name))
        {
            *internal_ty
        } else {
            checked_recv_ty
        };
        let (_, res_ty) = self.arena.fresh_var(self.level);
        let mut req = BTreeMap::new();
        req.insert(
            method_name.to_owned(),
            ObjMethodEntry {
                ty: res_ty,
                visibility: PrivateFlag::Public,
            },
        );
        let (_, req_obj) = self.arena.alloc_obj_row(ObjRowState {
            methods: req,
            open_flag: ClosedFlag::Open,
            row_tail: None,
            link: None,
            level: self.level,
        });
        let site = span_to_site(self.source_map, span);
        unify(self.arena, recv_ty, req_obj, UnifyMode::Standard, &site)?;
        let resolved_res = self.arena.repr(res_ty)?;
        if let Ty::Poly(scheme) = self.arena.get(resolved_res)?.clone() {
            return self.arena.instantiate(&scheme, self.level);
        }
        Ok(res_ty)
    }

    /// Checks `ivar <- value` mutable object instance variable mutation.
    ///
    /// # Arguments
    /// * `name` - Instance variable name.
    /// * `value` - Assigned [`ExprId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// `unit` [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `name` is unbound or immutable.
    pub(super) fn check_set_inst_var_expr(
        &mut self,
        name: &str,
        value: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let Some((ivar_ty, mf, _)) = self.env.lookup_inst_var(name) else {
            return Err(crate::resolve::name_err(
                self.source_map,
                span,
                name,
                "ivar",
                "unbound instance variable",
            ));
        };
        if mf == MutableFlag::Immutable {
            let loc = self.source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: String::from("mutable instance variable"),
                actual_ty: name.to_owned(),
                detail: String::from("cannot mutate immutable instance variable"),
            });
        }
        let vty = self.check_expr(value, Some(ivar_ty))?;
        let site = span_to_site(self.source_map, span);
        unify(self.arena, vty, ivar_ty, UnifyMode::Standard, &site)?;
        Ok(self.arena.alloc(Ty::Prim(PrimTy::Unit)))
    }

    /// Checks `(module M [: S])` first-class module packing.
    ///
    /// # Arguments
    /// * `expr` - Packed [`olang_types::compiler::ModExprId`].
    /// * `sig_ty` - Optional [`PackageType`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - [`SourceSpan`].
    ///
    /// # Returns
    /// [`Ty::Package`] [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on signature mismatch.
    pub(super) fn check_pack_module_expr(
        &mut self,
        expr: ModExprId,
        sig_ty: Option<&PackageType>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (_, impl_sig, _) = check_mod_expr(self, expr)?;
        if let Some(pkg) = sig_ty {
            let (pkg_ty, sig_id) = self.lower_package_type_with_sig(pkg, span)?;
            let _ = crate::modules::check_sig_subsumption(self, impl_sig, sig_id, span)?;
            return Ok(pkg_ty);
        }
        if let Some(exp_ty) = expected {
            let root = self.arena.repr(exp_ty)?;
            if let Ty::Package {
                sig_id,
                constraints,
                ..
            } = self.arena.get(root)?.clone()
            {
                let refined_sig = crate::modules::apply_package_constraints_to_sig(
                    self.arena,
                    sig_id,
                    &constraints,
                )?;
                let _ = crate::modules::check_sig_subsumption(self, impl_sig, refined_sig, span)?;
                return Ok(root);
            }
        }
        Ok(self.arena.alloc(Ty::Package {
            sig_name: String::from("$anon"),
            sig_id: impl_sig,
            constraints: Vec::new(),
        }))
    }
}

impl TypeChecker<'_> {
    /// Checks `if cond then then_br [else else_br]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - `then` [`ExprId`].
    /// * `else_br` - Optional `else` [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Conditional [`SourceSpan`].
    ///
    /// # Returns
    /// Branch result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on non-`bool` condition or mismatched branches.
    pub(super) fn check_if_expr(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let bty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
        let cty = self.check_expr_non_tail(cond, Some(bty))?;
        let csite = span_to_site(self.source_map, self.ast.get(cond)?.span);
        unify(self.arena, cty, bty, UnifyMode::Standard, &csite)?;
        if let Some(ebr) = else_br {
            let t_ty = self.check_expr(then_br, expected)?;
            let e_ty = self.check_expr(ebr, Some(t_ty))?;
            let esite = span_to_site(self.source_map, self.ast.get(ebr)?.span);
            unify(self.arena, e_ty, t_ty, UnifyMode::Standard, &esite)?;
            Ok(t_ty)
        } else {
            let uty = self.arena.alloc(Ty::Prim(PrimTy::Unit));
            let t_ty = self.check_expr(then_br, Some(uty))?;
            let site = span_to_site(self.source_map, span);
            unify(self.arena, t_ty, uty, UnifyMode::Standard, &site)?;
            Ok(uty)
        }
    }
}
