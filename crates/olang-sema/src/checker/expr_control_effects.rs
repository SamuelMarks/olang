// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Let bindings, `function`/`match` arms, deep/shallow effect handlers, `let*` ops, and `@tail_mod_cons`.

use super::expr_apply::peel_arrow_codomain;
use super::let_and_rec::{ensure_unique_group_var, record_covered_arm_ctor, verify_let_rec_safety};
use super::pat_typing::collect_asymmetric_or_vars;
use super::standards_and_diag::collect_pattern_attrs;
use super::{BoundVarSymbol, LetBindingGroupOutput, LetGroupAcc, PatBindings, TypeChecker};
use crate::classes::check_subtype;
use crate::gadts::bind_locally_abstract_types_at_level;
use crate::gadts::check_no_scope_escape;
use crate::gadts::verify_refutation_clause;
use crate::ocaml55_typing::has_attr_named;
use crate::patterns::analyze_match_arms;
use crate::resolve::Namespace;
use crate::resolve::arr;
use crate::resolve::arr2;
use crate::types::PrimTy;
use crate::types::Ty;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::unify::UnifyMode;
use crate::unify::classify_expansiveness;
use crate::unify::generalize;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::ast::AstArena;
use olang_syntax::ast::Attribute;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::LetOpBinding;
use olang_syntax::ast::LetTypeConstraint;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::ValueName;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::ExprId;
use olang_types::compiler::OperatorIdent;
use olang_types::compiler::SymbolId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Syntactic construct enclosing a [`MatchArm`] list (`match`, `function`, or `try`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatchArmContext {
    /// `match scrutinee with | ...` (allows value, `exception`, and OCaml 5.3+ `effect` arms).
    MatchExpr,
    /// `function | ...` (allows value and `exception` arms; rejects OCaml 5.3+ `effect` patterns).
    FunctionCases,
    /// `try body with | ...` (allows exception value patterns and OCaml 5.3+ `effect` arms; rejects `exception p`).
    TryWith,
}

/// Validates OCaml 5.5.2 syntactic placement rules for `exception` and `effect` arm patterns.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] used to resolve diagnostic line and column coordinates.
/// * `arm_ctx` - Enclosing [`MatchArmContext`] (`MatchExpr`, `FunctionCases`, or `TryWith`).
/// * `pat_kind` - Top-level arm [`Pattern`] kind.
/// * `span` - Pattern [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] when `exception p` appears in `try ... with` or when
/// `effect p, k` appears in `function | ...`.
fn validate_arm_pattern_context(
    source_map: &SourceMap,
    arm_ctx: MatchArmContext,
    pat_kind: &Pattern,
    span: SourceSpan,
) -> OlangResult<()> {
    let reason = match pat_kind {
        Pattern::Exception(_) => match arm_ctx {
            MatchArmContext::MatchExpr | MatchArmContext::FunctionCases => None,
            MatchArmContext::TryWith => Some("exception patterns are not allowed in this position"),
        },
        Pattern::Effect { .. } => match arm_ctx {
            MatchArmContext::MatchExpr | MatchArmContext::TryWith => None,
            MatchArmContext::FunctionCases => {
                Some("effect patterns must be at the top level of a match or try case")
            }
        },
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
        | Pattern::Constraint { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Open { .. }
        | Pattern::Attributed { .. }
        | Pattern::Extension { .. } => None,
    };
    if let Some(msg) = reason {
        let loc = source_map.resolve_offset(span.start());
        return Err(OlangError::PatternCheck {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            reason: String::from(msg),
        });
    }
    Ok(())
}

impl TypeChecker<'_> {
    /// Checks a `let [rec] b1 and b2` binding group, returning generalized `(name, TypeScheme)` pairs.
    ///
    /// # Arguments
    /// * `rec_flag` - `NonRecursive` vs `Recursive`.
    /// * `bindings` - [`LetBinding`] slice.
    ///
    /// # Returns
    /// Vector of `(bound_name, generalized_scheme)` pairs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on ill-typed bindings, unsafe `let rec` cycles, or escaping GADT skolems.
    pub fn check_let_bindings(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, TypeScheme)>> {
        let (evaluated, _) = self.check_let_bindings_detailed(rec_flag, bindings)?;
        Ok(evaluated)
    }

    /// Checks a `let [rec] b1 and b2` binding group, returning both generalized `(name, TypeScheme)`
    /// pairs and [`BoundVarSymbol`] records for `W26`/`W32`/`W39`.
    ///
    /// # Arguments
    /// * `rec_flag` - `NonRecursive` vs `Recursive`.
    /// * `bindings` - [`LetBinding`] slice.
    ///
    /// # Returns
    /// Pair `(generalized_schemes, bound_symbol_records)`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on ill-typed bindings, unsafe `let rec` cycles, or escaping GADT skolems.
    pub fn check_let_bindings_detailed(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<LetBindingGroupOutput> {
        let outer_lvl = self.level;
        let inner_lvl = outer_lvl.next_nested();
        let pre_slots = if rec_flag == RecFlag::Recursive {
            self.prebind_recursive_let_slots(bindings, inner_lvl, outer_lvl)?
        } else {
            Vec::new()
        };

        let mut acc = LetGroupAcc {
            group_seen: BTreeSet::new(),
            evaluated: Vec::with_capacity(bindings.len()),
            sym_records: Vec::new(),
        };
        for (idx, b) in bindings.iter().enumerate() {
            self.validate_builtin_attributes(
                &b.attrs,
                &[
                    "inline",
                    "specialise",
                    "local",
                    "poll",
                    "cold",
                    "tail_mod_cons",
                ],
            )?;
            let mut combined_attrs = b.attrs.clone();
            combined_attrs.extend(collect_pattern_attrs(self.ast, b.pat)?);

            self.level = inner_lvl;
            self.type_var_env.clear();
            let rhs_ty =
                self.with_scoped_warning_attrs(&combined_attrs, |tc| tc.check_single_let_rhs(b))?;
            self.level = outer_lvl;

            if bindings.len() == 1
                && has_attr_named(&b.attrs, "tail_mod_cons")
                && !expr_has_tmc_constructor_call(self.ast, b.expr)?
            {
                self.with_scoped_warning_attrs(&combined_attrs, |tc| {
                    tc.emit_warning(
                        b.span,
                        OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
                        "unused [@tail_mod_cons] attribute: no tail-modulo-cons constructor application found.",
                    )
                })?;
            }

            self.commit_let_binding_vars(b, &combined_attrs, rhs_ty, pre_slots.get(idx), &mut acc)?;
        }
        if rec_flag == RecFlag::Recursive {
            verify_let_rec_safety(
                self.ast,
                self.arena,
                &self.expr_types,
                bindings,
                self.source_map,
            )?;
            let any_self_ref = acc
                .sym_records
                .iter()
                .any(|rec| self.symbols.is_referenced(rec.sym));
            if !any_self_ref
                && let Some(first_rec) = acc.sym_records.first().cloned()
                && !first_rec.name.starts_with('_')
            {
                self.with_scoped_warning_attrs(&first_rec.attrs, |tc| {
                    tc.emit_warning(
                        first_rec.span,
                        OcamlWarningNumber::UNUSED_REC_FLAG,
                        format!("unused rec flag on '{}'.", first_rec.name),
                    )
                })?;
            }
        }
        Ok((acc.evaluated, acc.sym_records))
    }

    /// Generalizes and commits all pattern-bound variables of a single [`LetBinding`] into `acc`.
    ///
    /// # Arguments
    /// * `b` - Evaluated [`LetBinding`].
    /// * `combined_attrs` - Combined binding and pattern [`Attribute`]s.
    /// * `rhs_ty` - Inferred right-hand-side [`TypeId`].
    /// * `pre_slot` - Optional pre-bound recursive `(PatBindings, Option<TypeScheme>)` slot.
    /// * `acc` - Group accumulator receiving generalized schemes and symbol records.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on pattern mismatch, duplicate group variables, or unification failure.
    pub(super) fn commit_let_binding_vars(
        &mut self,
        b: &LetBinding,
        combined_attrs: &[Attribute],
        rhs_ty: TypeId,
        pre_slot: Option<&(PatBindings, Option<TypeScheme>)>,
        acc: &mut LetGroupAcc,
    ) -> OlangResult<()> {
        let outer_lvl = self.level;
        let inner_lvl = outer_lvl.next_nested();
        let exp = classify_expansiveness(
            self.ast,
            self.arena,
            &self.expr_types,
            b.expr,
            !b.params.is_empty(),
        )?;
        if let Some((pb, Some(poly_scheme))) = pre_slot {
            for (name, &(_, sym)) in &pb.vars {
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    poly_scheme.clone(),
                    acc,
                )?;
            }
        } else if let Some((pb, None)) = pre_slot {
            let site = span_to_site(self.source_map, b.span);
            if let Some((_, &(slot_ty, _))) = pb.vars.iter().next() {
                unify(self.arena, rhs_ty, slot_ty, UnifyMode::Standard, &site)?;
            }
            for (name, &(vty, sym)) in &pb.vars {
                let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    scheme,
                    acc,
                )?;
            }
        } else {
            let saved_depth = self.scope_depth;
            self.scope_depth = saved_depth.saturating_add(1);
            self.level = inner_lvl;
            let pat_res = self.check_pattern(b.pat, rhs_ty, None);
            self.level = outer_lvl;
            self.scope_depth = saved_depth;
            let pb = pat_res?;
            for (name, &(vty, sym)) in &pb.vars {
                let scheme = generalize(self.arena, vty, outer_lvl, exp)?;
                self.record_generalized_let_var(
                    b,
                    combined_attrs,
                    (name.as_str(), sym),
                    scheme,
                    acc,
                )?;
            }
        }
        Ok(())
    }

    /// Registers one generalized variable from a [`LetBinding`] in `self.symbols`, `self.env`, and `acc`.
    ///
    /// # Arguments
    /// * `b` - Enclosing [`LetBinding`].
    /// * `combined_attrs` - Combined binding and pattern [`Attribute`]s.
    /// * `var_info` - Pair `(name, sym)` of bound identifier and [`SymbolId`].
    /// * `scheme` - Generalized [`TypeScheme`].
    /// * `acc` - Group accumulator.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `name` duplicates another variable in the same `let ... and ...` group.
    pub(super) fn record_generalized_let_var(
        &mut self,
        b: &LetBinding,
        combined_attrs: &[Attribute],
        var_info: (&str, SymbolId),
        scheme: TypeScheme,
        acc: &mut LetGroupAcc,
    ) -> OlangResult<()> {
        let (name, sym) = var_info;
        ensure_unique_group_var(&mut acc.group_seen, name, self.source_map, b.span)?;
        let alerts = self.collect_item_alerts_and_docs(&b.attrs, Some(name), b.span);
        self.symbols.update_scheme(sym, scheme.clone());
        self.env
            .insert_value(name.to_owned(), scheme.clone(), Some(sym));
        if !alerts.is_empty() {
            self.env
                .insert_alerts(Namespace::Value, name.to_owned(), alerts);
        }
        acc.evaluated.push((name.to_owned(), scheme));
        acc.sym_records.push(BoundVarSymbol {
            name: name.to_owned(),
            sym,
            span: b.span,
            attrs: combined_attrs.to_vec(),
        });
        Ok(())
    }

    /// Pre-binds recursive `let rec` pattern slots (including explicit `'a.` / `type a.` recursion schemes).
    ///
    /// # Arguments
    /// * `bindings` - [`LetBinding`] slice.
    /// * `inner_lvl` - Nested [`TypeLevel`] of the binding group.
    /// * `outer_lvl` - Enclosing [`TypeLevel`].
    ///
    /// # Returns
    /// Pre-bound `(PatBindings, Option<TypeScheme>)` vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid annotations or duplicate pattern variables.
    pub(super) fn prebind_recursive_let_slots(
        &mut self,
        bindings: &[LetBinding],
        inner_lvl: TypeLevel,
        outer_lvl: TypeLevel,
    ) -> OlangResult<Vec<(PatBindings, Option<TypeScheme>)>> {
        let mut pre_slots = Vec::with_capacity(bindings.len());
        self.level = inner_lvl;
        for b in bindings {
            let poly_scheme_opt = match &b.ty_constraint {
                Some(LetTypeConstraint::Poly { vars, ty }) => {
                    self.type_var_env.clear();
                    Some(self.lower_poly_scheme(vars, *ty)?)
                }
                Some(LetTypeConstraint::LocallyAbstract { types, ty }) => {
                    self.type_var_env.clear();
                    self.env.push_scope();
                    let mut qvars = Vec::with_capacity(types.len());
                    for tname in types {
                        let (v, vty) = self.arena.fresh_var(TypeLevel::new(u32::MAX));
                        self.env.insert_rigid_type(tname.as_str(), vty);
                        qvars.push(v);
                    }
                    let bty = self.lower_type_expr(*ty)?;
                    self.env.pop_scope();
                    Some(TypeScheme {
                        vars: qvars,
                        body: bty,
                    })
                }
                _ => None,
            };
            if let Some(scheme) = poly_scheme_opt {
                let pb = self.check_pattern(b.pat, scheme.body, None)?;
                for (name, &(_, sym)) in &pb.vars {
                    self.env
                        .insert_value(name.clone(), scheme.clone(), Some(sym));
                }
                pre_slots.push((pb, Some(scheme)));
                continue;
            }
            let (_, slot_ty) = self.arena.fresh_var(inner_lvl);
            let pb = self.check_pattern(b.pat, slot_ty, None)?;
            self.commit_pat_bindings(&pb);
            pre_slots.push((pb, None));
        }
        self.level = outer_lvl;
        Ok(pre_slots)
    }

    /// Evaluates the parameters, optional constraint, and body of one [`LetBinding`].
    ///
    /// # Arguments
    /// * `b` - Surface [`LetBinding`].
    ///
    /// # Returns
    /// Inferred [`TypeId`] of the entire binding value/function.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on body mismatch or escaping GADT existential skolems.
    pub(super) fn check_single_let_rhs(&mut self, b: &LetBinding) -> OlangResult<TypeId> {
        let saved_depth = self.scope_depth;
        let inner_depth = saved_depth.saturating_add(1);
        self.scope_depth = inner_depth;
        self.env.push_scope();

        if let Some(LetTypeConstraint::LocallyAbstract { types, ty }) = &b.ty_constraint {
            let param_snap = self.arena.snapshot();
            let _ = bind_locally_abstract_types_at_level(
                self.arena,
                self.env,
                types,
                inner_depth,
                self.level,
            );
            let annot_ty = self.lower_type_expr(*ty)?;
            let val_ty = self.check_params_and_body(&b.params, b.expr, Some(annot_ty), b.span)?;
            let site = span_to_site(self.source_map, b.span);
            unify(self.arena, val_ty, annot_ty, UnifyMode::Standard, &site)?;
            self.arena.rollback_skolems_only(param_snap);
            self.env.pop_scope();
            self.scope_depth = saved_depth;
            check_no_scope_escape(
                self.arena,
                val_ty,
                inner_depth,
                self.source_map,
                self.ast.get(b.expr)?.span,
            )?;
            let fresh_out =
                self.arena
                    .unskolemize_locally_abstract(annot_ty, inner_depth, self.level)?;
            return Ok(fresh_out);
        }

        if let Some(LetTypeConstraint::Poly { vars, ty }) = &b.ty_constraint {
            return self.check_poly_constrained_let_rhs(b, vars, *ty, inner_depth, saved_depth);
        }

        let (expected_opt, body_ret_annot) = match &b.ty_constraint {
            Some(LetTypeConstraint::Simple(tid)) if b.params.is_empty() => {
                (Some(self.lower_type_expr(*tid)?), None)
            }
            Some(LetTypeConstraint::Simple(tid)) => (None, Some(*tid)),
            _ => (None, None),
        };
        let param_snap = self.arena.snapshot();
        let val_ty = self.check_params_and_body_with_ret_annot(
            &b.params,
            b.expr,
            expected_opt,
            body_ret_annot,
            b.span,
        )?;
        let final_ty = match &b.ty_constraint {
            Some(LetTypeConstraint::Simple(tid)) => {
                let annot = expected_opt.map_or_else(|| self.lower_type_expr(*tid), Ok)?;
                let site = span_to_site(self.source_map, b.span);
                if b.params.is_empty() {
                    unify(self.arena, val_ty, annot, UnifyMode::Standard, &site)?;
                    annot
                } else {
                    let arrow_cnt = b
                        .params
                        .iter()
                        .filter(|p| !matches!(p, FuncParam::NewType(_)))
                        .count();
                    let ret = peel_arrow_codomain(self.arena, val_ty, arrow_cnt)?;
                    unify(self.arena, ret, annot, UnifyMode::Standard, &site)?;
                    val_ty
                }
            }
            Some(LetTypeConstraint::Coerce { ground, target }) => {
                let site = span_to_site(self.source_map, b.span);
                if let Some(gid) = ground {
                    let gty = self.lower_type_expr(*gid)?;
                    unify(self.arena, val_ty, gty, UnifyMode::Standard, &site)?;
                }
                let tty = self.lower_type_expr(*target)?;
                check_subtype(self.arena, val_ty, tty, &site)?;
                tty
            }
            Some(LetTypeConstraint::Poly { .. } | LetTypeConstraint::LocallyAbstract { .. })
            | None => val_ty,
        };

        self.arena.rollback_skolems_only(param_snap);
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        check_no_scope_escape(
            self.arena,
            final_ty,
            inner_depth,
            self.source_map,
            self.ast.get(b.expr)?.span,
        )?;
        self.arena
            .unskolemize_locally_abstract(final_ty, inner_depth, self.level)
    }

    /// Checks a `let x : 'a. ty = rhs` explicitly polymorphic `let` right-hand side against rigid skolems.
    ///
    /// # Arguments
    /// * `b` - Surface [`LetBinding`].
    /// * `vars` - Explicitly quantified `'a` variable names.
    /// * `ty` - Quantified body [`TypeExprId`].
    /// * `inner_depth` - Inner scope depth.
    /// * `saved_depth` - Outer scope depth to restore.
    ///
    /// # Returns
    /// Freshly instantiated [`TypeId`] of `ty` for outer generalization.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `b.expr` is less polymorphic than `vars. ty`.
    pub(super) fn check_poly_constrained_let_rhs(
        &mut self,
        b: &LetBinding,
        vars: &[String],
        ty: TypeExprId,
        inner_depth: u32,
        saved_depth: u32,
    ) -> OlangResult<TypeId> {
        let mut rigid_map = BTreeMap::new();
        for vname in vars {
            let (_, sk_ty) = self.arena.fresh_skolem_at_level(
                vname,
                inner_depth,
                self.level,
                crate::types::SkolemOrigin::PolyCheck,
            );
            rigid_map.insert(vname.clone(), sk_ty);
        }
        self.type_var_env = rigid_map;
        let rigid_annot = self.lower_type_expr(ty)?;
        let val_ty = self.check_params_and_body(&b.params, b.expr, Some(rigid_annot), b.span)?;
        let site = span_to_site(self.source_map, b.span);
        unify(self.arena, val_ty, rigid_annot, UnifyMode::Standard, &site)?;
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        self.type_var_env.clear();
        self.lower_type_expr(ty)
    }
}

impl TypeChecker<'_> {
    /// Checks `fun params [: ret] -> body` or `function | arms`.
    ///
    /// # Arguments
    /// * `fn_expr` - Surface [`FunctionExpr`].
    /// * `expected` - Optional expected [`TypeId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Function arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on arm or body type errors.
    pub(super) fn check_function_expr(
        &mut self,
        fn_expr: &FunctionExpr,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let saved_depth = self.scope_depth;
        let saved_level = self.level;
        self.scope_depth = saved_depth.saturating_add(1);
        self.env.push_scope();
        let res = match fn_expr {
            FunctionExpr::Fun {
                params,
                ret_ty,
                body,
            } => {
                let param_snap = self.arena.snapshot();
                self.level = saved_level.next_nested();
                let body_res = self.check_params_and_body(params, *body, expected, span);
                let fty = match body_res {
                    Ok(t) => t,
                    Err(e) => {
                        self.level = saved_level;
                        self.env.pop_scope();
                        self.scope_depth = saved_depth;
                        return Err(e);
                    }
                };
                if let Some(rt_id) = ret_ty {
                    let annot = self.lower_type_expr(*rt_id)?;
                    let arrow_cnt = params
                        .iter()
                        .filter(|p| !matches!(p, FuncParam::NewType(_)))
                        .count();
                    let cod = peel_arrow_codomain(self.arena, fty, arrow_cnt)?;
                    let site = span_to_site(self.source_map, span);
                    unify(self.arena, cod, annot, UnifyMode::Standard, &site)?;
                }
                self.level = saved_level;
                self.arena.rollback_skolems_only(param_snap);
                check_no_scope_escape(
                    self.arena,
                    fty,
                    self.scope_depth,
                    self.source_map,
                    self.ast.get(*body)?.span,
                )?;
                self.arena
                    .unskolemize_locally_abstract(fty, self.scope_depth, saved_level)
            }
            FunctionExpr::Cases(arms) => {
                let (_, dom_ty) = self.arena.fresh_var(self.level);
                let mut exp_res = None;
                if let Some(exp) = expected {
                    let expanded = self.arena.expand_all_top_aliases(exp);
                    let root = self.arena.repr(expanded)?;
                    if let Ty::Arrow {
                        domain: ed,
                        codomain: ec,
                        ..
                    } = self.arena.get(root)?.clone()
                    {
                        let site = span_to_site(self.source_map, span);
                        unify(self.arena, dom_ty, ed, UnifyMode::Standard, &site)?;
                        exp_res = Some(ec);
                    }
                }
                let prev_tail = self.in_tail_position;
                self.in_tail_position = true;
                let cod_res = self.check_match_arms(
                    dom_ty,
                    arms,
                    exp_res,
                    span,
                    MatchArmContext::FunctionCases,
                );
                self.in_tail_position = prev_tail;
                let cod_ty = cod_res?;
                Ok(arr(self.arena, dom_ty, cod_ty))
            }
        };
        self.level = saved_level;
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        res
    }
}

impl TypeChecker<'_> {
    /// Checks `match` / `function` / `try` arms with per-arm GADT snapshots, refutation `.` checks,
    /// existential escape checks, and Maranget exhaustiveness + redundancy warnings!
    ///
    /// # Arguments
    /// * `scrutinee_ty` - Scrutinee [`TypeId`].
    /// * `arms` - [`MatchArm`] slice.
    /// * `expected` - Optional expected result [`TypeId`].
    /// * `match_span` - Enclosing `match` / `function` / `try` [`SourceSpan`].
    /// * `arm_ctx` - Enclosing [`MatchArmContext`] (`MatchExpr`, `FunctionCases`, or `TryWith`).
    ///
    /// # Returns
    /// Unified result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on arm type mismatch, invalid `exception`/`effect` arm placement,
    /// invalid `.` refutation, or GADT escape.
    pub(super) fn check_match_arms(
        &mut self,
        scrutinee_ty: TypeId,
        arms: &[MatchArm],
        expected: Option<TypeId>,
        match_span: SourceSpan,
        arm_ctx: MatchArmContext,
    ) -> OlangResult<TypeId> {
        let res_ty = expected.unwrap_or_else(|| self.arena.fresh_var(self.level).1);
        let mut covered_top_ctors = BTreeSet::new();

        for arm in arms {
            let pat_node = self.ast.get(arm.pat)?.clone();
            validate_arm_pattern_context(self.source_map, arm_ctx, &pat_node.kind, pat_node.span)?;
            let saved_depth = self.scope_depth;
            let saved_level = self.level;
            let arm_depth = saved_depth.saturating_add(1);
            self.scope_depth = arm_depth;
            self.env.push_scope();

            let arm_res: OlangResult<()> = match &arm.rhs {
                MatchRhs::RefutationDot => {
                    let explicit_ctor = if let Pattern::Construct {
                        ctor: ConstructorHead::Named(qc),
                        ..
                    } = &pat_node.kind
                    {
                        let exp_owner = self.head_stamp_of(scrutinee_ty)?;
                        Some(self.env.resolve_ctor_with_expected(
                            self.arena,
                            qc,
                            exp_owner,
                            self.source_map,
                            arm.span,
                            self.symbols,
                        )?)
                    } else {
                        None
                    };
                    verify_refutation_clause(
                        self.arena,
                        scrutinee_ty,
                        &covered_top_ctors,
                        explicit_ctor.as_ref(),
                        self.source_map,
                        arm.span,
                    )
                }
                MatchRhs::Expr(rhs_expr) => {
                    self.level = saved_level.next_nested();
                    self.check_single_value_arm(
                        arm,
                        &pat_node.kind,
                        *rhs_expr,
                        (scrutinee_ty, res_ty, arm_depth),
                        &mut covered_top_ctors,
                    )
                }
            };

            self.level = saved_level;
            self.env.pop_scope();
            self.scope_depth = saved_depth;
            arm_res?;
        }

        if matches!(
            arm_ctx,
            MatchArmContext::MatchExpr | MatchArmContext::FunctionCases
        ) {
            analyze_match_arms(self, scrutinee_ty, arms, match_span)?;
        }
        Ok(res_ty)
    }

    /// Type-checks one evaluated `match` / `function` / `try` arm (`MatchRhs::Expr`).
    ///
    /// # Arguments
    /// * `arm` - Surface [`MatchArm`].
    /// * `pat_kind` - Surface [`Pattern`] kind.
    /// * `rhs_expr` - Branch body [`ExprId`].
    /// * `ctx_tys` - `(scrutinee_ty, res_ty, arm_depth)`.
    /// * `covered_top_ctors` - Mutable covered-constructor set for `.` refutation verification.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on pattern, guard, body, or GADT escape errors.
    pub(super) fn check_single_value_arm(
        &mut self,
        arm: &MatchArm,
        pat_kind: &Pattern,
        rhs_expr: ExprId,
        ctx_tys: (TypeId, TypeId, u32),
        covered_top_ctors: &mut BTreeSet<String>,
    ) -> OlangResult<()> {
        let (scrutinee_ty, res_ty, arm_depth) = ctx_tys;
        let is_effect_arm = matches!(pat_kind, Pattern::Effect { .. });
        let is_exn_arm = matches!(pat_kind, Pattern::Exception(_));
        let gadt_snap = self.arena.snapshot();
        let pat_target = if is_effect_arm { res_ty } else { scrutinee_ty };
        let pb = match self.check_pattern(arm.pat, pat_target, None) {
            Ok(b) => b,
            Err(e) => {
                self.arena.rollback(gadt_snap);
                return Err(e);
            }
        };
        self.commit_pat_bindings(&pb);

        if arm.guard.is_none() && !is_exn_arm && !is_effect_arm {
            record_covered_arm_ctor(self.ast, pat_kind, covered_top_ctors)?;
        }

        let pat_span = self.ast.get(arm.pat)?.span;
        let pat_attrs = collect_pattern_attrs(self.ast, arm.pat)?;
        let eval_res: OlangResult<()> = (|| {
            if let Some(guard_expr) = arm.guard {
                let pre_guard_refs: BTreeMap<String, (SymbolId, usize)> = pb
                    .vars
                    .iter()
                    .map(|(k, &(_, sym))| (k.clone(), (sym, self.symbols.ref_count_for(sym))))
                    .collect();
                let bool_ty = self.arena.alloc(Ty::Prim(PrimTy::Bool));
                let gty = self.check_expr_non_tail(guard_expr, Some(bool_ty))?;
                let gsite = span_to_site(self.source_map, self.ast.get(guard_expr)?.span);
                unify(self.arena, gty, bool_ty, UnifyMode::Standard, &gsite)?;
                let ambig_vars = collect_asymmetric_or_vars(self.ast, arm.pat)?;
                for (ambig_var, &(sym, before)) in &pre_guard_refs {
                    if ambig_vars.contains(ambig_var) && self.symbols.ref_count_for(sym) > before {
                        self.emit_warning(
                            self.ast.get(guard_expr)?.span,
                            OcamlWarningNumber::AMBIGUOUS_VAR_IN_PATTERN_GUARD,
                            format!(
                                "ambiguous or-pattern variables under guard; variable {ambig_var} appears in different places in different or-pattern alternatives."
                            ),
                        )?;
                    }
                }
            }
            let rhs_span = self.ast.get(rhs_expr)?.span;
            let arm_ty = self.check_expr(rhs_expr, Some(res_ty))?;
            let rsite = span_to_site(self.source_map, rhs_span);
            unify(self.arena, arm_ty, res_ty, UnifyMode::Standard, &rsite)?;
            check_no_scope_escape(self.arena, res_ty, arm_depth, self.source_map, rhs_span)?;
            for (vname, &(_, vsym)) in &pb.vars {
                if !vname.starts_with('_') && !self.symbols.is_referenced(vsym) {
                    self.with_scoped_warning_attrs(&pat_attrs, |tc| {
                        tc.emit_warning(
                            pat_span,
                            OcamlWarningNumber::UNUSED_VAR_STRICT,
                            format!("unused variable {vname}."),
                        )
                    })?;
                }
            }
            Ok(())
        })();
        self.arena.clear_skolem_equations_since(gadt_snap);
        eval_res
    }

    /// Checks a `let* x = e1 and+ y = e2 in body` monadic/applicative binding chain.
    ///
    /// # Arguments
    /// * `let_op` - Operator name (`"let*"`).
    /// * `first` - First [`LetOpBinding`].
    /// * `ands` - Additional `(and_op, LetOpBinding)` pairs.
    /// * `body` - Continuation [`ExprId`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `let*` / `and+` operators are unbound or types mismatch.
    pub(super) fn check_let_op_expr(
        &mut self,
        let_op: &str,
        first: &LetOpBinding,
        ands: &[(String, LetOpBinding)],
        body: ExprId,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut combined_rhs = self.check_let_op_binding_rhs(first, span)?;
        let (_, first_pat_ty) = self.arena.fresh_var(self.level);
        let mut acc_pat_ty = first_pat_ty;
        let mut pat_pairs = vec![(first.pat, first_pat_ty)];

        for (and_op, ab) in ands {
            let and_ident = OperatorIdent::new(and_op.clone())?;
            let and_scheme = self.env.resolve_value(
                self.arena,
                &QualIdent {
                    module_path: None,
                    name: ValueName::Operator(and_ident),
                },
                self.source_map,
                span,
                self.symbols,
            )?;
            let and_fn = self.arena.instantiate(&and_scheme, self.level)?;
            let rhs_b = self.check_let_op_binding_rhs(ab, span)?;
            let (_, next_combined) = self.arena.fresh_var(self.level);
            let exp_and = arr2(self.arena, combined_rhs, rhs_b, next_combined);
            let site = span_to_site(self.source_map, span);
            unify(self.arena, and_fn, exp_and, UnifyMode::Standard, &site)?;
            combined_rhs = next_combined;

            let (_, next_p_ty) = self.arena.fresh_var(self.level);
            acc_pat_ty = self
                .arena
                .alloc(Ty::Tuple(vec![(None, acc_pat_ty), (None, next_p_ty)]));
            pat_pairs.push((ab.pat, next_p_ty));
        }

        let op_ident = OperatorIdent::new(let_op.to_owned())?;
        let op_scheme = self.env.resolve_value(
            self.arena,
            &QualIdent {
                module_path: None,
                name: ValueName::Operator(op_ident),
            },
            self.source_map,
            span,
            self.symbols,
        )?;
        let op_fn = self.arena.instantiate(&op_scheme, self.level)?;

        self.env.push_scope();
        let mut combined_pb = PatBindings::default();
        for (pid, pty) in pat_pairs {
            let pspan = self.ast.get(pid)?.span;
            let pb = self.check_pattern(pid, pty, None)?;
            if let Err(err) = combined_pb.merge_disjoint(pb, self.source_map, pspan) {
                self.env.pop_scope();
                return Err(err);
            }
        }
        self.commit_pat_bindings(&combined_pb);
        let body_res = self.check_expr_non_tail(body, None);
        self.env.pop_scope();
        let body_ty = body_res?;
        for (vname, &(_, vsym)) in &combined_pb.vars {
            if !vname.starts_with('_') && !self.symbols.is_referenced(vsym) {
                self.emit_warning(
                    span,
                    OcamlWarningNumber::UNUSED_VAR,
                    format!("unused variable {vname}."),
                )?;
            }
        }

        let cont_fn = arr(self.arena, acc_pat_ty, body_ty);
        let (_, final_res) = self.arena.fresh_var(self.level);
        let exp_let = arr2(self.arena, combined_rhs, cont_fn, final_res);
        let site = span_to_site(self.source_map, span);
        unify(self.arena, op_fn, exp_let, UnifyMode::Standard, &site)?;
        Ok(final_res)
    }

    /// Evaluates one [`LetOpBinding`] RHS, honoring optional `params` and `: ty` constraint!
    ///
    /// # Arguments
    /// * `lb` - Surface [`LetOpBinding`].
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Elaborated RHS [`TypeId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on parameter, constraint, or body type mismatch.
    pub(super) fn check_let_op_binding_rhs(
        &mut self,
        lb: &LetOpBinding,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, span);
        if lb.params.is_empty() {
            if let Some(tid) = lb.ty {
                let annot = self.lower_type_expr(tid)?;
                let rty = self.check_expr(lb.expr, Some(annot))?;
                unify(self.arena, rty, annot, UnifyMode::Standard, &site)?;
                return Ok(annot);
            }
            return self.check_expr(lb.expr, None);
        }
        let saved_depth = self.scope_depth;
        let saved_level = self.level;
        let inner_depth = saved_depth.saturating_add(1);
        self.scope_depth = inner_depth;
        self.level = saved_level.next_nested();
        self.env.push_scope();
        let param_snap = self.arena.snapshot();
        let res: OlangResult<TypeId> = (|| {
            let fty = self.check_params_and_body(&lb.params, lb.expr, None, span)?;
            if let Some(tid) = lb.ty {
                let annot = self.lower_type_expr(tid)?;
                let arrow_cnt = lb
                    .params
                    .iter()
                    .filter(|p| !matches!(p, FuncParam::NewType(_)))
                    .count();
                let cod = peel_arrow_codomain(self.arena, fty, arrow_cnt)?;
                unify(self.arena, cod, annot, UnifyMode::Standard, &site)?;
            }
            Ok(fty)
        })();
        self.arena.rollback_skolems_only(param_snap);
        self.level = saved_level;
        self.env.pop_scope();
        self.scope_depth = saved_depth;
        let fty = res?;
        check_no_scope_escape(
            self.arena,
            fty,
            inner_depth,
            self.source_map,
            self.ast.get(lb.expr)?.span,
        )?;
        self.arena
            .unskolemize_locally_abstract(fty, inner_depth, saved_level)
    }
}

/// Checks whether `expr_id` contains at least one variant/list constructor application with an
/// application sub-argument (for `W71` `unused-tmc-attribute`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Inspected [`ExprId`].
///
/// # Returns
/// `Ok(true)` if a constructor wrapping a call exists inside `expr_id`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn expr_has_tmc_constructor_call(ast: &AstArena, expr_id: ExprId) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Construct { ctor, arg } => match ctor {
            ConstructorHead::Cons(hd, tl) => {
                Ok(expr_contains_apply(ast, *hd)? || expr_contains_apply(ast, *tl)?)
            }
            ConstructorHead::Named(_) => {
                if let Some(a) = arg {
                    Ok(expr_contains_apply(ast, *a)?)
                } else {
                    Ok(false)
                }
            }
            ConstructorHead::Nil => Ok(false),
        },
        Expr::Function(FunctionExpr::Fun { body, .. })
        | Expr::Let { body, .. }
        | Expr::LetOp { body, .. }
        | Expr::LetLocalItem { body, .. }
        | Expr::Sequence { second: body, .. }
        | Expr::Constraint { expr: body, .. }
        | Expr::Attributed { expr: body, .. } => expr_has_tmc_constructor_call(ast, *body),
        Expr::Function(FunctionExpr::Cases(arms)) | Expr::Match { arms, .. } => {
            for arm in arms {
                if let MatchRhs::Expr(rhs) = arm.rhs
                    && expr_has_tmc_constructor_call(ast, rhs)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::IfThenElse {
            then_br, else_br, ..
        } => {
            if expr_has_tmc_constructor_call(ast, *then_br)? {
                return Ok(true);
            }
            if let Some(ebr) = else_br {
                return expr_has_tmc_constructor_call(ast, *ebr);
            }
            Ok(false)
        }
        Expr::Tuple(items) => {
            for (_, e) in items {
                if expr_contains_apply(ast, *e)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Record {
            base: None, fields, ..
        } => {
            for rf in fields {
                if let Some(ve) = rf.value
                    && expr_contains_apply(ast, ve)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Apply { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { base: Some(_), .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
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

/// Checks whether `expr_id` contains an `Expr::Apply` node (either directly or inside a tuple/record argument).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `Ok(true)` if an `Apply` exists in `expr_id`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn expr_contains_apply(ast: &AstArena, expr_id: ExprId) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Apply { .. } => Ok(true),
        Expr::Tuple(items) => {
            for (_, e) in items {
                if expr_contains_apply(ast, *e)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Record { fields, .. } => {
            for rf in fields {
                if let Some(ve) = rf.value
                    && expr_contains_apply(ast, ve)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Let { body: expr, .. }
        | Expr::Sequence { second: expr, .. } => expr_contains_apply(ast, *expr),
        Expr::Construct { ctor, arg } => match ctor {
            ConstructorHead::Cons(hd, tl) => {
                Ok(expr_contains_apply(ast, *hd)? || expr_contains_apply(ast, *tl)?)
            }
            ConstructorHead::Named(_) => arg.map_or(Ok(false), |a| expr_contains_apply(ast, a)),
            ConstructorHead::Nil => Ok(false),
        },
        Expr::IfThenElse {
            then_br, else_br, ..
        } => {
            if expr_contains_apply(ast, *then_br)? {
                Ok(true)
            } else {
                else_br.map_or(Ok(false), |eb| expr_contains_apply(ast, eb))
            }
        }
        Expr::Match { arms, .. } => {
            for arm in arms {
                if let MatchRhs::Expr(rhs) = arm.rhs
                    && expr_contains_apply(ast, rhs)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::While { .. }
        | Expr::For { .. }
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
