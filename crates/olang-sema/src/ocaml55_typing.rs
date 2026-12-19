// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.3, 5.4, and 5.5.2 core type-system extensions (`crates/olang-sema/src/ocaml55_typing.rs`).
//!
//! Implements:
//! * **OCaml 5.3**: Deep effect pattern-matching arms (`| effect eff_pat, k_pat -> body`).
//! * **OCaml 5.4**: Labeled tuples & open/reordered `( ~y, .. )` tuple patterns, type-directed
//!   covariant `'a iarray` (`[| ... |]` / `[|: ... :|]`), `[@atomic]` record fields, and
//!   `[%atomic.loc base.field] : 'a Atomic.Loc.t`.
//! * **OCaml 5.5**: Higher-rank polymorphic function parameters (`fun (f : 'a. 'a -> 'a) -> ...`)
//!   with bidirectional call-site lambda generalization, and generalized local declarations
//!   (`let type`, `let module`, `let module type`, `let class`, `let class type`, `let exception`,
//!   `let open`) with generative scope-escape checking.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::ast::{
    ArrayKind, Attribute, ClosedFlag, Expr, LocalDeclItem, MutableFlag, QualIdent, RecordFieldDecl,
};
use olang_types::{
    compiler::{ExprId, LabelIdent, LowerIdent, PatId},
    span::SourceSpan,
};

use crate::{
    checker::{PatBindings, TypeChecker},
    classes::{check_class_decls, check_class_type_decls},
    gadts::check_no_scope_escape,
    modules::{check_mod_expr, check_mod_type, check_module_binding},
    resolve::{Namespace, mod_type_name_str},
    types::{AtomicFieldFlag, SemTypeKind, SkolemOrigin, Ty, TypeId, TypeScheme, builtin_stamps},
    unify::{UnifyMode, span_to_site, unify},
};

/// Checks an **OCaml 5.3** `effect eff_pat, cont_pat` match arm pattern!
///
/// Types `eff_pat` against `'eff_res Effect.t` and `cont_pat` against
/// `('eff_res, result_ty) Effect.Deep.continuation`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `eff_pat` - Effect operation [`PatId`].
/// * `cont_pat` - Deep continuation [`PatId`].
/// * `result_ty` - Overall `match` result [`TypeId`].
/// * `span` - Enclosing effect-pattern [`SourceSpan`].
///
/// # Returns
/// Combined [`PatBindings`] introduced by `eff_pat` and `cont_pat`.
///
/// # Errors
/// Returns [`OlangError`] if `tc.standard < V5_3`, or if `eff_pat` or `cont_pat` fails typing or introduces duplicate bindings.
pub fn check_effect_arm_pattern(
    tc: &mut TypeChecker<'_>,
    eff_pat: PatId,
    cont_pat: PatId,
    result_ty: TypeId,
    span: SourceSpan,
) -> OlangResult<PatBindings> {
    tc.require_standard(
        olang_types::OcamlStandard::V5_3,
        "`match ... with effect` handler arms",
        span,
    )?;
    let (_, eff_res_ty) = tc.arena.fresh_var(tc.level);
    let expected_eff_ty = tc.arena.alloc(Ty::Constr {
        stamp: builtin_stamps::EFFECT_T,
        display_name: String::from("Effect.t"),
        args: vec![eff_res_ty],
    });
    let mut b1 = tc.check_pattern(eff_pat, expected_eff_ty, None)?;

    let expected_cont_ty = tc.arena.alloc(Ty::Constr {
        stamp: builtin_stamps::DEEP_CONT,
        display_name: String::from("Effect.Deep.continuation"),
        args: vec![eff_res_ty, result_ty],
    });
    let b2 = tc.check_pattern(cont_pat, expected_cont_ty, None)?;
    let cont_span = tc.ast.get(cont_pat)?.span;
    b1.merge_disjoint(b2, tc.source_map, cont_span)?;
    Ok(b1)
}

/// Checks an **OCaml 5.4** unlabeled or labeled tuple pattern, supporting open `( ~y, .. )` and
/// reordered labeled projections when the expected [`Ty::Tuple`] shape is statically known!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Ordered `(Option<LabelIdent>, PatId)` pattern components.
/// * `closed` - [`ClosedFlag::Closed`] vs [`ClosedFlag::Open`] (`..`).
/// * `scrutinee_ty` - Expected scrutinee [`TypeId`].
/// * `span` - Pattern [`SourceSpan`].
///
/// # Returns
/// Accumulated [`PatBindings`].
///
/// # Errors
/// Returns [`OlangError`] if `..` is used without a known tuple type, a label is missing, or types mismatch.
pub fn check_tuple_pattern(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    scrutinee_ty: TypeId,
    span: SourceSpan,
) -> OlangResult<PatBindings> {
    if closed == ClosedFlag::Open || items.iter().any(|(lbl, _)| lbl.is_some()) {
        tc.require_standard(
            olang_types::OcamlStandard::V5_4,
            "labeled or open tuple patterns",
            span,
        )?;
    }
    let root = tc.arena.repr(scrutinee_ty)?;
    let known_tuple = if let Ty::Tuple(slots) = tc.arena.get(root)?.clone() {
        Some(slots)
    } else {
        None
    };

    let needs_projection = closed == ClosedFlag::Open
        || known_tuple.as_ref().is_some_and(|slots| {
            items.iter().any(|(l, _)| l.is_some())
                && (slots.len() != items.len()
                    || items
                        .iter()
                        .zip(slots.iter())
                        .any(|((la, _), (lb, _))| la != lb))
        });

    if needs_projection {
        let Some(slots) = known_tuple else {
            let loc = tc.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from(
                    "open or reordered labeled tuple pattern requires a statically known tuple type",
                ),
            });
        };
        return match_projected_tuple_pattern(tc, items, closed, &slots, span);
    }

    let mut pat_slots = Vec::with_capacity(items.len());
    let mut combined = PatBindings::default();
    for (idx, (lbl, sub_pat)) in items.iter().enumerate() {
        let elem_ty = if let Some(slots) = &known_tuple
            && let Some((_, st)) = slots.get(idx)
        {
            *st
        } else {
            tc.arena.fresh_var(tc.level).1
        };
        let sub_b = tc.check_pattern(*sub_pat, elem_ty, None)?;
        combined.merge_disjoint(sub_b, tc.source_map, span)?;
        pat_slots.push((lbl.clone(), elem_ty));
    }
    let tup_ty = tc.arena.alloc(Ty::Tuple(pat_slots));
    let site = span_to_site(tc.source_map, span);
    unify(tc.arena, tup_ty, scrutinee_ty, UnifyMode::Standard, &site)?;
    Ok(combined)
}

/// Projects each labeled/positional item of a partial or reordered 5.4 tuple pattern onto `slots`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Pattern items.
/// * `closed` - `Closed` vs `Open`.
/// * `slots` - Known expected tuple slots.
/// * `span` - Pattern [`SourceSpan`].
///
/// # Returns
/// Accumulated [`PatBindings`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if a label is missing or `closed == Closed` omits slots.
fn match_projected_tuple_pattern(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    slots: &[(Option<LabelIdent>, TypeId)],
    span: SourceSpan,
) -> OlangResult<PatBindings> {
    let mut used = BTreeSet::new();
    let mut combined = PatBindings::default();
    for (lbl_opt, sub_pat) in items {
        let found = slots.iter().enumerate().find_map(|(idx, (slbl, sty))| {
            if !used.contains(&idx) && slbl == lbl_opt {
                Some((idx, *sty))
            } else {
                None
            }
        });
        let Some((slot_idx, slot_ty)) = found else {
            let loc = tc.source_map.resolve_offset(span.start());
            return Err(OlangError::PatternCheck {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                reason: String::from(
                    "tuple pattern component does not match expected tuple labels",
                ),
            });
        };
        used.insert(slot_idx);
        let sub_b = tc.check_pattern(*sub_pat, slot_ty, None)?;
        combined.merge_disjoint(sub_b, tc.source_map, span)?;
    }
    if closed == ClosedFlag::Closed && used.len() != slots.len() {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::PatternCheck {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            reason: String::from(
                "closed labeled tuple pattern omits tuple components without '..'",
            ),
        });
    }
    Ok(combined)
}

/// Checks an **OCaml 5.4** array/iarray literal (`[| ... |]` vs `[|: ... :|]`) with type-directed
/// `'a iarray` disambiguation!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `kind` - Surface [`ArrayKind`].
/// * `elems` - Element [`ExprId`] slice.
/// * `expected` - Optional expected [`TypeId`].
/// * `span` - Expression [`SourceSpan`].
///
/// # Returns
/// Inferred `'a array` or `'a iarray` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on element type mismatch.
pub fn check_array_expr(
    tc: &mut TypeChecker<'_>,
    kind: ArrayKind,
    elems: &[ExprId],
    expected: Option<TypeId>,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    let use_iarray = match kind {
        ArrayKind::ImmutableIarray => {
            tc.require_standard(
                olang_types::OcamlStandard::V5_4,
                "immutable `iarray` literals",
                span,
            )?;
            true
        }
        ArrayKind::MutableOrInferred => expected_head_is_iarray(tc, expected)?,
    };
    let (_, elem_ty) = tc.arena.fresh_var(tc.level);
    let site = span_to_site(tc.source_map, span);
    for &e in elems {
        let et = tc.check_expr(e, Some(elem_ty))?;
        unify(tc.arena, et, elem_ty, UnifyMode::Standard, &site)?;
    }
    let (stamp, name) = if use_iarray {
        (builtin_stamps::IARRAY, "iarray")
    } else {
        (builtin_stamps::ARRAY, "array")
    };
    Ok(tc.arena.alloc(Ty::Constr {
        stamp,
        display_name: String::from(name),
        args: vec![elem_ty],
    }))
}

/// Checks whether an optional expected [`TypeId`] resolves to `'a iarray`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `expected` - Optional expected [`TypeId`].
///
/// # Returns
/// `Ok(true)` iff `expected` has head stamp `builtin_stamps::IARRAY`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn expected_head_is_iarray(
    tc: &mut TypeChecker<'_>,
    expected: Option<TypeId>,
) -> OlangResult<bool> {
    let Some(exp_ty) = expected else {
        return Ok(false);
    };
    let root = tc.arena.repr(exp_ty)?;
    if let Ty::Constr { stamp, args, .. } = tc.arena.get(root)?.clone() {
        if stamp == builtin_stamps::IARRAY {
            return Ok(true);
        }
        if let Some(expanded) = tc.arena.expand_manifest(stamp, &args)? {
            return expected_head_is_iarray(tc, Some(expanded));
        }
    }
    Ok(false)
}

/// Validates **OCaml 5.4** `[@atomic]` attributes on a [`RecordFieldDecl`].
///
/// `[@atomic]` is legal ONLY on `mutable` fields!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `fdecl` - Surface [`RecordFieldDecl`].
/// * `span` - Enclosing [`SourceSpan`].
///
/// # Returns
/// [`AtomicFieldFlag::Atomic`] if `[@atomic]` is present, else [`AtomicFieldFlag::Standard`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `[@atomic]` is attached to an immutable field.
pub fn extract_atomic_field_flag(
    tc: &TypeChecker<'_>,
    fdecl: &RecordFieldDecl,
    span: SourceSpan,
) -> OlangResult<AtomicFieldFlag> {
    let mut all_attrs = fdecl.attrs.clone();
    all_attrs.extend(tc.ast.get(fdecl.ty)?.attrs.iter().cloned());
    if !has_attr_named(&all_attrs, "atomic") {
        return Ok(AtomicFieldFlag::Standard);
    }
    tc.require_standard(
        olang_types::OcamlStandard::V5_4,
        "`[@atomic]` record fields",
        span,
    )?;
    if fdecl.mutable_flag == MutableFlag::Immutable {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("mutable field"),
            actual_ty: format!("immutable field '{}'", fdecl.name.as_str()),
            detail: String::from("[@atomic] attribute requires a mutable record field"),
        });
    }
    Ok(AtomicFieldFlag::Atomic)
}

/// Checks whether `attrs` contains an attribute named `target` (or `ocaml.<target>`).
///
/// # Arguments
/// * `attrs` - Slice of [`Attribute`]s.
/// * `target` - Base attribute name (`"atomic"`, `"unboxed"`).
///
/// # Returns
/// `true` if present.
#[must_use]
pub fn has_attr_named(attrs: &[Attribute], target: &str) -> bool {
    let qualified = format!("ocaml.{target}");
    attrs
        .iter()
        .any(|a| a.name.as_str() == target || a.name.as_str() == qualified)
}

/// Checks **OCaml 5.4** `[%atomic.loc base.field]`, returning `'a Atomic.Loc.t`!
///
/// Verifies that `field` is declared with `mutable ... [@atomic]`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `base` - Base record [`ExprId`].
/// * `field` - Projected field path.
/// * `span` - Expression [`SourceSpan`].
///
/// # Returns
/// `'a Atomic.Loc.t` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] if `field` is unbound, does not match `base`, or lacks `[@atomic]`.
pub fn check_atomic_loc_expr(
    tc: &mut TypeChecker<'_>,
    base: ExprId,
    field: &QualIdent<LowerIdent>,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    tc.require_standard(
        olang_types::OcamlStandard::V5_4,
        "`[%atomic.loc]` expressions",
        span,
    )?;
    let base_ty = tc.check_expr_non_tail(base, None)?;
    let expected_owner = tc.head_stamp_of(base_ty)?;
    let (finfo, disambig) = tc.env.resolve_field_with_diag(
        tc.arena,
        field,
        expected_owner,
        tc.source_map,
        span,
        tc.symbols,
    )?;
    tc.emit_disambiguation_warning(disambig, "field", &finfo.name, &finfo.owner_name, span)?;
    tc.check_and_emit_item_alerts(
        Namespace::Label,
        field.module_path.as_ref(),
        field.name.as_str(),
        span,
    )?;
    if finfo.atomic != AtomicFieldFlag::Atomic {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("[@atomic] mutable field"),
            actual_ty: finfo.name,
            detail: String::from("[%atomic.loc ...] requires a record field marked [@atomic]"),
        });
    }
    let (rec_ty, field_ty) = tc.instantiate_field(&finfo)?;
    let site = span_to_site(tc.source_map, span);
    unify(tc.arena, base_ty, rec_ty, UnifyMode::Standard, &site)?;
    Ok(tc.arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ATOMIC_LOC,
        display_name: String::from("Atomic.Loc.t"),
        args: vec![field_ty],
    }))
}

/// Checks an argument against an **OCaml 5.5** higher-rank polymorphic parameter (`Ty::Poly`).
///
/// Supports both already-polymorphic arguments and bidirectional generalization of unannotated
/// `fun` / `function` literals.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `arg_expr` - Argument [`ExprId`].
/// * `expected_scheme` - Universal [`TypeScheme`] from the formal parameter's `Ty::Poly`.
/// * `span` - Argument [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if the argument is not as polymorphic as `expected_scheme`.
pub fn check_poly_argument(
    tc: &mut TypeChecker<'_>,
    arg_expr: ExprId,
    expected_scheme: &TypeScheme,
    span: SourceSpan,
) -> OlangResult<()> {
    let node_kind = tc.ast.get(arg_expr)?.kind.clone();
    let mut newtype_names: Vec<LowerIdent> = Vec::new();
    let mut fun_parts = None;
    if let Expr::Function(olang_syntax::ast::FunctionExpr::Fun {
        params,
        ret_ty,
        body,
    }) = &node_kind
    {
        let mut idx = 0;
        while let Some(olang_syntax::ast::FuncParam::NewType(ns)) = params.get(idx) {
            newtype_names.extend(ns.iter().cloned());
            idx = idx.saturating_add(1);
        }
        if !newtype_names.is_empty() {
            let rest_params: Vec<_> = params.iter().skip(idx).cloned().collect();
            fun_parts = Some((rest_params, *ret_ty, *body));
        }
    }

    let inner_depth = tc.scope_depth.saturating_add(1);
    let (rigid_target, bound_skolems) =
        skolemize_poly_arg_scheme(tc, expected_scheme, &newtype_names, inner_depth)?;

    let actual_ty = if let Some((rest_params, ret_ty, body)) = fun_parts {
        let saved_depth = tc.scope_depth;
        tc.scope_depth = inner_depth;
        tc.env.push_scope();
        tc.level = tc.level.next_nested();
        for (nt, sk_ty) in &bound_skolems {
            tc.env.insert_rigid_type(nt.as_str(), *sk_ty);
        }
        if newtype_names.len() > bound_skolems.len() {
            let extra: Vec<_> = newtype_names
                .into_iter()
                .skip(bound_skolems.len())
                .collect();
            let _ = crate::gadts::bind_locally_abstract_types_at_level(
                tc.arena,
                tc.env,
                &extra,
                inner_depth,
                tc.level,
            );
        }
        let res = tc.check_params_and_body(&rest_params, body, Some(rigid_target), span);
        let checked = match res {
            Ok(fty) => {
                if let Some(rt_id) = ret_ty {
                    let annot = tc.lower_type_expr(rt_id)?;
                    let arrow_cnt = rest_params
                        .iter()
                        .filter(|p| !matches!(p, olang_syntax::ast::FuncParam::NewType(_)))
                        .count();
                    let cod = crate::checker::peel_arrow_codomain(tc.arena, fty, arrow_cnt)?;
                    let site = span_to_site(tc.source_map, span);
                    unify(tc.arena, cod, annot, UnifyMode::Standard, &site)?;
                }
                Ok(fty)
            }
            Err(e) => Err(e),
        };
        tc.level = crate::checker::prev_level(tc.level);
        tc.env.pop_scope();
        tc.scope_depth = saved_depth;
        checked?
    } else if matches!(node_kind, Expr::Function(_)) {
        tc.level = tc.level.next_nested();
        let res = tc.check_expr(arg_expr, Some(rigid_target));
        tc.level = crate::checker::prev_level(tc.level);
        res?
    } else {
        let saved_level = tc.level;
        tc.level = saved_level.next_nested();
        let res = (|| -> OlangResult<TypeId> {
            let poly_exp = tc.arena.alloc(Ty::Poly(expected_scheme.clone()));
            let raw = tc.check_expr(arg_expr, Some(poly_exp))?;
            let root = tc.arena.repr(raw)?;
            if let Ty::Poly(arg_scheme) = tc.arena.get(root)?.clone() {
                tc.arena.instantiate(&arg_scheme, tc.level)
            } else {
                Ok(raw)
            }
        })();
        tc.level = saved_level;
        res?
    };

    let site = span_to_site(tc.source_map, span);
    unify(
        tc.arena,
        actual_ty,
        rigid_target,
        UnifyMode::Standard,
        &site,
    )
}

/// Skolemizes `expected_scheme` for [`check_poly_argument`], binding matching `(type a)` prefixes.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `expected_scheme` - Expected [`TypeScheme`].
/// * `newtype_names` - Leading `(type a ...)` parameter names on the argument function.
/// * `inner_depth` - Inner scope depth for minted skolems.
///
/// # Returns
/// Pair `(rigid_target_ty, bound_named_skolems)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn skolemize_poly_arg_scheme(
    tc: &mut TypeChecker<'_>,
    expected_scheme: &TypeScheme,
    newtype_names: &[LowerIdent],
    inner_depth: u32,
) -> OlangResult<(TypeId, Vec<(LowerIdent, TypeId)>)> {
    let mut skolem_subst = BTreeMap::new();
    let mut bound_skolems = Vec::new();
    for (i, &qv) in expected_scheme.vars.iter().enumerate() {
        let (sk_name, origin) = newtype_names
            .get(i)
            .map_or(("$poly_arg", SkolemOrigin::PolyCheck), |nt| {
                (nt.as_str(), SkolemOrigin::LocallyAbstract)
            });
        let (_, sk_ty) =
            tc.arena
                .fresh_skolem_at_level(sk_name, inner_depth, tc.level.next_nested(), origin);
        skolem_subst.insert(qv, sk_ty);
        if let Some(nt) = newtype_names.get(i) {
            bound_skolems.push((nt.clone(), sk_ty));
        }
    }
    let rigid_target = tc.arena.substitute_vars(
        expected_scheme.body,
        &skolem_subst,
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;
    Ok((rigid_target, bound_skolems))
}

/// Checks an **OCaml 5.5** generalized local declaration `let <item> in body`, enforcing that no
/// locally minted generative `type` constructor escapes in `body`'s result type!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `item` - Local [`LocalDeclItem`].
/// * `body` - Continuation [`ExprId`].
/// * `expected` - Optional expected [`TypeId`] for `body`.
/// * `span` - Enclosing [`SourceSpan`] of the `let <item> in ...` expression.
///
/// # Returns
/// Verified result [`TypeId`] of `body`.
///
/// # Errors
/// Returns [`OlangError::UnsupportedOcamlStandard`] when `item` requires OCaml 5.5, or
/// [`OlangError::GadtScopeEscape`] if a local generative type escapes `body`.
pub fn check_let_local_item(
    tc: &mut TypeChecker<'_>,
    item: &LocalDeclItem,
    body: ExprId,
    expected: Option<TypeId>,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    if matches!(
        item,
        LocalDeclItem::Type { .. }
            | LocalDeclItem::ModuleType { .. }
            | LocalDeclItem::Class(_)
            | LocalDeclItem::ClassType(_)
    ) {
        tc.require_standard(
            olang_types::OcamlStandard::V5_5,
            "generalized local declarations (`let type` / `let module type` / `let class`)",
            span,
        )?;
    }
    let saved_depth = tc.scope_depth;
    let saved_level = tc.level;
    let inner_depth = saved_depth.saturating_add(1);
    tc.scope_depth = inner_depth;
    tc.level = saved_level.next_nested();
    tc.env.push_scope();

    let mut local_type_infos = Vec::new();
    let decl_res = match item {
        LocalDeclItem::Type { rec_flag, decls } => tc
            .register_type_decls(*rec_flag, decls, Some(inner_depth))
            .map(|infos| {
                local_type_infos = decls
                    .iter()
                    .zip(infos)
                    .map(|(d, info)| (d.span, info))
                    .collect();
            }),
        LocalDeclItem::Module(mb) => check_module_binding(tc, mb).map(|_| ()),
        LocalDeclItem::ModuleType { name, sig_ty } => {
            let sid = if let Some(mt_id) = sig_ty {
                check_mod_type(tc, *mt_id)?
            } else {
                tc.arena
                    .alloc_sig(crate::types::SemSig::Structure(Box::default()))
            };
            tc.env.insert_mod_type(mod_type_name_str(name), sid, None);
            Ok(())
        }
        LocalDeclItem::Class(cdecls) => check_class_decls(tc, cdecls, true).map(|_| ()),
        LocalDeclItem::ClassType(ctdecls) => check_class_type_decls(tc, ctdecls, false).map(|_| ()),
        LocalDeclItem::Exception(exn_decl) => tc.register_exception_decl(exn_decl).map(|_| ()),
        LocalDeclItem::Open {
            override_flag,
            expr,
        } => {
            let open_span = tc.ast.get(*expr)?.span;
            let (_, sig_id, mod_disp) = check_mod_expr(tc, *expr)?;
            if let crate::types::SemSig::Structure(sbody) = tc.arena.get_sig(sig_id)?.clone() {
                tc.open_sig_body_with_warnings(&sbody, &mod_disp, *override_flag, open_span)?;
            }
            Ok(())
        }
    };

    if let Err(err) = decl_res {
        tc.env.pop_scope();
        tc.level = saved_level;
        tc.scope_depth = saved_depth;
        return Err(err);
    }

    let body_res = tc.check_expr(body, expected);
    let unused_check_res = (|| -> OlangResult<()> {
        tc.emit_unused_opens_in_top_scope()?;
        emit_unused_local_item_warnings(tc, item, &local_type_infos)
    })();
    tc.env.pop_scope();
    tc.level = saved_level;
    tc.scope_depth = saved_depth;

    let body_ty = body_res?;
    unused_check_res?;
    let body_span = tc.ast.get(body)?.span;
    check_no_scope_escape(tc.arena, body_ty, inner_depth, tc.source_map, body_span)?;
    Ok(body_ty)
}

/// Emits `W34` (`unused-type-declaration`), `W37` (`unused-constructor`), `W38` (`unused-extension`),
/// `W60` (`unused-module`), and `W69` (`unused-field`) for unreferenced local `let <item> in` bindings.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`] (before popping the local scope frame).
/// * `item` - Checked [`LocalDeclItem`].
/// * `local_types` - Elaborated `(SourceSpan, TypeDeclInfo)` list for `LocalDeclItem::Type`.
///
/// # Errors
/// Returns [`OlangError`] if any triggered unused-item warning is promoted to fatal.
fn emit_unused_local_item_warnings(
    tc: &mut TypeChecker<'_>,
    item: &LocalDeclItem,
    local_types: &[(SourceSpan, crate::types::TypeDeclInfo)],
) -> OlangResult<()> {
    match item {
        LocalDeclItem::Module(mb) => {
            if let Some(uname) = &mb.name {
                let unused = tc
                    .env
                    .top_mut()
                    .modules
                    .get(uname.as_str())
                    .and_then(|&(_, _, s)| s)
                    .is_some_and(|msym| !tc.symbols.is_referenced(msym));
                if unused {
                    tc.emit_warning(
                        mb.span,
                        OcamlWarningNumber::UNUSED_MODULE,
                        format!("unused module {}.", uname.as_str()),
                    )?;
                }
            }
        }
        LocalDeclItem::Exception(exn_decl) => {
            let ename = exn_decl.name.as_str();
            let unused = tc
                .env
                .top_mut()
                .ctors
                .get(ename)
                .and_then(|&(_, s)| s)
                .is_some_and(|esym| !tc.symbols.is_referenced(esym));
            if unused {
                tc.emit_warning(
                    exn_decl.span,
                    OcamlWarningNumber::UNUSED_EXTENSION,
                    format!("unused exception {ename}."),
                )?;
            }
        }
        LocalDeclItem::Type { .. } => {
            for (tspan, tinfo) in local_types {
                emit_unused_local_type_decl(tc, *tspan, tinfo)?;
            }
        }
        LocalDeclItem::ModuleType { .. }
        | LocalDeclItem::Class(_)
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Open { .. } => {}
    }
    Ok(())
}

/// Emits `W34` (`unused-type-declaration`), `W37` (`unused-constructor`), and `W69` (`unused-field`)
/// for a single local `let type ... in` [`crate::types::TypeDeclInfo`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `tspan` - Declaration [`SourceSpan`].
/// * `tinfo` - Elaborated [`crate::types::TypeDeclInfo`].
///
/// # Errors
/// Returns [`OlangError`] if any triggered warning is promoted to fatal.
fn emit_unused_local_type_decl(
    tc: &mut TypeChecker<'_>,
    tspan: SourceSpan,
    tinfo: &crate::types::TypeDeclInfo,
) -> OlangResult<()> {
    let mut any_member_used = false;
    match &tinfo.kind {
        SemTypeKind::Variant(ctors) => {
            for c in ctors {
                let used = tc
                    .env
                    .top_mut()
                    .ctor_candidates
                    .get(&c.name)
                    .and_then(|st| {
                        st.iter()
                            .find(|(ci, _)| ci.owner_stamp == tinfo.stamp)
                            .and_then(|(_, s)| *s)
                    })
                    .is_some_and(|sym| tc.symbols.is_referenced(sym));
                if used {
                    any_member_used = true;
                } else {
                    tc.emit_warning(
                        tspan,
                        OcamlWarningNumber::UNUSED_CONSTRUCTOR,
                        format!("unused constructor {}.", c.name),
                    )?;
                }
            }
        }
        SemTypeKind::Record(fields) => {
            for f in fields {
                let used = tc
                    .env
                    .top_mut()
                    .field_candidates
                    .get(&f.name)
                    .and_then(|st| {
                        st.iter()
                            .find(|(fi, _)| fi.owner_stamp == tinfo.stamp)
                            .and_then(|(_, s)| *s)
                    })
                    .is_some_and(|sym| tc.symbols.is_referenced(sym));
                if used {
                    any_member_used = true;
                } else if !f.name.starts_with('_') {
                    tc.emit_warning(
                        tspan,
                        OcamlWarningNumber::UNUSED_FIELD,
                        format!("unused record field {}.", f.name),
                    )?;
                }
            }
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => {}
    }
    let type_unused = tc
        .env
        .top_mut()
        .types
        .get(&tinfo.display_name)
        .and_then(|&(_, s)| s)
        .is_some_and(|tsym| !tc.symbols.is_referenced(tsym));
    if !tinfo.display_name.starts_with('_') && !any_member_used && type_unused {
        tc.emit_warning(
            tspan,
            OcamlWarningNumber::UNUSED_TYPE_DECLARATION,
            format!("unused type {}.", tinfo.display_name),
        )?;
    }
    Ok(())
}
