// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module type elaboration and `with type` / `with module` (`=` and `:=`) constraints.

use super::functor_subst::{freshen_functor_param_sig, rewrite_body_stamps};
use super::mod_exprs::check_mod_expr;
use super::{check_sig_items, sig_err};
use crate::checker::TypeChecker;
use crate::resolve::Namespace;
use crate::resolve::mod_type_name_str;
use crate::types::DynamicSlot;
use crate::types::ModuleSigBody;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigModuleEntry;
use crate::types::SigOrderedItem;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use olang_error::OlangResult;
use olang_syntax::ast::FunctorParam;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::WithConstraint;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;

/// Checks a surface [`ModTypeId`] into a semantic [`SigId`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `id` - Surface [`ModTypeId`].
///
/// # Returns
/// Elaborated [`SigId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unbound module types or invalid `with` constraints.
pub fn check_mod_type(tc: &mut TypeChecker<'_>, id: ModTypeId) -> OlangResult<SigId> {
    let node = tc.ast.get(id)?.clone();
    match node.kind {
        ModType::Path(qmt) => {
            let sid =
                tc.env
                    .resolve_mod_type(tc.arena, &qmt, tc.source_map, node.span, tc.symbols)?;
            tc.check_and_emit_item_alerts(
                Namespace::ModuleType,
                qmt.module_path.as_ref(),
                mod_type_name_str(&qmt.name),
                node.span,
            )?;
            Ok(sid)
        }
        ModType::Sig(items) => {
            let body = check_sig_items(tc, &items)?;
            Ok(tc.arena.alloc_sig(SemSig::Structure(Box::new(body))))
        }
        ModType::Functor { param, result } => wrap_functor_sig_params(tc, &[param], result),
        ModType::With { base, constraints } => {
            let base_sig = check_mod_type(tc, base)?;
            apply_with_constraints(tc, base_sig, &constraints, node.span)
        }
        ModType::ModuleTypeOf(mexpr) => {
            let (_, sig_id, _) = check_mod_expr(tc, mexpr)?;
            Ok(sig_id)
        }
        ModType::Alias(mp) => {
            let (_, sig_id, _) =
                tc.env
                    .resolve_mod_path(tc.arena, &mp, tc.source_map, node.span, tc.symbols)?;
            Ok(sig_id)
        }
        ModType::Extension { name, payload } => {
            Err(tc.extension_error(name.as_str(), &payload, node.span))
        }
    }
}

/// Wraps `result` inside zero or more [`FunctorParam`] layers.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `params` - [`FunctorParam`] slice.
/// * `result` - Inner [`ModTypeId`].
///
/// # Returns
/// Functor or structure [`SigId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid parameter or result signatures.
pub(super) fn wrap_functor_sig_params(
    tc: &mut TypeChecker<'_>,
    params: &[FunctorParam],
    result: ModTypeId,
) -> OlangResult<SigId> {
    if let Some((first, rest)) = params.split_first() {
        tc.env.push_scope();
        let sem_param = match first {
            FunctorParam::Unit => SemFunctorParam::Unit,
            FunctorParam::Named { name, sig_ty } => {
                let psid = check_mod_type(tc, *sig_ty)?;
                let pst = tc.arena.fresh_stamp();
                let bound_psid = if let Some(uname) = name {
                    let fresh_psid = freshen_functor_param_sig(tc.arena, psid, uname.as_str())?;
                    tc.env.insert_module(uname.as_str(), pst, fresh_psid, None);
                    fresh_psid
                } else {
                    psid
                };
                SemFunctorParam::Named {
                    name: name.clone(),
                    param_stamp: pst,
                    sig_id: bound_psid,
                }
            }
        };
        let inner = wrap_functor_sig_params(tc, rest, result);
        tc.env.pop_scope();
        let res_id = inner?;
        return Ok(tc.arena.alloc_sig(SemSig::Functor {
            param: sem_param,
            result: res_id,
        }));
    }
    check_mod_type(tc, result)
}

/// Applies `with type =`, `with type :=`, `with module =`, and `with module :=` constraints to `base_sig`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `base_sig` - Base [`SigId`].
/// * `constraints` - [`WithConstraint`] slice.
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// Refined [`SigId`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ModuleSignatureMismatch`] if a constrained component is missing.
pub(super) fn apply_with_constraints(
    tc: &mut TypeChecker<'_>,
    base_sig: SigId,
    constraints: &[WithConstraint],
    span: SourceSpan,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = tc.arena.get_sig(base_sig)?.clone() else {
        return Err(sig_err(
            tc,
            span,
            "with",
            "cannot apply 'with' constraints to a functor signature",
        ));
    };
    let mut stamp_subst: BTreeMap<StampId, TypeId> = BTreeMap::new();
    for c in constraints {
        apply_one_with_constraint(tc, c, &mut body, &mut stamp_subst, span)?;
    }
    if !stamp_subst.is_empty() {
        rewrite_body_stamps(tc.arena, &mut body, &stamp_subst)?;
    }
    Ok(tc.arena.alloc_sig(SemSig::Structure(body)))
}

/// Applies one [`WithConstraint`] to `body` and `stamp_subst`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `c` - Surface [`WithConstraint`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ModuleSignatureMismatch`] on missing components.
pub(super) fn apply_one_with_constraint(
    tc: &mut TypeChecker<'_>,
    c: &WithConstraint,
    body: &mut ModuleSigBody,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    match c {
        WithConstraint::TypeEq {
            params,
            path,
            private_flag,
            ty,
        } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), *private_flag, *ty, false),
                stamp_subst,
                span,
            )
        }
        WithConstraint::TypeSubst { params, path, ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), PrivateFlag::Public, *ty, true),
                stamp_subst,
                span,
            )
        }
        WithConstraint::ModuleEq { path, target } => {
            resolve_and_apply_with_module(tc, body, (path, target), false, stamp_subst, span)
        }
        WithConstraint::ModuleSubst { path, target } => {
            resolve_and_apply_with_module(tc, body, (path, target), true, stamp_subst, span)
        }
        WithConstraint::TypeRebind {
            params,
            path,
            manifest,
            private_flag,
            ..
        } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            apply_with_type_at_path(
                tc,
                body,
                &prefix,
                (params, path.name.as_str(), *private_flag, *manifest, false),
                stamp_subst,
                span,
            )
        }
        WithConstraint::ModuleTypeEq { path, sig_ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            let target_sig = check_mod_type(tc, *sig_ty)?;
            apply_with_mod_type_at_path(
                tc,
                body,
                &prefix,
                (mod_type_name_str(&path.name), target_sig, false),
                span,
            )
        }
        WithConstraint::ModuleTypeSubst { path, sig_ty } => {
            let prefix = split_optional_with_prefix(path.module_path.as_ref());
            let target_sig = check_mod_type(tc, *sig_ty)?;
            apply_with_mod_type_at_path(
                tc,
                body,
                &prefix,
                (mod_type_name_str(&path.name), target_sig, true),
                span,
            )
        }
    }
}

/// Resolves `target` and applies a `with module path = target` or `:= target` constraint to `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `binding` - Pair `(lhs_path, rhs_target)` module paths.
/// * `destructive` - `true` for destructive `:=`, `false` for sharing `=`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` substitution map.
/// * `span` - Constraint [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `target` or `lhs_path` is unbound or incompatible.
pub(super) fn resolve_and_apply_with_module(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    binding: (&ModPath, &ModPath),
    destructive: bool,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let (path, target) = binding;
    let (head, tail) = split_nonempty_with_mod_path(path);
    let (tst, tsig, _) =
        tc.env
            .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
    apply_with_module_at_path(
        tc,
        body,
        (&head, &tail),
        (tst, tsig, destructive),
        stamp_subst,
        span,
    )
}

/// Applies a `with module type S = MT` or `with module type S := MT` constraint at `prefix`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Target [`ModuleSigBody`].
/// * `prefix` - Submodule path prefix.
/// * `spec` - `(mt_name, target_sig, destructive)`.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ModuleSignatureMismatch`] on unbound submodule or module type.
pub(super) fn apply_with_mod_type_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    prefix: &[String],
    spec: (&str, SigId, bool),
    span: SourceSpan,
) -> OlangResult<()> {
    if let Some((head, tail)) = prefix.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with module type' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with module type' through functor submodule",
            ));
        };
        apply_with_mod_type_at_path(tc, &mut sub_body, tail, spec, span)?;
        let new_sub_sig = tc.arena.alloc_sig(SemSig::Structure(sub_body));
        body.modules.insert(
            head.clone(),
            SigModuleEntry {
                stamp: sub_entry.stamp,
                sig_id: new_sub_sig,
            },
        );
        return Ok(());
    }
    let (mt_name, target_sig, destructive) = spec;
    if !body.mod_types.contains_key(mt_name) {
        return Err(sig_err(
            tc,
            span,
            mt_name,
            "unbound module type in 'with module type'",
        ));
    }
    if destructive {
        body.mod_types.remove(mt_name);
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::ModuleType(n, _) if n == mt_name));
    } else {
        body.mod_types.insert(mt_name.to_owned(), target_sig);
        for it in &mut body.ordered_items {
            if let SigOrderedItem::ModuleType(n, slot) = it
                && n == mt_name
            {
                *slot = Some(target_sig);
            }
        }
    }
    Ok(())
}

/// Formats an optional `with type` submodule prefix into ordered segment names.
///
/// # Arguments
/// * `mp_opt` - Optional [`ModPath`] prefix.
///
/// # Returns
/// Ordered uppercase module segment names.
pub(super) fn split_optional_with_prefix(mp_opt: Option<&ModPath>) -> Vec<String> {
    mp_opt.map_or_else(Vec::new, |mp| {
        crate::resolve::format_mod_path(mp)
            .split('.')
            .map(str::to_owned)
            .collect()
    })
}

/// Splits a `with module` [`ModPath`] into `(first_segment, remaining_segments)`.
///
/// # Arguments
/// * `mp` - Target [`ModPath`].
///
/// # Returns
/// Pair `(head, tail)` of uppercase module segment names.
pub(super) fn split_nonempty_with_mod_path(mp: &ModPath) -> (String, Vec<String>) {
    let formatted = crate::resolve::format_mod_path(mp);
    let mut parts = formatted.split('.').map(str::to_owned);
    let head = parts.next().unwrap_or_default();
    let tail: Vec<String> = parts.collect();
    (head, tail)
}

/// Descends `prefix` inside `body` to apply a `with type =` or `with type :=` constraint (including parameterized types!).
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Target [`ModuleSigBody`].
/// * `prefix` - Submodule path prefix (`[]` for top-level `with type t`).
/// * `spec` - `(params, tname, private_flag, rhs_ty_id, destructive)`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ModuleSignatureMismatch`] on unbound submodule/type or arity mismatch.
pub(super) fn apply_with_type_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    prefix: &[String],
    spec: (
        &[olang_syntax::ast::TypeParam],
        &str,
        PrivateFlag,
        olang_types::compiler::TypeExprId,
        bool,
    ),
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    if let Some((head, tail)) = prefix.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with type' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with type' through functor submodule",
            ));
        };
        apply_with_type_at_path(tc, &mut sub_body, tail, spec, stamp_subst, span)?;
        let new_sub_sig = tc.arena.alloc_sig(SemSig::Structure(sub_body));
        body.modules.insert(
            head.clone(),
            SigModuleEntry {
                stamp: sub_entry.stamp,
                sig_id: new_sub_sig,
            },
        );
        return Ok(());
    }
    let (params, tname, private_flag, ty, destructive) = spec;
    let old_stamp = if destructive {
        let Some(st) = body.types.remove(tname) else {
            return Err(sig_err(tc, span, tname, "unbound type in 'with type :='"));
        };
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::Type(n, _) if n == tname));
        st
    } else {
        let Some(&st) = body.types.get(tname) else {
            return Err(sig_err(tc, span, tname, "unbound type in 'with type'"));
        };
        st
    };
    if tc
        .arena
        .get_type_decl(old_stamp)
        .is_some_and(|old_decl| old_decl.param_vars.len() != params.len())
    {
        return Err(sig_err(
            tc,
            span,
            tname,
            "type parameter arity mismatch in 'with type' constraint",
        ));
    }
    let (new_stamp, rhs_ty) = register_with_type_alias(tc, params, tname, private_flag, ty)?;
    if destructive {
        tc.arena.mark_destructive_alias(new_stamp);
        if params.is_empty() {
            stamp_subst.insert(old_stamp, rhs_ty);
        } else {
            let alias_con = tc.arena.alloc(Ty::Constr {
                stamp: new_stamp,
                display_name: tname.to_owned(),
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, alias_con);
        }
    } else {
        body.types.insert(tname.to_owned(), new_stamp);
        for item in &mut body.ordered_items {
            if let SigOrderedItem::Type(n, st) = item
                && n == tname
            {
                *st = new_stamp;
            }
        }
        if params.is_empty() && private_flag == PrivateFlag::Public {
            stamp_subst.insert(old_stamp, rhs_ty);
        } else {
            let alias_con = tc.arena.alloc(Ty::Constr {
                stamp: new_stamp,
                display_name: tname.to_owned(),
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, alias_con);
        }
    }
    Ok(())
}

/// Lowers and registers the replacement alias [`TypeDeclInfo`] for `with type`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `params` - Type parameter list.
/// * `tname` - Target type name.
/// * `private_flag` - [`PrivateFlag`].
/// * `ty` - Replacement [`olang_types::compiler::TypeExprId`].
///
/// # Returns
/// Pair `(new_stamp, rhs_ty)` registered in `tc.arena`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on type lowering failure.
pub(super) fn register_with_type_alias(
    tc: &mut TypeChecker<'_>,
    params: &[olang_syntax::ast::TypeParam],
    tname: &str,
    private_flag: PrivateFlag,
    ty: olang_types::compiler::TypeExprId,
) -> OlangResult<(StampId, TypeId)> {
    tc.type_var_env.clear();
    let mut pvars = Vec::with_capacity(params.len());
    for p in params {
        let (v, vty) = tc.arena.fresh_var(TypeLevel::ROOT);
        if let Some(n) = &p.name {
            tc.type_var_env.insert(n.clone(), vty);
        }
        pvars.push(v);
    }
    let rhs_ty = tc.lower_type_expr(ty)?;
    let new_stamp = tc.arena.fresh_stamp();
    tc.arena.register_type_decl(TypeDeclInfo {
        stamp: new_stamp,
        display_name: tname.to_owned(),
        param_vars: pvars,
        variances: params.iter().map(|p| p.variance).collect(),
        injectivities: params.iter().map(|p| p.injectivity).collect(),
        manifest: Some(rhs_ty),
        kind: SemTypeKind::Alias(rhs_ty),
        private_flag,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    Ok((new_stamp, rhs_ty))
}

/// Descends `path_parts` inside `body` to apply `with module M = Target` or `with module M := Target`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `path_parts` - `(head, tail)` submodule path segments.
/// * `target_spec` - `(target_stamp, target_sig_id, destructive)`.
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ModuleSignatureMismatch`] if any module component is missing.
pub(super) fn apply_with_module_at_path(
    tc: &mut TypeChecker<'_>,
    body: &mut ModuleSigBody,
    path_parts: (&str, &[String]),
    target_spec: (StampId, SigId, bool),
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let (head, tail) = path_parts;
    if let Some((next_head, next_tail)) = tail.split_first() {
        let Some(sub_entry) = body.modules.get(head).cloned() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound submodule in 'with module' path",
            ));
        };
        let SemSig::Structure(mut sub_body) = tc.arena.get_sig(sub_entry.sig_id)?.clone() else {
            return Err(sig_err(
                tc,
                span,
                head,
                "cannot project 'with module' through functor submodule",
            ));
        };
        apply_with_module_at_path(
            tc,
            &mut sub_body,
            (next_head, next_tail),
            target_spec,
            stamp_subst,
            span,
        )?;
        let new_sub_sig = tc.arena.alloc_sig(SemSig::Structure(sub_body));
        body.modules.insert(
            head.to_owned(),
            SigModuleEntry {
                stamp: sub_entry.stamp,
                sig_id: new_sub_sig,
            },
        );
        return Ok(());
    }
    let (tst, tsig, destructive) = target_spec;
    let old_entry = if destructive {
        let Some(removed) = body.modules.remove(head) else {
            return Err(sig_err(
                tc,
                span,
                head,
                "unbound module in 'with module :='",
            ));
        };
        body.ordered_items
            .retain(|it| !matches!(it, SigOrderedItem::Module(n) if n == head));
        body.dynamic_slots
            .retain(|s| !matches!(s, DynamicSlot::Module(n) if n == head));
        removed
    } else {
        let Some(existing) = body.modules.get(head).cloned() else {
            return Err(sig_err(tc, span, head, "unbound module in 'with module'"));
        };
        body.modules.insert(
            head.to_owned(),
            SigModuleEntry {
                stamp: tst,
                sig_id: tsig,
            },
        );
        existing
    };
    collect_module_type_sharing_subst(tc.arena, old_entry.sig_id, tsig, stamp_subst)
}

/// Aligns matching nested type stamps from `old_sig` onto `new_sig` when refining `with module`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `old_sig` - Replaced submodule [`SigId`].
/// * `new_sig` - Target submodule [`SigId`].
/// * `stamp_subst` - Destination `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn collect_module_type_sharing_subst(
    arena: &mut TypeArena,
    old_sig: SigId,
    new_sig: SigId,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    if let (SemSig::Structure(old_m), SemSig::Structure(new_m)) = (
        arena.get_sig(old_sig)?.clone(),
        arena.get_sig(new_sig)?.clone(),
    ) {
        for (tn, &ost) in &old_m.types {
            if let Some(&nst) = new_m.types.get(tn) {
                let disp = arena
                    .get_type_decl(nst)
                    .map_or(tn.as_str(), |d| d.display_name.as_str())
                    .to_owned();
                let repl = arena.alloc(Ty::Constr {
                    stamp: nst,
                    display_name: disp,
                    args: Vec::new(),
                });
                stamp_subst.insert(ost, repl);
            }
        }
        for (sub_n, old_sub) in &old_m.modules {
            if let Some(new_sub) = new_m.modules.get(sub_n) {
                collect_module_type_sharing_subst(
                    arena,
                    old_sub.sig_id,
                    new_sub.sig_id,
                    stamp_subst,
                )?;
            }
        }
    }
    Ok(())
}
