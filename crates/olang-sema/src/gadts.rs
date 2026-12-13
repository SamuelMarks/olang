// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! GADTs, existential skolemization, escape checking, and OCaml 5.5 external-type refutation.
//!
//! Implements locally abstract types `(type a)`, GADT pattern-branch equation binding,
//! per-branch existential skolem instantiation, non-escape checks (`OlangError::GadtScopeEscape`)
//! covering both GADT existentials and OCaml 5.5 `let type` local stamps, and uninhabited
//! refutation clause (`| pat -> .`) verification.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::source_map::SourceMap;
use olang_types::{
    compiler::{LowerIdent, TypeLevel, TypeVarId},
    span::SourceSpan,
};

use crate::{
    resolve::LexicalEnv,
    types::{
        CtorInfo, CtorPayload, FieldInfo, GadtFlag, PolyTagSpec, SemTypeKind, SkolemInfo,
        SkolemOrigin, Ty, TypeArena, TypeId,
    },
    unify::{UnifyMode, UnifySite, is_unifiable_speculative, unify},
};

/// Instantiated constructor result for expression construction vs pattern matching.
#[derive(Clone, Debug)]
pub struct InstantiatedCtor {
    /// Instantiated payload shape.
    pub payload: CtorPayload,
    /// Instantiated return [`TypeId`] (`owner_stamp` applied to `ret_args`).
    pub ret_ty: TypeId,
    /// Existential skolems minted when matching a GADT constructor in pattern position.
    pub minted_existentials: Vec<SkolemInfo>,
}

/// Registers `(type a b)` locally abstract type parameters in `env` at [`TypeLevel::ROOT`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `names` - Locally abstract type identifiers.
/// * `scope_depth` - Active scope depth for escape checking.
///
/// # Returns
/// Vector of minted [`SkolemInfo`]s.
pub fn bind_locally_abstract_types(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    names: &[LowerIdent],
    scope_depth: u32,
) -> Vec<SkolemInfo> {
    bind_locally_abstract_types_at_level(arena, env, names, scope_depth, TypeLevel::ROOT)
}

/// Registers `(type a b)` locally abstract type parameters in `env` at `level`, returning minted [`SkolemInfo`]s.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `names` - Locally abstract type identifiers.
/// * `scope_depth` - Active scope depth for escape checking.
/// * `level` - Creation [`TypeLevel`] preventing outer unification variables from capturing local types.
///
/// # Returns
/// Vector of minted [`SkolemInfo`]s.
pub fn bind_locally_abstract_types_at_level(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    names: &[LowerIdent],
    scope_depth: u32,
    level: TypeLevel,
) -> Vec<SkolemInfo> {
    let mut out = Vec::with_capacity(names.len());
    for n in names {
        let (sk, ty) = arena.fresh_skolem_at_level(
            n.as_str(),
            scope_depth,
            level,
            SkolemOrigin::LocallyAbstract,
        );
        env.insert_rigid_type(n.as_str(), ty);
        out.push(sk);
    }
    out
}

/// Instantiates a [`CtorInfo`] for an expression (`Some 42`, `VCons (x, xs)`, `Pack v`).
///
/// Both universal and existential variables become fresh unification variables at `level`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctor` - Resolved [`CtorInfo`].
/// * `level` - Active [`TypeLevel`].
///
/// # Returns
/// [`InstantiatedCtor`] with fresh unification variables.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn instantiate_ctor_expr(
    arena: &mut TypeArena,
    ctor: &CtorInfo,
    level: TypeLevel,
) -> OlangResult<InstantiatedCtor> {
    let mut subst: BTreeMap<TypeVarId, TypeId> = BTreeMap::new();
    for &uv in &ctor.universal_vars {
        let (_, fresh) = arena.fresh_var(level);
        subst.insert(uv, fresh);
    }
    for (_, ev) in &ctor.existential_vars {
        let (_, fresh) = arena.fresh_var(level);
        subst.insert(*ev, fresh);
    }
    build_instantiated_ctor(arena, ctor, &subst, Vec::new())
}

/// Instantiates a [`CtorInfo`] in pattern position, minting rigid [`SkolemOrigin::Existential`]s!
///
/// If explicit `(type a b)` binders were written on the constructor pattern (`explicit_binders`),
/// they name the existential skolems and are bound in `env` for the arm body.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `ctor` - Resolved [`CtorInfo`].
/// * `explicit_binders` - Optional `(type a)` binders written on `Pattern::Construct`.
/// * `level` - Active [`TypeLevel`].
/// * `scope_depth` - Branch scope depth for existential non-escape checking.
///
/// # Returns
/// [`InstantiatedCtor`] including `minted_existentials`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn instantiate_ctor_pat(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    ctor: &CtorInfo,
    explicit_binders: &[LowerIdent],
    level: TypeLevel,
    scope_depth: u32,
) -> OlangResult<InstantiatedCtor> {
    let mut subst: BTreeMap<TypeVarId, TypeId> = BTreeMap::new();
    for &uv in &ctor.universal_vars {
        let (_, fresh) = arena.fresh_var(level);
        subst.insert(uv, fresh);
    }
    let mut minted = Vec::with_capacity(ctor.existential_vars.len());
    for (idx, (orig_name, ev)) in ctor.existential_vars.iter().enumerate() {
        let sk_name = explicit_binders
            .get(idx)
            .map_or_else(|| format!("${orig_name}"), |id| id.as_str().to_owned());
        let (sk_info, sk_ty) =
            arena.fresh_skolem_at_level(&sk_name, scope_depth, level, SkolemOrigin::Existential);
        if let Some(explicit) = explicit_binders.get(idx) {
            env.insert_rigid_type(explicit.as_str(), sk_ty);
        }
        subst.insert(*ev, sk_ty);
        minted.push(sk_info);
    }
    build_instantiated_ctor(arena, ctor, &subst, minted)
}

/// Applies `subst` to `ctor`'s payload and return type arguments.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctor` - Source [`CtorInfo`].
/// * `subst` - Mapping from constructor [`TypeVarId`]s to fresh [`TypeId`]s / skolems.
/// * `minted_existentials` - Existential skolems minted for pattern branches.
///
/// # Returns
/// Substituted [`InstantiatedCtor`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn build_instantiated_ctor(
    arena: &mut TypeArena,
    ctor: &CtorInfo,
    subst: &BTreeMap<TypeVarId, TypeId>,
    minted_existentials: Vec<SkolemInfo>,
) -> OlangResult<InstantiatedCtor> {
    let mut pm = BTreeMap::new();
    let mut om = BTreeMap::new();
    let payload = match &ctor.payload {
        CtorPayload::Nullary => CtorPayload::Nullary,
        CtorPayload::Tuple(tys) => {
            let mut inst = Vec::with_capacity(tys.len());
            for &t in tys {
                inst.push(arena.substitute_vars(t, subst, &mut pm, &mut om)?);
            }
            CtorPayload::Tuple(inst)
        }
        CtorPayload::InlineRecord(fields) => {
            let mut inst_fields = Vec::with_capacity(fields.len());
            for f in fields {
                let fty = arena.substitute_vars(f.field_ty, subst, &mut pm, &mut om)?;
                inst_fields.push(FieldInfo {
                    field_ty: fty,
                    ..f.clone()
                });
            }
            CtorPayload::InlineRecord(inst_fields)
        }
    };

    let mut ret_args = Vec::with_capacity(ctor.ret_args.len());
    for &ra in &ctor.ret_args {
        ret_args.push(arena.substitute_vars(ra, subst, &mut pm, &mut om)?);
    }
    let ret_ty = if ctor.owner_stamp == crate::types::PrimTy::Exn.builtin_stamp() {
        arena.alloc(Ty::Prim(crate::types::PrimTy::Exn))
    } else {
        arena.alloc(Ty::Constr {
            stamp: ctor.owner_stamp,
            display_name: ctor.owner_name.clone(),
            args: ret_args,
        })
    };
    Ok(InstantiatedCtor {
        payload,
        ret_ty,
        minted_existentials,
    })
}

/// Unifies a matched constructor's return type against the scrutinee type, enabling GADT equations.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctor_flag` - [`GadtFlag`] of the matched constructor.
/// * `ctor_ret` - Instantiated constructor return [`TypeId`].
/// * `scrutinee_ty` - Scrutinee [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if the constructor cannot match `scrutinee_ty`.
pub fn unify_ctor_pattern_head(
    arena: &mut TypeArena,
    ctor_flag: GadtFlag,
    ctor_ret: TypeId,
    scrutinee_ty: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let mode = match ctor_flag {
        GadtFlag::StandardAdt => UnifyMode::Standard,
        GadtFlag::GeneralizedGadt => UnifyMode::GadtEquation,
    };
    unify(arena, ctor_ret, scrutinee_ty, mode, site)
}

/// Verifies that `ty` contains no existential skolem or OCaml 5.5 local `let type` constructor
/// introduced at `scope_depth >= min_forbidden_depth`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Result [`TypeId`] escaping the scope.
/// * `min_forbidden_depth` - Inner scope depth whose skolems/stamps must not escape.
/// * `source_map` - [`SourceMap`] for error location.
/// * `span` - Expression [`SourceSpan`] reported on escape.
///
/// # Errors
/// Returns [`OlangError::GadtScopeEscape`] if an existential skolem or local generative type escapes.
pub fn check_no_scope_escape(
    arena: &TypeArena,
    ty: TypeId,
    min_forbidden_depth: u32,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    let mut visited = BTreeSet::new();
    if let Some(escaping_name) = find_escaping_type(arena, ty, min_forbidden_depth, &mut visited)? {
        let loc = source_map.resolve_offset(span.start());
        return Err(OlangError::GadtScopeEscape {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            skolem_name: escaping_name,
        });
    }
    Ok(())
}

/// Walks `ty` looking for any [`SkolemOrigin::Existential`] or local `TypeDeclInfo` at `>= min_depth`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Current [`TypeId`].
/// * `min_depth` - Minimum forbidden `scope_depth`.
/// * `visited` - Cycle guard set.
///
/// # Returns
/// `Ok(Some(name))` on the first escaping type found, or `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn find_escaping_type(
    arena: &TypeArena,
    ty: TypeId,
    min_depth: u32,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<Option<String>> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(None);
    }
    match arena.get(root)? {
        Ty::Skolem(sk) => {
            if sk.origin == SkolemOrigin::Existential && sk.scope_depth >= min_depth {
                return Ok(Some(sk.name.clone()));
            }
            Ok(None)
        }
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => {
            if let Some(decl) = arena.get_type_decl(*stamp)
                && let Some(local_depth) = decl.local_scope_depth
                && local_depth >= min_depth
            {
                return Ok(Some(display_name.clone()));
            }
            for &a in args {
                if let Some(esc) = find_escaping_type(arena, a, min_depth, visited)? {
                    return Ok(Some(esc));
                }
            }
            Ok(None)
        }
        Ty::Var(_) | Ty::Prim(_) => Ok(None),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                if let Some(esc) = find_escaping_type(arena, *sub, min_depth, visited)? {
                    return Ok(Some(esc));
                }
            }
            Ok(None)
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            if let Some(esc) = find_escaping_type(arena, *domain, min_depth, visited)? {
                return Ok(Some(esc));
            }
            find_escaping_type(arena, *codomain, min_depth, visited)
        }
        Ty::ModArrow { codomain, .. } => find_escaping_type(arena, *codomain, min_depth, visited),
        Ty::Poly(scheme) => find_escaping_type(arena, scheme.body, min_depth, visited),
        Ty::PolyVariant(row_id) => {
            let (_, row) = arena.repr_poly_row(*row_id)?;
            for spec in row.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        if let Some(esc) = find_escaping_type(arena, *p, min_depth, visited)? {
                            return Ok(Some(esc));
                        }
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for &p in payloads {
                            if let Some(esc) = find_escaping_type(arena, p, min_depth, visited)? {
                                return Ok(Some(esc));
                            }
                        }
                    }
                }
            }
            Ok(None)
        }
        Ty::Object(obj_id) => {
            let (_, row) = arena.repr_obj_row(*obj_id)?;
            for entry in row.methods.values() {
                if let Some(esc) = find_escaping_type(arena, entry.ty, min_depth, visited)? {
                    return Ok(Some(esc));
                }
            }
            Ok(None)
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                if let Some(esc) = find_escaping_type(arena, *ct, min_depth, visited)? {
                    return Ok(Some(esc));
                }
            }
            Ok(None)
        }
    }
}

/// Tests whether a variant/GADT constructor `ctor` can inhabit `scrutinee_ty`.
///
/// Incorporates OCaml 5.5 nominal `external "tag"` inequality axioms automatically because distinct
/// `TypeDeclKind::External` declarations receive distinct non-alias [`olang_types::compiler::StampId`]s in [`TypeArena`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (all speculative mutations are rolled back).
/// * `ctor` - Candidate [`CtorInfo`].
/// * `scrutinee_ty` - Scrutinee [`TypeId`].
///
/// # Returns
/// `Ok(true)` if `ctor` can inhabit `scrutinee_ty`; `Ok(false)` if provably uninhabited.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn is_ctor_inhabited(
    arena: &mut TypeArena,
    ctor: &CtorInfo,
    scrutinee_ty: TypeId,
) -> OlangResult<bool> {
    let snap = arena.snapshot();
    let inst = instantiate_ctor_expr(arena, ctor, TypeLevel::ROOT)?;
    let ok = is_unifiable_speculative(arena, inst.ret_ty, scrutinee_ty, UnifyMode::GadtEquation);
    arena.rollback(snap);
    Ok(ok)
}

/// Verifies a refutation clause (`| pat -> .`): fails if any uncovered constructor of `scrutinee_ty`
/// matching `covered_ctors` exclusion is still inhabitable!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `scrutinee_ty` - Scrutinee [`TypeId`].
/// * `already_covered_ctors` - Constructor names already matched by prior unguarded arms.
/// * `explicit_ctor` - Optional specific constructor named in `| Ctor _ -> .` (`None` for `| _ -> .`).
/// * `source_map` - [`SourceMap`] for error reporting.
/// * `span` - Arm [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if the refuted pattern is actually inhabitable.
pub fn verify_refutation_clause(
    arena: &mut TypeArena,
    scrutinee_ty: TypeId,
    already_covered_ctors: &BTreeSet<String>,
    explicit_ctor: Option<&CtorInfo>,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    if let Some(ctor) = explicit_ctor {
        if is_ctor_inhabited(arena, ctor, scrutinee_ty)? && !ctor_payload_uninhabited(arena, ctor)?
        {
            return Err(refutation_err(
                source_map,
                span,
                &format!("refutation clause for '{}' is inhabitable", ctor.name),
            ));
        }
        return Ok(());
    }

    let root = arena.repr(scrutinee_ty)?;
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
    {
        for c in &ctors {
            if already_covered_ctors.contains(&c.name) {
                continue;
            }
            if is_ctor_inhabited(arena, c, scrutinee_ty)? && !ctor_payload_uninhabited(arena, c)? {
                return Err(refutation_err(
                    source_map,
                    span,
                    &format!(
                        "refutation clause '.' cannot discharge inhabitable constructor '{}'",
                        c.name
                    ),
                ));
            }
        }
        return Ok(());
    }

    if let Ty::Tuple(slots) = arena.get(root)?.clone()
        && verify_tuple_refutation(arena, &slots, already_covered_ctors, source_map, span)?
    {
        return Ok(());
    }

    Err(refutation_err(
        source_map,
        span,
        "refutation clause '.' requires an uninhabited GADT or empty variant scrutinee",
    ))
}

/// Verifies `.` refutation over a tuple of GADT scrutinees (`match va, vb with ... | _, _ -> .`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `slots` - Tuple element `(Option<LabelIdent>, TypeId)` slice.
/// * `covered` - Comma-joined tuple constructor keys already matched (`"Nil,Nil"`).
/// * `source_map` - [`SourceMap`].
/// * `span` - Arm [`SourceSpan`].
///
/// # Returns
/// `Ok(true)` if all slots are variant/GADT types and all uncovered combinations are uninhabited.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if an uncovered tuple constructor combination is inhabitable.
fn verify_tuple_refutation(
    arena: &mut TypeArena,
    slots: &[(Option<olang_types::compiler::LabelIdent>, TypeId)],
    covered: &BTreeSet<String>,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<bool> {
    let mut slot_ctors: Vec<(TypeId, Vec<CtorInfo>)> = Vec::with_capacity(slots.len());
    for (_, sty) in slots {
        let sroot = arena.repr(*sty)?;
        if let Ty::Constr { stamp, .. } = arena.get(sroot)?.clone()
            && let Some(decl) = arena.get_type_decl(stamp).cloned()
            && let SemTypeKind::Variant(ctors) = decl.kind
        {
            slot_ctors.push((*sty, ctors));
        } else {
            return Ok(false);
        }
    }
    let mut chosen = Vec::new();
    check_tuple_ctor_product(
        arena,
        &slot_ctors,
        0,
        &mut chosen,
        covered,
        source_map,
        span,
    )?;
    Ok(true)
}

/// Recursively tests joint inhabitability of constructor combinations across tuple GADT slots.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `slot_ctors` - `(slot_ty, ctors)` per tuple component.
/// * `idx` - Current tuple index.
/// * `chosen` - Chosen constructor names for `0..idx`.
/// * `covered` - Already-matched comma-joined keys.
/// * `source_map` - [`SourceMap`].
/// * `span` - Arm [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if a joint combination unifies consistently.
fn check_tuple_ctor_product(
    arena: &mut TypeArena,
    slot_ctors: &[(TypeId, Vec<CtorInfo>)],
    idx: usize,
    chosen: &mut Vec<String>,
    covered: &BTreeSet<String>,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    let Some((slot_ty, ctors)) = slot_ctors.get(idx) else {
        let key = chosen.join(",");
        if !covered.contains(&key) {
            return Err(refutation_err(
                source_map,
                span,
                &format!("refutation clause '.' cannot discharge inhabitable tuple ({key})"),
            ));
        }
        return Ok(());
    };
    let dummy_site = UnifySite {
        file: std::path::PathBuf::new(),
        line: 1,
        column: 1,
    };
    for c in ctors {
        let snap = arena.snapshot();
        let inst = instantiate_ctor_expr(arena, c, TypeLevel::ROOT)?;
        let ok = unify(
            arena,
            inst.ret_ty,
            *slot_ty,
            UnifyMode::GadtEquation,
            &dummy_site,
        )
        .is_ok();
        if ok {
            chosen.push(c.name.clone());
            let sub_res = check_tuple_ctor_product(
                arena,
                slot_ctors,
                idx.saturating_add(1),
                chosen,
                covered,
                source_map,
                span,
            );
            let _ = chosen.pop();
            arena.rollback(snap);
            sub_res?;
        } else {
            arena.rollback(snap);
        }
    }
    Ok(())
}

/// Checks if a constructor carries an empty/uninhabited GADT equality witness payload (e.g. `(t1, t2) eq` where `t1 != t2`).
///
/// Includes OCaml 5.5 `type a = external "x"` vs `type b = external "y"` nominal inequality!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctor` - [`CtorInfo`] whose payload arguments are inspected.
///
/// # Returns
/// `Ok(true)` if at least one payload argument type has zero inhabitants.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn ctor_payload_uninhabited(arena: &mut TypeArena, ctor: &CtorInfo) -> OlangResult<bool> {
    let snap = arena.snapshot();
    let inst = instantiate_ctor_expr(arena, ctor, TypeLevel::ROOT)?;
    let mut empty = false;
    if let CtorPayload::Tuple(args) = &inst.payload {
        for &arg_ty in args {
            if is_type_provably_empty(arena, arg_ty, 0)? {
                empty = true;
                break;
            }
        }
    }
    arena.rollback(snap);
    Ok(empty)
}

/// Bounded solver checking whether `ty` is an empty variant or unsatisfiable GADT (including 5.5 `external` types).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate [`TypeId`].
/// * `depth` - Recursion depth counter (`<= 3`).
///
/// # Returns
/// `Ok(true)` if `ty` has zero inhabitants.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn is_type_provably_empty(arena: &mut TypeArena, ty: TypeId, depth: u8) -> OlangResult<bool> {
    if depth > 3 {
        return Ok(false);
    }
    let root = arena.repr(ty)?;
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
    {
        for c in &ctors {
            if is_ctor_inhabited(arena, c, root)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    Ok(false)
}

/// Builds a [`OlangError::PatternCheck`] at `span`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`].
/// * `span` - Offending [`SourceSpan`].
/// * `reason` - Detailed message.
///
/// # Returns
/// [`OlangError::PatternCheck`].
fn refutation_err(source_map: &SourceMap, span: SourceSpan, reason: &str) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::PatternCheck {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        reason: reason.to_owned(),
    }
}
