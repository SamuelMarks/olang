// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! GADTs, existential skolemization, escape checking, and OCaml 5.5 external-type refutation.
//!
//! Implements locally abstract types `(type a)`, GADT pattern-branch equation binding,
//! per-branch existential skolem instantiation, non-escape checks (`OlangError::GadtScopeEscape`)
//! covering both GADT existentials and OCaml 5.5 `let type` local stamps, and uninhabited
//! refutation clause (`| pat -> .`) verification.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{PolyVariantKind, PrivateFlag},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LowerIdent, TypeLevel, TypeVarId},
    span::SourceSpan,
};

use crate::{
    resolve::LexicalEnv,
    types::{
        CtorInfo, CtorPayload, FieldInfo, GadtFlag, PolyTagSpec, SemTypeKind, SkolemInfo,
        SkolemOrigin, Ty, TypeArena, TypeId, builtin_stamps,
    },
    unify::{UnifyMode, UnifySite, is_unifiable_speculative, unify},
};

/// Innermost speculative [`TypeLevel`] used inside rolled-back [`TypeArena::snapshot`] checks so
/// candidate constructor variables can unify with locally abstract skolems at any lexical depth.
pub(crate) const SPECULATIVE_LEVEL: TypeLevel = TypeLevel::new(u32::MAX);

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

/// Maximum recursion depth for joint GADT/variant inhabitability and emptiness proofs.
const MAX_INHABIT_DEPTH: u8 = 24;

/// Peels unification links, active GADT skolem equations, and public type aliases on `ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Starting [`TypeId`].
///
/// # Returns
/// Canonical non-alias [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn resolve_non_private_aliases(arena: &mut TypeArena, mut ty: TypeId) -> OlangResult<TypeId> {
    let mut fuel: u8 = 32;
    while fuel > 0 {
        fuel = fuel.saturating_sub(1);
        ty = arena.repr(ty)?;
        if let Ty::Constr { stamp, args, .. } = arena.get(ty)?.clone()
            && let Some(decl) = arena.get_type_decl(stamp)
            && decl.private_flag == PrivateFlag::Public
            && matches!(decl.kind, SemTypeKind::Alias(_))
            && let Some(expanded) = arena.expand_manifest(stamp, &args)?
        {
            ty = expanded;
            continue;
        }
        break;
    }
    Ok(ty)
}

/// Instantiates `ctor` at [`SPECULATIVE_LEVEL`] and unifies its return type with `scrutinee_ty` in
/// [`UnifyMode::GadtEquation`], leaving any bound GADT equations active in `arena` on success!
///
/// Callers must capture [`TypeArena::snapshot`] beforehand and call [`TypeArena::rollback`] once
/// downstream sub-column checking completes.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ctor` - Candidate [`CtorInfo`].
/// * `scrutinee_ty` - Target column [`TypeId`].
///
/// # Returns
/// `Ok(Some(payload))` if `ctor` can inhabit `scrutinee_ty` under active equations, or `Ok(None)` if incompatible.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(crate) fn instantiate_and_unify_ctor_speculative(
    arena: &mut TypeArena,
    ctor: &CtorInfo,
    scrutinee_ty: TypeId,
) -> OlangResult<Option<CtorPayload>> {
    let sub_snap = arena.snapshot();
    let inst = instantiate_ctor_expr(arena, ctor, SPECULATIVE_LEVEL)?;
    let dummy_site = UnifySite {
        file: std::path::PathBuf::new(),
        line: 1,
        column: 1,
    };
    if unify(
        arena,
        inst.ret_ty,
        scrutinee_ty,
        UnifyMode::GadtEquation,
        &dummy_site,
    )
    .is_ok()
    {
        Ok(Some(inst.payload))
    } else {
        arena.rollback(sub_snap);
        Ok(None)
    }
}

/// Extracts flattened component [`TypeId`]s from an instantiated [`CtorPayload`].
///
/// # Arguments
/// * `payload` - Instantiated [`CtorPayload`].
///
/// # Returns
/// Component [`TypeId`] vector (empty for `Nullary`).
#[must_use]
pub(crate) fn payload_component_types(payload: &CtorPayload) -> Vec<TypeId> {
    match payload {
        CtorPayload::Nullary => Vec::new(),
        CtorPayload::Tuple(ts) => ts.clone(),
        CtorPayload::InlineRecord(fs) => fs.iter().map(|f| f.field_ty).collect(),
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
    let inst = instantiate_ctor_expr(arena, ctor, SPECULATIVE_LEVEL)?;
    let ok = is_unifiable_speculative(arena, inst.ret_ty, scrutinee_ty, UnifyMode::GadtEquation);
    arena.rollback(snap);
    Ok(ok)
}

/// Tests whether `ctor` unifies with `scrutinee_ty` AND its instantiated payload is jointly inhabited.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (all speculative mutations are rolled back).
/// * `ctor` - Candidate [`CtorInfo`].
/// * `scrutinee_ty` - Target [`TypeId`].
///
/// # Returns
/// `Ok(true)` if at least one value constructed with `ctor` can inhabit `scrutinee_ty`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn is_ctor_inhabited_with_payload(
    arena: &mut TypeArena,
    ctor: &CtorInfo,
    scrutinee_ty: TypeId,
) -> OlangResult<bool> {
    let snap = arena.snapshot();
    let ok =
        if let Some(payload) = instantiate_and_unify_ctor_speculative(arena, ctor, scrutinee_ty)? {
            let comp_tys = payload_component_types(&payload);
            are_types_jointly_inhabited(arena, &comp_tys, 0)?
        } else {
            false
        };
    arena.rollback(snap);
    Ok(ok)
}

/// Verifies a refutation clause (`| pat -> .`): fails if any uncovered constructor of `scrutinee_ty`
/// matching `already_covered_ctors` exclusion is still inhabitable!
///
/// Recognizes nested uninhabited GADT payloads (`Some _` on `string ty option`), inline-record GADTs
/// (`Hold { proof = _ }` when `proof` is uninhabited), correlated GADT tuples, and nested refutable
/// GADT sub-patterns (whose exact sub-pattern reachability is confirmed by Maranget `is_useful`).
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
    let root = resolve_non_private_aliases(arena, scrutinee_ty)?;
    if let Some(ctor) = explicit_ctor {
        return verify_explicit_ctor_refutation(
            arena,
            root,
            already_covered_ctors,
            ctor,
            source_map,
            span,
        );
    }

    if is_type_provably_empty(arena, root, 0)? {
        return Ok(());
    }

    if let Ty::Constr { stamp, args, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
    {
        match decl.kind {
            SemTypeKind::Variant(ctors) => {
                for c in &ctors {
                    if already_covered_ctors.contains(&c.name) {
                        continue;
                    }
                    if is_ctor_inhabited_with_payload(arena, c, root)? {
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
            SemTypeKind::Record(fields) => {
                let field_tys =
                    instantiate_record_field_tys(arena, &decl.param_vars, &args, &fields)?;
                if types_contain_refutable_gadt(arena, &field_tys, 0)? {
                    return Ok(());
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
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

/// Verifies an explicit constructor refutation clause (`| Ctor sub_pat -> .`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `scrutinee_ty` - Canonical scrutinee [`TypeId`].
/// * `already_covered_ctors` - Constructor names matched by prior unguarded arms.
/// * `ctor` - Resolved head [`CtorInfo`].
/// * `source_map` - [`SourceMap`] for error reporting.
/// * `span` - Arm [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if `ctor` is inhabitable without any refutable GADT payload.
fn verify_explicit_ctor_refutation(
    arena: &mut TypeArena,
    scrutinee_ty: TypeId,
    already_covered_ctors: &BTreeSet<String>,
    ctor: &CtorInfo,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    if already_covered_ctors.contains(&ctor.name) {
        return Ok(());
    }
    let snap = arena.snapshot();
    let Some(payload) = instantiate_and_unify_ctor_speculative(arena, ctor, scrutinee_ty)? else {
        arena.rollback(snap);
        return Ok(());
    };
    let comp_tys = payload_component_types(&payload);
    let payload_empty = !are_types_jointly_inhabited(arena, &comp_tys, 0)?;
    let has_nested_refutable = !payload_empty && types_contain_refutable_gadt(arena, &comp_tys, 0)?;
    arena.rollback(snap);
    if payload_empty || has_nested_refutable {
        return Ok(());
    }
    Err(refutation_err(
        source_map,
        span,
        &format!("refutation clause for '{}' is inhabitable", ctor.name),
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
/// `Ok(true)` if the tuple refutation is structurally valid or contains a refutable GADT component.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if an uncovered non-GADT tuple constructor combination is inhabitable.
fn verify_tuple_refutation(
    arena: &mut TypeArena,
    slots: &[(Option<olang_types::compiler::LabelIdent>, TypeId)],
    covered: &BTreeSet<String>,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<bool> {
    let slot_tys: Vec<TypeId> = slots.iter().map(|(_, t)| *t).collect();
    if !are_types_jointly_inhabited(arena, &slot_tys, 0)? {
        return Ok(true);
    }
    let has_refutable_gadt = types_contain_refutable_gadt(arena, &slot_tys, 0)?;
    let mut slot_ctors: Vec<(TypeId, Vec<CtorInfo>)> = Vec::with_capacity(slots.len());
    for (_, sty) in slots {
        let sroot = resolve_non_private_aliases(arena, *sty)?;
        if let Ty::Constr { stamp, .. } = arena.get(sroot)?.clone()
            && let Some(decl) = arena.get_type_decl(stamp).cloned()
            && let SemTypeKind::Variant(ctors) = decl.kind
        {
            slot_ctors.push((sroot, ctors));
        } else {
            return Ok(has_refutable_gadt);
        }
    }
    let mut chosen = Vec::new();
    let product_res = check_tuple_ctor_product(
        arena,
        &slot_ctors,
        0,
        &mut chosen,
        covered,
        source_map,
        span,
    );
    if product_res.is_err() && has_refutable_gadt {
        return Ok(true);
    }
    product_res?;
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
/// Returns [`OlangError::PatternCheck`] if a joint combination unifies consistently and is uncovered.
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
    for c in ctors {
        let snap = arena.snapshot();
        if let Some(payload) = instantiate_and_unify_ctor_speculative(arena, c, *slot_ty)? {
            let comp_tys = payload_component_types(&payload);
            let payload_ok = are_types_jointly_inhabited(arena, &comp_tys, 0)?;
            if payload_ok {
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
        } else {
            arena.rollback(snap);
        }
    }
    Ok(())
}

/// Instantiates nominal record `fields` by substituting `param_vars -> args`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `param_vars` - Declared type parameter [`TypeVarId`]s.
/// * `args` - Concrete type argument [`TypeId`]s.
/// * `fields` - Declared [`FieldInfo`] slice.
///
/// # Returns
/// Vector of substituted field [`TypeId`]s.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn instantiate_record_field_tys(
    arena: &mut TypeArena,
    param_vars: &[TypeVarId],
    args: &[TypeId],
    fields: &[FieldInfo],
) -> OlangResult<Vec<TypeId>> {
    let mut subst = BTreeMap::new();
    for (&pv, &at) in param_vars.iter().zip(args.iter()) {
        subst.insert(pv, at);
    }
    let mut pm = BTreeMap::new();
    let mut om = BTreeMap::new();
    let mut out = Vec::with_capacity(fields.len());
    for f in fields {
        out.push(arena.substitute_vars(f.field_ty, &subst, &mut pm, &mut om)?);
    }
    Ok(out)
}

/// Checks whether `tys` contains a GADT (at `depth <= 8`) with at least one refutable/uninhabited constructor
/// or correlated multi-column GADT equation.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tys` - Candidate [`TypeId`] slice.
/// * `depth` - Recursion depth counter.
///
/// # Returns
/// `Ok(true)` if a nested GADT sub-pattern inside `tys` can be refuted.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn types_contain_refutable_gadt(
    arena: &mut TypeArena,
    tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    if depth > 8 {
        return Ok(false);
    }
    for &ty in tys {
        let root = resolve_non_private_aliases(arena, ty)?;
        match arena.get(root)?.clone() {
            Ty::Tuple(slots) => {
                let sub: Vec<TypeId> = slots.into_iter().map(|(_, t)| t).collect();
                if types_contain_refutable_gadt(arena, &sub, depth.saturating_add(1))? {
                    return Ok(true);
                }
            }
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                if display_name == "$inline_record"
                    && types_contain_refutable_gadt(arena, &args, depth.saturating_add(1))?
                {
                    return Ok(true);
                }
                if let Some(decl) = arena.get_type_decl(stamp).cloned()
                    && decl_contains_refutable_gadt(
                        arena,
                        root,
                        &decl.param_vars,
                        &args,
                        &decl.kind,
                        depth,
                    )?
                {
                    return Ok(true);
                }
            }
            Ty::PolyVariant(rid) => {
                let (_, row) = arena.repr_poly_row(rid)?;
                let mut payloads = Vec::new();
                for spec in row.tags.values() {
                    match spec {
                        PolyTagSpec::Nullary => {}
                        PolyTagSpec::Single(p) => payloads.push(*p),
                        PolyTagSpec::Conjunctive { payloads: ps, .. } => {
                            payloads.extend_from_slice(ps);
                        }
                    }
                }
                if types_contain_refutable_gadt(arena, &payloads, depth.saturating_add(1))? {
                    return Ok(true);
                }
            }
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::Object(_)
            | Ty::Package { .. } => {}
        }
    }
    Ok(false)
}

/// Inspects a resolved [`SemTypeKind`] body for refutable GADT constructors or nested refutable fields.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `root` - Scrutinee [`TypeId`].
/// * `param_vars` - Type declaration formal parameter [`TypeVarId`]s.
/// * `args` - Type constructor argument [`TypeId`]s.
/// * `kind` - [`SemTypeKind`] body.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if `kind` carries a refutable GADT constructor or nested refutable field/payload.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn decl_contains_refutable_gadt(
    arena: &mut TypeArena,
    root: TypeId,
    param_vars: &[TypeVarId],
    args: &[TypeId],
    kind: &SemTypeKind,
    depth: u8,
) -> OlangResult<bool> {
    match kind {
        SemTypeKind::Variant(ctors) => {
            if ctors.is_empty() {
                return Ok(true);
            }
            let any_gadt = ctors
                .iter()
                .any(|c| c.gadt_flag == GadtFlag::GeneralizedGadt);
            for c in ctors {
                let snap = arena.snapshot();
                let Some(payload) = instantiate_and_unify_ctor_speculative(arena, c, root)? else {
                    arena.rollback(snap);
                    return Ok(true);
                };
                let comp_tys = payload_component_types(&payload);
                let sub_empty = !are_types_jointly_inhabited(arena, &comp_tys, 0)?;
                let sub_refutable = !sub_empty
                    && types_contain_refutable_gadt(arena, &comp_tys, depth.saturating_add(1))?;
                arena.rollback(snap);
                if sub_empty || sub_refutable {
                    return Ok(true);
                }
            }
            Ok(any_gadt && args.iter().any(|&a| is_skolem_or_var(arena, a)))
        }
        SemTypeKind::Record(fields) => {
            let ftys = instantiate_record_field_tys(arena, param_vars, args, fields)?;
            types_contain_refutable_gadt(arena, &ftys, depth.saturating_add(1))
        }
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => Ok(false),
    }
}

/// Reports whether `ty` resolves to an unbound type variable or locally abstract skolem (which can
/// acquire correlated GADT equations across sibling columns).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Candidate [`TypeId`].
///
/// # Returns
/// `true` if `ty` resolves to [`Ty::Var`] or [`Ty::Skolem`].
fn is_skolem_or_var(arena: &TypeArena, ty: TypeId) -> bool {
    let peeled = arena.peel_aliases_and_links(ty);
    matches!(arena.get(peeled), Ok(Ty::Var(_) | Ty::Skolem(_)))
}

/// Tests whether a vector of column types `tys` is jointly inhabited under active GADT equations!
///
/// Propagates GADT equations left-to-right across `tys` using speculative [`TypeArena::snapshot`]
/// checkpoints so correlated columns like `[(a, int) eq, (a, bool) eq]` are recognized as jointly empty.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tys` - Remaining column [`TypeId`]s to satisfy simultaneously.
/// * `depth` - Structural expansion depth bound (`<= 24`).
///
/// # Returns
/// `Ok(true)` if at least one tuple of values simultaneously inhabits `tys`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(crate) fn are_types_jointly_inhabited(
    arena: &mut TypeArena,
    tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    if depth > MAX_INHABIT_DEPTH {
        return Ok(true);
    }
    let Some((&head_ty, tail_tys)) = tys.split_first() else {
        return Ok(true);
    };
    let root = resolve_non_private_aliases(arena, head_ty)?;
    match arena.get(root)?.clone() {
        Ty::Var(_)
        | Ty::Prim(_)
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::Object(_)
        | Ty::Package { .. } => are_types_jointly_inhabited(arena, tail_tys, depth),
        Ty::Tuple(slots) => {
            let mut next = Vec::with_capacity(slots.len().saturating_add(tail_tys.len()));
            for (_, st) in slots {
                next.push(st);
            }
            next.extend_from_slice(tail_tys);
            are_types_jointly_inhabited(arena, &next, depth.saturating_add(1))
        }
        Ty::PolyVariant(rid) => are_poly_row_and_tail_inhabited(arena, rid, tail_tys, depth),
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => are_constr_and_tail_inhabited(
            arena,
            root,
            (stamp, &display_name, &args),
            tail_tys,
            depth,
        ),
    }
}

/// Helper testing joint inhabitability when column 0 is a [`Ty::PolyVariant`] row `rid`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `rid` - Head [`crate::types::PolyRowId`].
/// * `tail_tys` - Remaining column [`TypeId`]s.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if `rid` and `tail_tys` are jointly inhabited.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn are_poly_row_and_tail_inhabited(
    arena: &mut TypeArena,
    rid: crate::types::PolyRowId,
    tail_tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    let row = arena.repr_poly_row(rid)?.1.clone();
    match row.kind {
        PolyVariantKind::Open => are_types_jointly_inhabited(arena, tail_tys, depth),
        PolyVariantKind::Exact | PolyVariantKind::Closed => {
            if row.tags.is_empty() {
                return Ok(false);
            }
            let mut candidate_payloads: Vec<TypeId> = Vec::new();
            for spec in row.tags.values() {
                match spec {
                    PolyTagSpec::Nullary
                    | PolyTagSpec::Conjunctive {
                        empty_present: olang_syntax::ast::PresenceFlag::Present,
                        ..
                    } => {
                        return are_types_jointly_inhabited(arena, tail_tys, depth);
                    }
                    PolyTagSpec::Single(p) => candidate_payloads.push(*p),
                    PolyTagSpec::Conjunctive {
                        empty_present: olang_syntax::ast::PresenceFlag::Absent,
                        payloads,
                    } => candidate_payloads.extend_from_slice(payloads),
                }
            }
            for p in candidate_payloads {
                let mut next = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
                next.push(p);
                next.extend_from_slice(tail_tys);
                if are_types_jointly_inhabited(arena, &next, depth.saturating_add(1))? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

/// Helper testing joint inhabitability when column 0 is a [`Ty::Constr`] node.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `root` - Canonical column-0 [`TypeId`].
/// * `constr_meta` - `(stamp, display_name, args)` of `root`.
/// * `tail_tys` - Remaining column [`TypeId`]s.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if `root` and `tail_tys` are jointly inhabited.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn are_constr_and_tail_inhabited(
    arena: &mut TypeArena,
    root: TypeId,
    constr_meta: (olang_types::compiler::StampId, &str, &[TypeId]),
    tail_tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    let (stamp, display_name, args) = constr_meta;
    if stamp == builtin_stamps::LIST
        || stamp == builtin_stamps::ARRAY
        || stamp == builtin_stamps::IARRAY
    {
        return are_types_jointly_inhabited(arena, tail_tys, depth);
    }
    if display_name == "$inline_record" {
        let mut next = Vec::with_capacity(args.len().saturating_add(tail_tys.len()));
        next.extend_from_slice(args);
        next.extend_from_slice(tail_tys);
        return are_types_jointly_inhabited(arena, &next, depth.saturating_add(1));
    }
    let Some(decl) = arena.get_type_decl(stamp).cloned() else {
        return are_types_jointly_inhabited(arena, tail_tys, depth);
    };
    match decl.kind {
        SemTypeKind::Abstract
        | SemTypeKind::Alias(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => are_types_jointly_inhabited(arena, tail_tys, depth),
        SemTypeKind::Record(fields) => {
            let mut next = instantiate_record_field_tys(arena, &decl.param_vars, args, &fields)?;
            next.extend_from_slice(tail_tys);
            are_types_jointly_inhabited(arena, &next, depth.saturating_add(1))
        }
        SemTypeKind::Variant(ctors) => {
            let step = if ctors.len() <= 1 {
                1
            } else if ctors.len() <= 8 {
                6
            } else {
                12
            };
            for want_nullary in [true, false] {
                for c in &ctors {
                    if matches!(c.payload, CtorPayload::Nullary) != want_nullary {
                        continue;
                    }
                    let snap = arena.snapshot();
                    if let Some(payload) = instantiate_and_unify_ctor_speculative(arena, c, root)? {
                        let mut next = payload_component_types(&payload);
                        next.extend_from_slice(tail_tys);
                        let ok =
                            are_types_jointly_inhabited(arena, &next, depth.saturating_add(step))?;
                        arena.rollback(snap);
                        if ok {
                            return Ok(true);
                        }
                    } else {
                        arena.rollback(snap);
                    }
                }
            }
            Ok(false)
        }
    }
}

/// Bounded solver checking whether `ty` is an empty variant, unsatisfiable GADT (including 5.5 `external` types),
/// or product/record/inline-record carrying an uninhabited component.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate [`TypeId`].
/// * `depth` - Recursion depth counter (`<= 24`).
///
/// # Returns
/// `Ok(true)` if `ty` has zero inhabitants.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn is_type_provably_empty(arena: &mut TypeArena, ty: TypeId, depth: u8) -> OlangResult<bool> {
    if depth > MAX_INHABIT_DEPTH {
        return Ok(false);
    }
    Ok(!are_types_jointly_inhabited(
        arena,
        std::slice::from_ref(&ty),
        depth,
    )?)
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
