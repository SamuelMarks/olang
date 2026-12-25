// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Class `new` instantiation and structural object / polymorphic-variant `:>` subtyping.

use crate::checker::TypeChecker;
use crate::types::ObjMethodEntry;
use crate::types::ObjRowId;
use crate::types::ObjRowState;
use crate::types::PolyTagSpec;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::unify::UnifyMode;
use crate::unify::UnifySite;
use crate::unify::constructor_param_variance;
use crate::unify::labels_equal;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeVarId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Checks `new class_path` instantiation, forbidding `virtual` classes!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `path` - Qualified class path.
/// * `span` - [`SourceSpan`] of `new ...`.
///
/// # Returns
/// Instantiated class constructor [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] if the class is unbound or `virtual`.
pub fn check_new_instance(
    tc: &mut TypeChecker<'_>,
    path: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    span: SourceSpan,
) -> OlangResult<TypeId> {
    let info = tc
        .env
        .resolve_class(tc.arena, path, false, tc.source_map, span, tc.symbols)?;
    if info.virtual_flag == VirtualFlag::Virtual || !info.virtual_members.is_empty() {
        let loc = tc.source_map.resolve_offset(span.start());
        return Err(OlangError::TypeMismatch {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            expected_ty: String::from("concrete class"),
            actual_ty: format!("virtual class {}", info.name),
            detail: format!("cannot instantiate virtual class '{}'", info.name),
        });
    }
    let scheme = TypeScheme {
        vars: info.type_params,
        body: info.constructor_ty,
    };
    let inst = tc.arena.instantiate(&scheme, tc.level)?;
    close_self_walk(tc.arena, inst, &info.public_methods, &mut BTreeSet::new())?;
    Ok(inst)
}

/// Recursively seals cloned open `'self` [`crate::types::ObjRowId`]s matching `public_methods` inside `ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Inspected [`TypeId`].
/// * `public_methods` - Public method table of the instantiated class.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn close_self_walk(
    arena: &mut TypeArena,
    ty: TypeId,
    public_methods: &BTreeMap<String, TypeId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let r = arena.repr(ty)?;
    if !visited.insert(r) {
        return Ok(());
    }
    match arena.get(r)?.clone() {
        Ty::Arrow {
            domain, codomain, ..
        } => {
            close_self_walk(arena, domain, public_methods, visited)?;
            close_self_walk(arena, codomain, public_methods, visited)
        }
        Ty::Tuple(items) => {
            for (_, sub) in items {
                close_self_walk(arena, sub, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Constr { args, .. } => {
            for a in args {
                close_self_walk(arena, a, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Poly(scheme) => close_self_walk(arena, scheme.body, public_methods, visited),
        Ty::Object(oid) => {
            let (canon, row) = arena.repr_obj_row(oid)?;
            let row_cloned = row.clone();
            if row_cloned.open_flag == ClosedFlag::Open
                && row_cloned.methods.keys().eq(public_methods.keys())
            {
                arena.set_obj_row(
                    canon,
                    ObjRowState {
                        open_flag: ClosedFlag::Closed,
                        ..row_cloned.clone()
                    },
                )?;
            }
            for entry in row_cloned.methods.values() {
                close_self_walk(arena, entry.ty, public_methods, visited)?;
            }
            Ok(())
        }
        Ty::Var(_)
        | Ty::Prim(_)
        | Ty::Skolem(_)
        | Ty::ModArrow { .. }
        | Ty::PolyVariant(_)
        | Ty::Package { .. } => Ok(()),
    }
}

/// Checks structural width and depth subtyping `sub <: sup` for `(expr :> target)` coercions!
///
/// Supports:
/// * Object width & covariant method depth subtyping (`< m1 : sub1; m2 : t2 > <: < m1 : sup1 >`).
/// * Polymorphic variant subset & covariant payload depth subtyping (`` [ `A ] <: [ `A | `B ] ``).
/// * Covariant container depth subtyping (`sub list <: sup list`, `sub option <: sup option`, `sub iarray <: sup iarray`).
/// * Tuple depth subtyping and function arrow contravariant-domain / covariant-codomain subtyping.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sub` - Subtype [`TypeId`].
/// * `sup` - Supertype [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `sub` cannot be coerced to `sup`.
pub fn check_subtype(
    arena: &mut TypeArena,
    sub: TypeId,
    sup: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let snap = arena.snapshot();
    let mut visited = BTreeSet::new();
    let res = subtype_inner(arena, sub, sup, site, &mut visited);
    if res.is_err() {
        arena.rollback(snap);
    }
    res
}

/// Coinductive structural subtyping worker.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sub` - Subtype [`TypeId`].
/// * `sup` - Supertype [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `sub` is not a subtype of `sup`.
pub(super) fn subtype_inner(
    arena: &mut TypeArena,
    sub: TypeId,
    sup: TypeId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let a = arena.repr(sub)?;
    let b = arena.repr(sup)?;
    if a == b || !visited.insert((a, b)) {
        return Ok(());
    }

    let left = arena.get(a)?.clone();
    let right = arena.get(b)?.clone();

    if let Ty::Constr {
        stamp: sa,
        args: ref aa,
        ..
    } = left
    {
        let same_head = matches!(&right, Ty::Constr { stamp: sb, .. } if *sb == sa);
        if !same_head && let Some(exp_a) = arena.expand_manifest_including_private(sa, aa)? {
            return subtype_inner(arena, exp_a, b, site, visited);
        }
    }
    if let Ty::Constr {
        stamp: sb,
        args: ref ab,
        ..
    } = right
        && let Some(exp_b) = arena.expand_manifest(sb, ab)?
    {
        return subtype_inner(arena, a, exp_b, site, visited);
    }

    if let (Ty::Var(va), Ty::Object(ob)) = (&left, &right) {
        return coerce_unknown_var_to_open_object(arena, a, *va, *ob, site);
    }
    if matches!(left, Ty::Var(_)) || matches!(right, Ty::Var(_)) {
        return unify(arena, a, b, UnifyMode::Standard, site);
    }

    match (left, right) {
        (Ty::Object(oa), Ty::Object(ob)) => subtype_obj_rows(arena, a, b, oa, ob, site, visited),
        (Ty::PolyVariant(ra), Ty::PolyVariant(rb)) => {
            subtype_poly_rows(arena, a, b, ra, rb, site, visited)
        }
        (Ty::Tuple(ia), Ty::Tuple(ib)) if ia.len() == ib.len() => {
            for ((la, ta), (lb, tb)) in ia.iter().zip(ib.iter()) {
                if la != lb {
                    return Err(site.mismatch(arena, a, b, "tuple label mismatch in coercion"));
                }
                subtype_inner(arena, *ta, *tb, site, visited)?;
            }
            Ok(())
        }
        (
            Ty::Arrow {
                label: la,
                domain: da,
                codomain: ca,
            },
            Ty::Arrow {
                label: lb,
                domain: db,
                codomain: cb,
            },
        ) if labels_equal(&la, &lb) => {
            subtype_inner(arena, db, da, site, visited)?;
            subtype_inner(arena, ca, cb, site, visited)
        }
        (
            Ty::ModArrow {
                param_stamp: pa,
                sig_id: sa,
                codomain: ca,
                ..
            },
            Ty::ModArrow {
                sig_id: sb,
                codomain: cb,
                ..
            },
        ) => subtype_mod_arrows(arena, (a, b), (pa, sa, ca), (sb, cb), site, visited),
        (
            Ty::Constr {
                stamp: sa,
                args: aa,
                ..
            },
            Ty::Constr {
                stamp: sb,
                args: ab,
                ..
            },
        ) if sa == sb && aa.len() == ab.len() => {
            subtype_same_head_constr(arena, sa, (&aa, &ab), site, visited)
        }
        _ => unify(arena, a, b, UnifyMode::Standard, site),
    }
}

/// Checks contravariant signature subsumption and dependent codomain subtyping for `Ty::ModArrow`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ab` - `(sub_ty, sup_ty)` [`TypeId`] pair for diagnostics.
/// * `lhs_arrow` - `(param_stamp, sig_id, codomain)` of the subtype arrow.
/// * `rhs_arrow` - `(sig_id, codomain)` of the supertype arrow.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] if `sup_sig` does not subsume `sub_sig` or substituted codomains fail subtyping.
pub(super) fn subtype_mod_arrows(
    arena: &mut TypeArena,
    ab: (TypeId, TypeId),
    lhs_arrow: (StampId, crate::types::SigId, TypeId),
    rhs_arrow: (crate::types::SigId, TypeId),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (a, b) = ab;
    let (pa, sa, ca) = lhs_arrow;
    let (sb, cb) = rhs_arrow;
    let _ = crate::modules::check_arena_sig_subsumption_at_site(arena, sb, sa, site)
        .map_err(|_| site.mismatch(arena, a, b, "module-dependent parameter signature mismatch"))?;
    let ca_subst = crate::modules::substitute_mod_arrow_sig_in_ty(arena, ca, Some(sa), pa, sb)?;
    subtype_inner(arena, ca_subst, cb, site, visited)
}

/// Checks variance-aware parameter subtyping between two applications of the same type constructor `stamp`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - Shared type constructor [`StampId`].
/// * `args` - Pair `(&sub_args, &sup_args)` of equal-length argument slices.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError`] if any parameter violates variance-directed subtyping or unification.
pub(super) fn subtype_same_head_constr(
    arena: &mut TypeArena,
    stamp: StampId,
    args: (&[TypeId], &[TypeId]),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (aa, ab) = args;
    for (idx, (ta, tb)) in aa.iter().zip(ab.iter()).enumerate() {
        match constructor_param_variance(arena, stamp, idx) {
            Variance::Covariant => subtype_inner(arena, *ta, *tb, site, visited)?,
            Variance::Contravariant => subtype_inner(arena, *tb, *ta, site, visited)?,
            Variance::Invariant => unify(arena, *ta, *tb, UnifyMode::Standard, site)?,
            Variance::Bivariant => {}
        }
    }
    Ok(())
}

/// Coerces an uninstantiated type variable `'a` in `(x :> < m : t >)` into an open object row `< m : t; .. >`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `var_ty` - Source [`TypeId`] wrapping `va`.
/// * `va` - Unbound [`TypeVarId`].
/// * `ob` - Target [`crate::types::ObjRowId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError`] on occurs-check or unification failure.
pub(super) fn coerce_unknown_var_to_open_object(
    arena: &mut TypeArena,
    var_ty: TypeId,
    va: TypeVarId,
    ob: ObjRowId,
    site: &UnifySite,
) -> OlangResult<()> {
    let (lvl, _) = arena.unbound_info(va)?;
    let (_, row_b) = arena.repr_obj_row(ob)?;
    let mut open_methods = BTreeMap::new();
    for (mname, entry_b) in &row_b.methods {
        if entry_b.visibility == PrivateFlag::Public {
            open_methods.insert(
                mname.clone(),
                ObjMethodEntry {
                    ty: entry_b.ty,
                    visibility: PrivateFlag::Public,
                },
            );
        }
    }
    let (_, open_obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: open_methods,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: lvl,
    });
    unify(arena, var_ty, open_obj_ty, UnifyMode::Standard, site)
}

/// Checks object width & depth subtyping `oa <: ob`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Subtype [`TypeId`].
/// * `b` - Supertype [`TypeId`].
/// * `oa` - Subtype [`crate::types::ObjRowId`].
/// * `ob` - Supertype [`crate::types::ObjRowId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `oa` lacks a public method of `ob`.
pub(super) fn subtype_obj_rows(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    oa: ObjRowId,
    ob: ObjRowId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (_, row_a) = arena.repr_obj_row(oa)?;
    let (_, row_b) = arena.repr_obj_row(ob)?;
    let methods_a = row_a.methods.clone();
    let methods_b = row_b.methods.clone();
    for (mname, entry_b) in &methods_b {
        if entry_b.visibility == PrivateFlag::Public {
            let Some(entry_a) = methods_a
                .get(mname)
                .filter(|e| e.visibility == PrivateFlag::Public)
            else {
                return Err(site.mismatch(
                    arena,
                    a,
                    b,
                    format!("subtype object has no method {mname}"),
                ));
            };
            subtype_inner(arena, entry_a.ty, entry_b.ty, site, visited)?;
        }
    }
    Ok(())
}

/// Checks polymorphic variant subset & depth subtyping `ra <: rb`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Subtype [`TypeId`].
/// * `b` - Supertype [`TypeId`].
/// * `ra` - Subtype [`crate::types::PolyRowId`].
/// * `rb` - Supertype [`crate::types::PolyRowId`].
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `ra` contains a tag forbidden by `rb`.
pub(super) fn subtype_poly_rows(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    ra: crate::types::PolyRowId,
    rb: crate::types::PolyRowId,
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (_, row_a) = arena.repr_poly_row(ra)?;
    let (_, row_b) = arena.repr_poly_row(rb)?;
    let kind_a = row_a.kind;
    let kind_b = row_b.kind;
    let tags_a = row_a.tags.clone();
    let tags_b = row_b.tags.clone();
    let b_closed = matches!(
        kind_b,
        olang_syntax::ast::PolyVariantKind::Exact | olang_syntax::ast::PolyVariantKind::Closed
    );
    if kind_a == olang_syntax::ast::PolyVariantKind::Open && b_closed {
        return Err(site.mismatch(
            arena,
            a,
            b,
            "cannot coerce an open '[> ...]' polymorphic variant into a closed target row",
        ));
    }
    for (tag, spec_a) in &tags_a {
        if let Some(spec_b) = tags_b.get(tag) {
            subtype_poly_tag_specs(arena, (a, b), tag, (spec_a, spec_b), site, visited)?;
        } else if b_closed {
            return Err(site.mismatch(
                arena,
                a,
                b,
                format!("target row does not allow tag(s) `{tag}"),
            ));
        }
    }
    Ok(())
}

/// Checks payload arity and depth subtyping `spec_a <: spec_b` for a shared polymorphic variant tag.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ab` - `(subtype_ty, supertype_ty)` pair for error reporting.
/// * `tag` - Shared tag name.
/// * `specs` - `(&spec_a, &spec_b)` tag payload specs.
/// * `site` - Diagnostic [`UnifySite`].
/// * `visited` - Coinductive cycle guard set.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on payload arity or payload subtyping mismatch.
pub(super) fn subtype_poly_tag_specs(
    arena: &mut TypeArena,
    ab: (TypeId, TypeId),
    tag: &str,
    specs: (&PolyTagSpec, &PolyTagSpec),
    site: &UnifySite,
    visited: &mut BTreeSet<(TypeId, TypeId)>,
) -> OlangResult<()> {
    let (a, b) = ab;
    match specs {
        (
            PolyTagSpec::Nullary,
            PolyTagSpec::Nullary
            | PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Present,
                ..
            },
        ) => Ok(()),
        (PolyTagSpec::Single(pa), PolyTagSpec::Single(pb)) => {
            subtype_inner(arena, *pa, *pb, site, visited)
        }
        (PolyTagSpec::Single(pa), PolyTagSpec::Conjunctive { payloads: pbs, .. }) => {
            for &pb in pbs {
                subtype_inner(arena, *pa, pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Absent,
                payloads: pas,
            },
            PolyTagSpec::Single(pb),
        ) if pas.len() == 1 => {
            for &pa in pas {
                subtype_inner(arena, pa, *pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Conjunctive {
                empty_present: ea,
                payloads: pas,
            },
            PolyTagSpec::Conjunctive {
                empty_present: eb,
                payloads: pbs,
            },
        ) if (*ea == PresenceFlag::Absent || *eb == PresenceFlag::Present)
            && pas.len() == pbs.len() =>
        {
            for (&pa, &pb) in pas.iter().zip(pbs.iter()) {
                subtype_inner(arena, pa, pb, site, visited)?;
            }
            Ok(())
        }
        (
            PolyTagSpec::Nullary,
            PolyTagSpec::Single(_)
            | PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Absent,
                ..
            },
        )
        | (PolyTagSpec::Single(_), PolyTagSpec::Nullary)
        | (
            PolyTagSpec::Conjunctive { .. },
            PolyTagSpec::Nullary | PolyTagSpec::Single(_) | PolyTagSpec::Conjunctive { .. },
        ) => Err(site.mismatch(
            arena,
            a,
            b,
            format!("polymorphic variant tag `{tag} payload arity mismatch in coercion"),
        )),
    }
}
