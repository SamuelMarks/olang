// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Rollback-capable Hindley-Milner unification, occurs check, and relaxed value restriction.
//!
//! Supports standard structural unification, GADT branch equation mode (where locally abstract
//! skolems may acquire scoped equalities), equirecursive row coinduction, and Rémy level-based
//! generalization refined by Garrigue's relaxed value restriction.

/// Skolem occurrence checks, generalization, variance/injectivity, and value expansiveness.
///
pub mod generalize_and_expansiveness;

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::ast::{ParamLabel, PrivateFlag};
use olang_types::compiler::{StampId, TypeLevel, TypeVarId};

use crate::{
    rows::{unify_obj_rows, unify_poly_rows},
    types::{
        PolyTagSpec, SkolemOrigin, SnapshotId, Ty, TypeArena, TypeId, TypeScheme, TypeVarState,
        WeakFlag,
    },
};

pub(crate) use self::generalize_and_expansiveness::classify_expansiveness;
pub use self::generalize_and_expansiveness::{
    classify_value_expansiveness, constructor_param_injective, constructor_param_variance,
    generalize, labels_equal, skolem_occurs_in, span_to_site,
};

/// Unification mode controlling whether locally abstract skolems may bind branch equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnifyMode {
    /// Standard core-language unification (`Skolem` only unifies with itself).
    Standard,
    /// GADT pattern-return index unification (`LocallyAbstract` skolems may bind equations).
    GadtEquation,
    /// Module signature subsumption (`impl_val <: targ_val`), permitting contravariant `Ty::ModArrow` parameter subsumption.
    SignatureSubsumption,
}

/// Source location context passed into [`unify`] for line-accurate diagnostics.
#[derive(Clone, Debug)]
pub struct UnifySite {
    /// Logical source file path.
    pub file: std::path::PathBuf,
    /// 1-based logical line number.
    pub line: usize,
    /// 1-based UTF-8 column number.
    pub column: usize,
}

impl UnifySite {
    /// Builds an [`OlangError::TypeMismatch`] between `actual` and `expected` in `arena`.
    ///
    /// # Arguments
    /// * `arena` - [`TypeArena`] used to render canonical type names.
    /// * `actual` - Inferred actual [`TypeId`].
    /// * `expected` - Expected target [`TypeId`].
    /// * `detail` - Specific unification failure explanation.
    ///
    /// # Returns
    /// Structured [`OlangError::TypeMismatch`].
    #[must_use]
    pub fn mismatch(
        &self,
        arena: &TypeArena,
        actual: TypeId,
        expected: TypeId,
        detail: impl Into<String>,
    ) -> OlangError {
        OlangError::TypeMismatch {
            file: self.file.clone(),
            line: self.line,
            column: self.column,
            expected_ty: arena.format_type(expected),
            actual_ty: arena.format_type(actual),
            detail: detail.into(),
        }
    }
}

/// Mutable state threaded through recursive unification calls.
pub(crate) struct UnifyCtx<'a> {
    /// Standard vs GADT-equation unification mode.
    pub(crate) mode: UnifyMode,
    /// Source coordinate for diagnostics.
    pub(crate) site: &'a UnifySite,
    /// Coinductive `(TypeId, TypeId)` pair guard for equirecursive rows.
    pub(crate) visited: BTreeSet<(TypeId, TypeId)>,
}

/// Unifies `actual` against `expected` inside `arena`, rolling back partial mutations on error.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual` - Inferred [`TypeId`].
/// * `expected` - Expected [`TypeId`].
/// * `mode` - [`UnifyMode::Standard`] vs [`UnifyMode::GadtEquation`].
/// * `site` - [`UnifySite`] location for error reporting.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] (after full [`SnapshotId`] rollback) if incompatible.
pub fn unify(
    arena: &mut TypeArena,
    actual: TypeId,
    expected: TypeId,
    mode: UnifyMode,
    site: &UnifySite,
) -> OlangResult<()> {
    let snap: SnapshotId = arena.snapshot();
    let mut ctx = UnifyCtx {
        mode,
        site,
        visited: BTreeSet::new(),
    };
    let result = unify_inner(arena, actual, expected, &mut ctx);
    if result.is_err() {
        arena.rollback(snap);
    }
    result
}

/// Speculatively tests whether `actual` and `expected` unify, always rolling back all mutations.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual` - First [`TypeId`].
/// * `expected` - Second [`TypeId`].
/// * `mode` - [`UnifyMode`].
///
/// # Returns
/// `true` if `actual` and `expected` are unifiable.
pub fn is_unifiable_speculative(
    arena: &mut TypeArena,
    actual: TypeId,
    expected: TypeId,
    mode: UnifyMode,
) -> bool {
    let snap = arena.snapshot();
    let dummy_site = UnifySite {
        file: std::path::PathBuf::new(),
        line: 1,
        column: 1,
    };
    let mut ctx = UnifyCtx {
        mode,
        site: &dummy_site,
        visited: BTreeSet::new(),
    };
    let ok = unify_inner(arena, actual, expected, &mut ctx).is_ok();
    arena.rollback(snap);
    ok
}

/// Recursive coinductive unification worker.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual` - Left/actual [`TypeId`].
/// * `expected` - Right/expected [`TypeId`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on incompatibility or contractive occurs-check failure.
pub(crate) fn unify_inner(
    arena: &mut TypeArena,
    actual: TypeId,
    expected: TypeId,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let a = arena.repr(actual)?;
    let b = arena.repr(expected)?;
    if a == b || !ctx.visited.insert((a, b)) {
        return Ok(());
    }

    let left = arena.get(a)?.clone();
    let right = arena.get(b)?.clone();

    if let Ty::Var(va) = left {
        return bind_var(arena, va, b, ctx.site);
    }
    if let Ty::Var(vb) = right {
        return bind_var(arena, vb, a, ctx.site);
    }

    if ctx.mode == UnifyMode::GadtEquation
        && try_bind_gadt_skolem_equation(arena, a, b, &left, &right)?
    {
        return Ok(());
    }

    if let Ty::Constr {
        stamp: sa,
        args: ref aa,
        ..
    } = left
    {
        let same_head = matches!(&right, Ty::Constr { stamp: sb, .. } if *sb == sa);
        if !same_head && let Some(expanded_a) = arena.expand_manifest(sa, aa)? {
            return unify_inner(arena, expanded_a, b, ctx);
        }
    }
    if let Ty::Constr {
        stamp: sb,
        args: ref ab,
        ..
    } = right
        && let Some(expanded_b) = arena.expand_manifest(sb, ab)?
    {
        return unify_inner(arena, a, expanded_b, ctx);
    }

    unify_structural(arena, a, b, left, right, ctx)
}

/// Priority key directing GADT skolem bindings from deeper/existential skolems toward
/// shallower/locally-abstract skolems so outer scope-escape checks stay sound.
///
/// # Arguments
/// * `sk` - Candidate [`crate::types::SkolemInfo`].
///
/// # Returns
/// `Some((origin_rank, scope_depth, raw_id))` when refinable, or `None` for [`SkolemOrigin::PolyCheck`].
const fn gadt_skolem_bind_rank(sk: &crate::types::SkolemInfo) -> Option<(u8, u32, u32)> {
    match sk.origin {
        SkolemOrigin::LocallyAbstract => Some((0, sk.scope_depth, sk.id.raw())),
        SkolemOrigin::Existential => Some((1, sk.scope_depth, sk.id.raw())),
        SkolemOrigin::PolyCheck => None,
    }
}

/// Attempts to bind a GADT branch skolem equation between `(a, left)` and `(b, right)`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Canonical left [`TypeId`].
/// * `b` - Canonical right [`TypeId`].
/// * `left` - Left [`Ty`].
/// * `right` - Right [`Ty`].
///
/// # Returns
/// `Ok(true)` if a GADT skolem equation was bound.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
fn try_bind_gadt_skolem_equation(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    left: &Ty,
    right: &Ty,
) -> OlangResult<bool> {
    if let (Ty::Skolem(sk_l), Ty::Skolem(sk_r)) = (left, right)
        && let (Some(rl), Some(rr)) = (gadt_skolem_bind_rank(sk_l), gadt_skolem_bind_rank(sk_r))
    {
        if rl >= rr {
            arena.bind_skolem_equation(sk_l.id, b);
        } else {
            arena.bind_skolem_equation(sk_r.id, a);
        }
        return Ok(true);
    }
    if let Ty::Skolem(sk) = left
        && gadt_skolem_bind_rank(sk).is_some()
        && !skolem_occurs_in(arena, sk.id, b)?
    {
        arena.bind_skolem_equation(sk.id, b);
        return Ok(true);
    }
    if let Ty::Skolem(sk) = right
        && gadt_skolem_bind_rank(sk).is_some()
        && !skolem_occurs_in(arena, sk.id, a)?
    {
        arena.bind_skolem_equation(sk.id, a);
        return Ok(true);
    }
    Ok(false)
}

/// Unifies two non-variable head [`Ty`] nodes after alias expansion.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Canonical left [`TypeId`].
/// * `b` - Canonical right [`TypeId`].
/// * `left` - Cloned left [`Ty`].
/// * `right` - Cloned right [`Ty`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on mismatched type constructors, labels, or arities.
fn unify_structural(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    left: Ty,
    right: Ty,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    match (left, right) {
        (Ty::Prim(pa), Ty::Prim(pb)) if pa == pb => Ok(()),
        (Ty::Skolem(sa), Ty::Skolem(sb)) if sa.id == sb.id => Ok(()),
        (Ty::Tuple(ia), Ty::Tuple(ib)) => unify_tuple_types(arena, a, b, &ia, &ib, ctx),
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
        ) => {
            if !labels_equal(&la, &lb) {
                return Err(ctx
                    .site
                    .mismatch(arena, a, b, "function parameter label mismatch"));
            }
            unify_inner(arena, da, db, ctx)?;
            unify_inner(arena, ca, cb, ctx)
        }
        (
            Ty::ModArrow {
                param_name: _,
                param_stamp: pa,
                sig_id: sa,
                codomain: ca,
            },
            Ty::ModArrow {
                param_name: _,
                param_stamp: pb,
                sig_id: sb,
                codomain: cb,
            },
        ) => unify_mod_arrow_types(arena, a, b, (pa, sa, ca), (pb, sb, cb), ctx),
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
            for (idx, (ta, tb)) in aa.iter().zip(ab.iter()).enumerate() {
                if ctx.mode == UnifyMode::GadtEquation
                    && !constructor_param_injective(arena, sa, idx)
                {
                    continue;
                }
                unify_inner(arena, *ta, *tb, ctx)?;
            }
            Ok(())
        }
        (Ty::Constr { stamp: sa, .. }, Ty::Prim(pb)) if sa == pb.builtin_stamp() => Ok(()),
        (Ty::Prim(pa), Ty::Constr { stamp: sb, .. }) if pa.builtin_stamp() == sb => Ok(()),
        (Ty::Poly(sa), Ty::Poly(sb)) => unify_poly_schemes(arena, &sa, &sb, ctx),
        (Ty::PolyVariant(ra), Ty::PolyVariant(rb)) => unify_poly_rows(arena, a, b, ra, rb, ctx),
        (Ty::Object(oa), Ty::Object(ob)) => unify_obj_rows(arena, a, b, oa, ob, ctx),
        (
            Ty::Package {
                sig_name: na,
                sig_id: sa,
                constraints: ca,
            },
            Ty::Package {
                sig_name: nb,
                sig_id: sb,
                constraints: cb,
            },
        ) => unify_package_types(arena, a, b, (&na, sa, &ca), (&nb, sb, &cb), ctx),
        (
            Ty::Constr {
                stamp,
                display_name,
                ..
            },
            _,
        )
        | (
            _,
            Ty::Constr {
                stamp,
                display_name,
                ..
            },
        ) if is_private_abbreviation(arena, stamp) => Err(private_abbrev_error(&display_name, ctx)),
        (lhs_rem, rhs_rem) => unify_cross_arrow_or_mismatch(arena, a, b, lhs_rem, rhs_rem, ctx),
    }
}

/// Unifies a [`Ty::ModArrow`] with an unlabeled first-class module [`Ty::Arrow`] (`(module S with ...) -> ...`),
/// or emits an `"incompatible types"` mismatch for all other distinct type constructors.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Original left [`TypeId`].
/// * `b` - Original right [`TypeId`].
/// * `left` - Resolved left [`Ty`].
/// * `right` - Resolved right [`Ty`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] when `left` and `right` are not compatible module/package arrows.
fn unify_cross_arrow_or_mismatch(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    left: Ty,
    right: Ty,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    match (left, right) {
        (
            Ty::ModArrow {
                param_stamp: pa,
                sig_id: sa,
                codomain: ca,
                ..
            },
            Ty::Arrow {
                label: ParamLabel::Nolabel,
                domain: db,
                codomain: cb,
            },
        ) => {
            if let Some(Ty::Package {
                sig_id: pkg_sig,
                constraints,
                ..
            }) = arena.repr(db).ok().and_then(|r| arena.get(r).ok()).cloned()
            {
                let sb =
                    crate::modules::apply_package_constraints_to_sig(arena, pkg_sig, &constraints)?;
                let pb = arena.fresh_stamp();
                return unify_mod_arrow_types(arena, a, b, (pa, sa, ca), (pb, sb, cb), ctx);
            }
            Err(ctx.site.mismatch(arena, a, b, "incompatible types"))
        }
        (
            Ty::Arrow {
                label: ParamLabel::Nolabel,
                domain: da,
                codomain: ca,
            },
            Ty::ModArrow {
                param_stamp: pb,
                sig_id: sb,
                codomain: cb,
                ..
            },
        ) => {
            if let Some(Ty::Package {
                sig_id: pkg_sig,
                constraints,
                ..
            }) = arena.repr(da).ok().and_then(|r| arena.get(r).ok()).cloned()
            {
                let sa =
                    crate::modules::apply_package_constraints_to_sig(arena, pkg_sig, &constraints)?;
                let pa = arena.fresh_stamp();
                return unify_mod_arrow_types(arena, a, b, (pa, sa, ca), (pb, sb, cb), ctx);
            }
            Err(ctx.site.mismatch(arena, a, b, "incompatible types"))
        }
        _ => Err(ctx.site.mismatch(arena, a, b, "incompatible types")),
    }
}

/// Unifies two OCaml 5.5 [`Ty::ModArrow`] dependent function types via signature equivalence /
/// contravariant subsumption and formal parameter alpha-substitution (`pa -> pb`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Original left [`TypeId`].
/// * `b` - Original right [`TypeId`].
/// * `lhs_ma` - `(param_stamp_a, sig_a, codomain_a)`.
/// * `rhs_ma` - `(param_stamp_b, sig_b, codomain_b)`.
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if parameter signatures or alpha-substituted codomains mismatch.
fn unify_mod_arrow_types(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    lhs_ma: (StampId, crate::types::SigId, TypeId),
    rhs_ma: (StampId, crate::types::SigId, TypeId),
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let (pa, sa, ca) = lhs_ma;
    let (pb, sb, cb) = rhs_ma;
    if sa == sb && pa == pb {
        return unify_inner(arena, ca, cb, ctx);
    }
    let _ = crate::modules::check_arena_sig_subsumption_at_site(arena, sb, sa, ctx.site).map_err(
        |_| {
            ctx.site
                .mismatch(arena, a, b, "module-dependent parameter signature mismatch")
        },
    )?;
    if ctx.mode != UnifyMode::SignatureSubsumption {
        let _ = crate::modules::check_arena_sig_subsumption_at_site(arena, sa, sb, ctx.site)
            .map_err(|_| {
                ctx.site
                    .mismatch(arena, a, b, "module-dependent parameter signature mismatch")
            })?;
    }
    let ca_aligned = crate::modules::substitute_mod_arrow_sig_in_ty(arena, ca, Some(sa), pa, sb)?;
    unify_inner(arena, ca_aligned, cb, ctx)
}

/// Unifies two [`Ty::Tuple`] payloads elementwise, checking arity and optional element labels.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `a` - Original left [`TypeId`].
/// * `b` - Original right [`TypeId`].
/// * `ia` - Left tuple slots.
/// * `ib` - Right tuple slots.
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on arity, label, or element type mismatch.
fn unify_tuple_types(
    arena: &mut TypeArena,
    a: TypeId,
    b: TypeId,
    ia: &[(Option<olang_types::compiler::LabelIdent>, TypeId)],
    ib: &[(Option<olang_types::compiler::LabelIdent>, TypeId)],
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    if ia.len() != ib.len() {
        return Err(ctx.site.mismatch(arena, a, b, "tuple arity mismatch"));
    }
    for ((la, ta), (lb, tb)) in ia.iter().zip(ib.iter()) {
        if la != lb {
            return Err(ctx
                .site
                .mismatch(arena, a, b, "labeled tuple label mismatch"));
        }
        unify_inner(arena, *ta, *tb, ctx)?;
    }
    Ok(())
}

/// Constructs a [`OlangError::PrivateTypeViolation`] for implicit unification of a `private` abbreviation.
///
/// # Arguments
/// * `display_name` - Name of the `private` type abbreviation.
/// * `ctx` - Unification context for source location.
///
/// # Returns
/// Configured [`OlangError::PrivateTypeViolation`].
fn private_abbrev_error(display_name: &str, ctx: &UnifyCtx<'_>) -> OlangError {
    OlangError::PrivateTypeViolation {
        file: ctx.site.file.clone(),
        line: ctx.site.line,
        column: ctx.site.column,
        type_name: display_name.to_owned(),
        reason: String::from(
            "private type abbreviation cannot be unified implicitly without ':>' coercion",
        ),
    }
}

/// Unifies two [`Ty::Package`] types, supporting both matching `SigId` constraints and
/// unannotated `(module M)` (`$anon`) coercion into `(module S with type t = ...)`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `lhs_ty` - Original left [`TypeId`] for error diagnostics.
/// * `rhs_ty` - Original right [`TypeId`] for error diagnostics.
/// * `lhs_pkg` - `(sig_name, sig_id, constraints)` of `lhs_ty`.
/// * `rhs_pkg` - `(sig_name, sig_id, constraints)` of `rhs_ty`.
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if signatures or `with type` constraints are incompatible.
fn unify_package_types(
    arena: &mut TypeArena,
    lhs_ty: TypeId,
    rhs_ty: TypeId,
    lhs_pkg: (&str, crate::types::SigId, &[(String, TypeId)]),
    rhs_pkg: (&str, crate::types::SigId, &[(String, TypeId)]),
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let (na, sa, ca) = lhs_pkg;
    let (nb, sb, cb) = rhs_pkg;
    if sa == sb && ca.len() == cb.len() {
        for ((ka, ta), (kb, tb)) in ca.iter().zip(cb.iter()) {
            if ka != kb {
                return Err(ctx.site.mismatch(
                    arena,
                    lhs_ty,
                    rhs_ty,
                    "package constraint mismatch",
                ));
            }
            unify_inner(arena, *ta, *tb, ctx)?;
        }
        return Ok(());
    }
    let anon_pair = match (na == "$anon", nb == "$anon") {
        (true, false) => Some((sa, sb, cb)),
        (false, true) => Some((sb, sa, ca)),
        (true, true) | (false, false) => None,
    };
    let Some((impl_sig, target_sig, target_cs)) = anon_pair else {
        return Err(ctx
            .site
            .mismatch(arena, lhs_ty, rhs_ty, "incompatible types"));
    };
    if let crate::types::SemSig::Structure(ibody) = arena.get_sig(impl_sig)?.clone() {
        for (tname, constraint_ty) in target_cs {
            if let Some(&impl_st) = ibody.types.get(tname) {
                let decl = arena.get_type_decl(impl_st).cloned();
                if decl.as_ref().is_none_or(|d| d.param_vars.is_empty()) {
                    let member_ty = decl.and_then(|d| d.manifest).unwrap_or_else(|| {
                        arena.alloc(Ty::Constr {
                            stamp: impl_st,
                            display_name: tname.clone(),
                            args: Vec::new(),
                        })
                    });
                    unify_inner(arena, member_ty, *constraint_ty, ctx)?;
                }
            }
        }
    }
    let refined = crate::modules::apply_package_constraints_to_sig(arena, target_sig, target_cs)?;
    let _ = crate::modules::check_arena_sig_subsumption_at_site(arena, impl_sig, refined, ctx.site)
        .map_err(|_| {
            ctx.site.mismatch(
                arena,
                lhs_ty,
                rhs_ty,
                "first-class module package does not match target signature",
            )
        })?;
    Ok(())
}

/// Checks whether `stamp` is a `private` type abbreviation (`type t = private rhs`).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Candidate [`StampId`].
///
/// # Returns
/// `true` iff `stamp` has `private_flag == PrivateFlag::Private` and a `manifest`.
#[must_use]
fn is_private_abbreviation(arena: &TypeArena, stamp: StampId) -> bool {
    arena
        .get_type_decl(stamp)
        .is_some_and(|decl| decl.private_flag == PrivateFlag::Private && decl.manifest.is_some())
}

/// Checks alpha-equivalence of two first-class [`TypeScheme`]s (`'a 'b. ...` vs `'b 'a. ...`).
///
/// Uses mutual subsumption (`sa <= sb` and `sb <= sa`) so reordered universal quantifiers unify
/// while strictly rejecting non-isomorphic schemes.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sa` - Left [`TypeScheme`].
/// * `sb` - Right [`TypeScheme`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if the two universal schemes are not alpha-equivalent.
fn unify_poly_schemes(
    arena: &mut TypeArena,
    sa: &TypeScheme,
    sb: &TypeScheme,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    if sa.vars.len() != sb.vars.len() {
        return Err(ctx.site.mismatch(
            arena,
            sa.body,
            sb.body,
            "polymorphic quantifier arity mismatch",
        ));
    }
    poly_scheme_subsumes(arena, sa, sb, ctx)?;
    poly_scheme_subsumes(arena, sb, sa, ctx)
}

/// Verifies one-directional polymorphic scheme subsumption (`general <= specific`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `general` - Scheme instantiated with fresh unification variables.
/// * `specific` - Scheme skolemized with fresh rigid `PolyCheck` skolems.
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `general` cannot instantiate to `specific`.
fn poly_scheme_subsumes(
    arena: &mut TypeArena,
    general: &TypeScheme,
    specific: &TypeScheme,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let poly_lvl = TypeLevel::new(u32::MAX - 1);
    let mut subst_gen = BTreeMap::new();
    for &vg in &general.vars {
        let (_, fresh_ty) = arena.fresh_var(poly_lvl);
        subst_gen.insert(vg, fresh_ty);
    }
    let mut subst_spec = BTreeMap::new();
    for &vs in &specific.vars {
        let (_, sk_ty) =
            arena.fresh_skolem_at_level("poly", u32::MAX, poly_lvl, SkolemOrigin::PolyCheck);
        subst_spec.insert(vs, sk_ty);
    }
    let body_gen = arena.substitute_vars(
        general.body,
        &subst_gen,
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;
    let body_spec = arena.substitute_vars(
        specific.body,
        &subst_spec,
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;
    unify_inner(arena, body_gen, body_spec, ctx).map_err(|_| {
        ctx.site.mismatch(
            arena,
            general.body,
            specific.body,
            "polymorphic scheme mismatch",
        )
    })
}

/// State bundle used during contractive occurs-check and level clamping.
struct OccursState<'a> {
    /// [`TypeVarId`] being bound.
    target_var: TypeVarId,
    /// Outer [`TypeLevel`] clamp.
    max_level: TypeLevel,
    /// Outer [`WeakFlag`] propagated if `WeakMonomorphic`.
    outer_weak: WeakFlag,
    /// [`TypeId`] of `target_var` for error formatting.
    orig_var_ty: TypeId,
    /// Diagnostic [`UnifySite`].
    site: &'a UnifySite,
    /// Cycle guard over row IDs.
    row_visited: BTreeSet<(u8, u32)>,
}

/// Binds unbound unification variable `var` to `target` after occurs-check and level clamping.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `var` - Unbound [`TypeVarId`] to link.
/// * `target` - Target [`TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `var` occurs contractively inside `target`.
fn bind_var(
    arena: &mut TypeArena,
    var: TypeVarId,
    target: TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let (var_level, var_weak) = arena.unbound_info(var)?;
    let var_ty = arena.alloc(Ty::Var(var));
    let mut state = OccursState {
        target_var: var,
        max_level: var_level,
        outer_weak: var_weak,
        orig_var_ty: var_ty,
        site,
        row_visited: BTreeSet::new(),
    };
    occurs_and_adjust_levels(arena, target, false, &mut state)?;
    arena.set_var_state(var, TypeVarState::Link(target))
}

/// Performs the contractive occurs check and clamps nested [`TypeLevel`] / [`WeakFlag`] states.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Subtree [`TypeId`] to inspect.
/// * `under_row` - Whether traversal has crossed into an equirecursive row type.
/// * `state` - Mutable [`OccursState`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on non-row cyclic occurs check failure.
fn occurs_and_adjust_levels(
    arena: &mut TypeArena,
    ty: TypeId,
    under_row: bool,
    state: &mut OccursState<'_>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    let node = arena.get(root)?.clone();
    match node {
        Ty::Var(other) => occurs_var_node(arena, root, other, under_row, state),
        Ty::Prim(_) => Ok(()),
        Ty::Skolem(sk) => {
            if arena.skolem_level(sk.id) > state.max_level {
                return Err(OlangError::GadtScopeEscape {
                    file: state.site.file.clone(),
                    line: state.site.line,
                    column: state.site.column,
                    skolem_name: sk.name,
                });
            }
            Ok(())
        }
        Ty::Tuple(items) => {
            for (_, item_ty) in items {
                occurs_and_adjust_levels(arena, item_ty, under_row, state)?;
            }
            Ok(())
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            occurs_and_adjust_levels(arena, domain, under_row, state)?;
            occurs_and_adjust_levels(arena, codomain, under_row, state)
        }
        Ty::ModArrow { codomain, .. } => {
            occurs_and_adjust_levels(arena, codomain, under_row, state)
        }
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => {
            if arena
                .local_stamp_level(stamp)
                .is_some_and(|lvl| lvl > state.max_level)
            {
                return Err(OlangError::GadtScopeEscape {
                    file: state.site.file.clone(),
                    line: state.site.line,
                    column: state.site.column,
                    skolem_name: display_name,
                });
            }
            for a in args {
                occurs_and_adjust_levels(arena, a, under_row, state)?;
            }
            Ok(())
        }
        Ty::Poly(scheme) => occurs_and_adjust_levels(arena, scheme.body, under_row, state),
        Ty::PolyVariant(row_id) => {
            let (canon, row) = arena.repr_poly_row(row_id)?;
            if !state.row_visited.insert((1, canon.raw())) {
                return Ok(());
            }
            let tail_opt = row.row_tail;
            let payloads: Vec<TypeId> = row
                .tags
                .values()
                .flat_map(|spec| match spec {
                    PolyTagSpec::Nullary => Vec::new(),
                    PolyTagSpec::Single(p) => vec![*p],
                    PolyTagSpec::Conjunctive { payloads, .. } => payloads.clone(),
                })
                .collect();
            for p in payloads {
                occurs_and_adjust_levels(arena, p, true, state)?;
            }
            if let Some(rt) = tail_opt {
                occurs_and_adjust_levels(arena, rt, true, state)?;
            }
            Ok(())
        }
        Ty::Object(obj_id) => {
            let (canon, row) = arena.repr_obj_row(obj_id)?;
            if !state.row_visited.insert((2, canon.raw())) {
                return Ok(());
            }
            let tail_opt = row.row_tail;
            let m_tys: Vec<TypeId> = row.methods.values().map(|e| e.ty).collect();
            for mt in m_tys {
                occurs_and_adjust_levels(arena, mt, true, state)?;
            }
            if let Some(rt) = tail_opt {
                occurs_and_adjust_levels(arena, rt, true, state)?;
            }
            Ok(())
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                occurs_and_adjust_levels(arena, ct, under_row, state)?;
            }
            Ok(())
        }
    }
}

/// Checks occurs and adjusts level/weakness on an unbound [`Ty::Var`] leaf during occurs check.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `root` - Canonical [`TypeId`] of `other`.
/// * `other` - Unbound [`TypeVarId`].
/// * `under_row` - Whether inside an equirecursive row type.
/// * `state` - Shared [`OccursState`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] on non-row cyclic occurs failure.
fn occurs_var_node(
    arena: &mut TypeArena,
    root: TypeId,
    other: TypeVarId,
    under_row: bool,
    state: &OccursState<'_>,
) -> OlangResult<()> {
    if other == state.target_var {
        return if under_row {
            Ok(())
        } else {
            Err(state.site.mismatch(
                arena,
                root,
                state.orig_var_ty,
                "cyclic type fails occurs check",
            ))
        };
    }
    let (level, weak) = arena.unbound_info(other)?;
    let clamped_level = level.min(state.max_level);
    let clamped_weak = if state.outer_weak == WeakFlag::WeakMonomorphic {
        WeakFlag::WeakMonomorphic
    } else {
        weak
    };
    if clamped_level != level || clamped_weak != weak {
        arena.set_var_state(
            other,
            TypeVarState::Unbound {
                level: clamped_level,
                weak: clamped_weak,
            },
        )?;
    }
    Ok(())
}
