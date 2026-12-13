// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Rollback-capable Hindley-Milner unification, occurs check, and relaxed value restriction.
//!
//! Supports standard structural unification, GADT branch equation mode (where locally abstract
//! skolems may acquire scoped equalities), equirecursive row coinduction, and Rémy level-based
//! generalization refined by Garrigue's relaxed value restriction.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::ast::{
    AstArena, ConstructorHead, Expr, InjectivityFlag, ParamLabel, PrivateFlag, Variance,
};
use olang_types::{
    compiler::{ExprId, SkolemId, StampId, TypeLevel, TypeVarId},
    span::SourceSpan,
};

use crate::{
    rows::{unify_obj_rows, unify_poly_rows},
    types::{
        Expansiveness, Polarity, PolyTagSpec, SemTypeKind, SkolemOrigin, SnapshotId, Ty, TypeArena,
        TypeId, TypeScheme, TypeVarState, WeakFlag, builtin_stamps,
    },
};

/// Unification mode controlling whether locally abstract skolems may bind branch equations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnifyMode {
    /// Standard core-language unification (`Skolem` only unifies with itself).
    Standard,
    /// GADT pattern-return index unification (`LocallyAbstract` skolems may bind equations).
    GadtEquation,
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

    if ctx.mode == UnifyMode::GadtEquation {
        if let Ty::Skolem(sk) = &left
            && sk.origin == SkolemOrigin::LocallyAbstract
            && !skolem_occurs_in(arena, sk.id, b)?
        {
            arena.bind_skolem_equation(sk.id, b);
            return Ok(());
        }
        if let Ty::Skolem(sk) = &right
            && sk.origin == SkolemOrigin::LocallyAbstract
            && !skolem_occurs_in(arena, sk.id, a)?
        {
            arena.bind_skolem_equation(sk.id, a);
            return Ok(());
        }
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
                sig_id: sa,
                codomain: ca,
                ..
            },
            Ty::ModArrow {
                sig_id: sb,
                codomain: cb,
                ..
            },
        ) if sa == sb => unify_inner(arena, ca, cb, ctx),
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
        _ => Err(ctx.site.mismatch(arena, a, b, "incompatible types")),
    }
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
    let refined = crate::modules::apply_package_constraints_to_sig(arena, target_sig, target_cs)?;
    let (crate::types::SemSig::Structure(ibody), crate::types::SemSig::Structure(tbody)) = (
        arena.get_sig(impl_sig)?.clone(),
        arena.get_sig(refined)?.clone(),
    ) else {
        return Err(ctx
            .site
            .mismatch(arena, lhs_ty, rhs_ty, "incompatible types"));
    };
    for (tname, &targ_st) in &tbody.types {
        let Some(&impl_st) = ibody.types.get(tname) else {
            return Err(ctx
                .site
                .mismatch(arena, lhs_ty, rhs_ty, "incompatible types"));
        };
        if let Some(tman) = arena.get_type_decl(targ_st).and_then(|d| d.manifest) {
            let member_ty = arena
                .get_type_decl(impl_st)
                .and_then(|d| d.manifest)
                .unwrap_or_else(|| {
                    arena.alloc(Ty::Constr {
                        stamp: impl_st,
                        display_name: tname.clone(),
                        args: Vec::new(),
                    })
                });
            unify_inner(arena, member_ty, tman, ctx)?;
        }
    }
    for (vname, tval) in &tbody.values {
        let Some(ival) = ibody.values.get(vname) else {
            return Err(ctx
                .site
                .mismatch(arena, lhs_ty, rhs_ty, "incompatible types"));
        };
        let inst_i = arena.instantiate(&ival.scheme, TypeLevel::ROOT)?;
        let inst_t = arena.instantiate(&tval.scheme, TypeLevel::ROOT)?;
        unify_inner(arena, inst_i, inst_t, ctx)?;
    }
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

/// Compares two [`ParamLabel`]s for structural equality.
///
/// # Arguments
/// * `a` - First [`ParamLabel`].
/// * `b` - Second [`ParamLabel`].
///
/// # Returns
/// `true` iff both labels have the same mode and identifier.
#[must_use]
pub fn labels_equal(a: &ParamLabel, b: &ParamLabel) -> bool {
    match (a, b) {
        (ParamLabel::Nolabel, ParamLabel::Nolabel) => true,
        (ParamLabel::Labeled(la), ParamLabel::Labeled(lb))
        | (ParamLabel::Optional(la), ParamLabel::Optional(lb)) => la == lb,
        (ParamLabel::Nolabel, ParamLabel::Labeled(_) | ParamLabel::Optional(_))
        | (ParamLabel::Labeled(_), ParamLabel::Nolabel | ParamLabel::Optional(_))
        | (ParamLabel::Optional(_), ParamLabel::Nolabel | ParamLabel::Labeled(_)) => false,
    }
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
            Ok(())
        }
        Ty::Object(obj_id) => {
            let (canon, row) = arena.repr_obj_row(obj_id)?;
            if !state.row_visited.insert((2, canon.raw())) {
                return Ok(());
            }
            let m_tys: Vec<TypeId> = row.methods.values().map(|e| e.ty).collect();
            for mt in m_tys {
                occurs_and_adjust_levels(arena, mt, true, state)?;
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

/// Checks whether a [`SkolemId`] occurs inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `target` - [`SkolemId`] to search for.
/// * `ty` - Root [`TypeId`].
///
/// # Returns
/// `Ok(true)` if `target` appears anywhere inside `ty`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn skolem_occurs_in(arena: &TypeArena, target: SkolemId, ty: TypeId) -> OlangResult<bool> {
    let mut visited = BTreeSet::new();
    skolem_occurs_walk(arena, target, ty, &mut visited)
}

/// Recursive cycle-safe skolem occurrence walker.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `target` - [`SkolemId`] to search for.
/// * `ty` - Current [`TypeId`].
/// * `visited` - Visited [`TypeId`] guard set.
///
/// # Returns
/// `Ok(true)` if `target` occurs in `ty`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn skolem_occurs_walk(
    arena: &TypeArena,
    target: SkolemId,
    ty: TypeId,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<bool> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(false);
    }
    match arena.get(root)? {
        Ty::Skolem(sk) => Ok(sk.id == target),
        Ty::Var(_) | Ty::Prim(_) => Ok(false),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                if skolem_occurs_walk(arena, target, *sub, visited)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ty::Arrow {
            domain, codomain, ..
        } => Ok(skolem_occurs_walk(arena, target, *domain, visited)?
            || skolem_occurs_walk(arena, target, *codomain, visited)?),
        Ty::ModArrow { codomain, .. } => skolem_occurs_walk(arena, target, *codomain, visited),
        Ty::Constr { args, .. } => {
            for a in args {
                if skolem_occurs_walk(arena, target, *a, visited)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ty::Poly(scheme) => skolem_occurs_walk(arena, target, scheme.body, visited),
        Ty::PolyVariant(row_id) => {
            let (_, row) = arena.repr_poly_row(*row_id)?;
            for spec in row.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        if skolem_occurs_walk(arena, target, *p, visited)? {
                            return Ok(true);
                        }
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            if skolem_occurs_walk(arena, target, *p, visited)? {
                                return Ok(true);
                            }
                        }
                    }
                }
            }
            Ok(false)
        }
        Ty::Object(obj_id) => {
            let (_, row) = arena.repr_obj_row(*obj_id)?;
            for entry in row.methods.values() {
                if skolem_occurs_walk(arena, target, entry.ty, visited)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                if skolem_occurs_walk(arena, target, *ct, visited)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

/// Polarity collector state for Rémy + Garrigue generalization.
struct PolarityCollector {
    /// Threshold outer [`TypeLevel`].
    outer_level: TypeLevel,
    /// Accumulated [`Polarity`] per variable.
    polarities: BTreeMap<TypeVarId, Polarity>,
    /// Deterministic first-seen variable order.
    order: Vec<TypeVarId>,
    /// Polymorphic variant rows created above `outer_level`.
    poly_rows: BTreeSet<crate::types::PolyRowId>,
    /// Open structural object rows created above `outer_level`.
    obj_rows: BTreeSet<crate::types::ObjRowId>,
    /// Cycle guard `(TypeId, polarity_tag)`.
    visited: BTreeSet<(TypeId, u8)>,
}

/// Generalizes `ty` above `outer_level` using Rémy levels and Garrigue's relaxed value restriction.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Inferred [`TypeId`] of the bound expression.
/// * `outer_level` - Enclosing [`TypeLevel`] outside the `let` binding.
/// * `expansiveness` - Syntactic [`Expansiveness`] of the bound right-hand side.
///
/// # Returns
/// Generalized [`TypeScheme`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn generalize(
    arena: &mut TypeArena,
    ty: TypeId,
    outer_level: TypeLevel,
    expansiveness: Expansiveness,
) -> OlangResult<TypeScheme> {
    let mut collector = PolarityCollector {
        outer_level,
        polarities: BTreeMap::new(),
        order: Vec::new(),
        poly_rows: BTreeSet::new(),
        obj_rows: BTreeSet::new(),
        visited: BTreeSet::new(),
    };
    collect_var_polarities(arena, ty, Polarity::Covariant, &mut collector)?;

    let mut quantified = Vec::new();
    for var in collector.order {
        let (_, weak) = arena.unbound_info(var)?;
        let pol = collector
            .polarities
            .get(&var)
            .copied()
            .unwrap_or(Polarity::Invariant);
        let can_gen = weak == WeakFlag::Generalizable
            && (expansiveness == Expansiveness::NonExpansive || pol == Polarity::Covariant);
        if can_gen {
            arena.set_var_state(
                var,
                TypeVarState::Unbound {
                    level: TypeLevel::new(u32::MAX),
                    weak: WeakFlag::Generalizable,
                },
            )?;
            quantified.push(var);
        } else {
            arena.set_var_state(
                var,
                TypeVarState::Unbound {
                    level: outer_level,
                    weak: WeakFlag::WeakMonomorphic,
                },
            )?;
        }
    }

    let row_target_lvl = if expansiveness == Expansiveness::NonExpansive {
        TypeLevel::new(u32::MAX)
    } else {
        outer_level
    };
    for prid in collector.poly_rows {
        let (cid, r) = arena.repr_poly_row(prid)?;
        let mut updated = r.clone();
        updated.level = row_target_lvl;
        arena.set_poly_row(cid, updated)?;
    }
    for orid in collector.obj_rows {
        let (cid, r) = arena.repr_obj_row(orid)?;
        let mut updated = r.clone();
        updated.level = row_target_lvl;
        arena.set_obj_row(cid, updated)?;
    }

    Ok(TypeScheme {
        vars: quantified,
        body: ty,
    })
}

/// Traverses `ty` accumulating [`Polarity`] of every unbound [`TypeVarId`] above `outer_level`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Current [`TypeId`].
/// * `cur_pol` - Active [`Polarity`] at this position.
/// * `col` - Mutable [`PolarityCollector`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_var_polarities(
    arena: &TypeArena,
    ty: TypeId,
    cur_pol: Polarity,
    col: &mut PolarityCollector,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    let pol_tag: u8 = match cur_pol {
        Polarity::Covariant => 0,
        Polarity::Contravariant => 1,
        Polarity::Invariant => 2,
    };
    if !col.visited.insert((root, pol_tag)) {
        return Ok(());
    }

    match arena.get(root)? {
        Ty::Var(v) => {
            let (level, _) = arena.unbound_info(*v)?;
            if level > col.outer_level {
                if let Some(existing) = col.polarities.get_mut(v) {
                    *existing = existing.join(cur_pol);
                } else {
                    col.polarities.insert(*v, cur_pol);
                    col.order.push(*v);
                }
            }
            Ok(())
        }
        Ty::Prim(_) | Ty::Skolem(_) => Ok(()),
        Ty::Tuple(items) => {
            for (_, sub) in items {
                collect_var_polarities(arena, *sub, cur_pol, col)?;
            }
            Ok(())
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_var_polarities(arena, *domain, cur_pol.flip(), col)?;
            collect_var_polarities(arena, *codomain, cur_pol, col)
        }
        Ty::ModArrow { codomain, .. } => collect_var_polarities(arena, *codomain, cur_pol, col),
        Ty::Constr { stamp, args, .. } => {
            for (idx, arg_ty) in args.iter().enumerate() {
                let param_var = constructor_param_variance(arena, *stamp, idx);
                collect_var_polarities(arena, *arg_ty, combine_variance(cur_pol, param_var), col)?;
            }
            Ok(())
        }
        Ty::Poly(scheme) => collect_var_polarities(arena, scheme.body, cur_pol, col),
        Ty::PolyVariant(row_id) => {
            let (cid, row) = arena.repr_poly_row(*row_id)?;
            if row.kind != olang_syntax::ast::PolyVariantKind::Exact && row.level > col.outer_level
            {
                col.poly_rows.insert(cid);
            }
            for spec in row.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => collect_var_polarities(arena, *p, cur_pol, col)?,
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_var_polarities(arena, *p, cur_pol, col)?;
                        }
                    }
                }
            }
            Ok(())
        }
        Ty::Object(obj_id) => {
            let (cid, row) = arena.repr_obj_row(*obj_id)?;
            if row.open_flag == olang_syntax::ast::ClosedFlag::Open && row.level > col.outer_level {
                col.obj_rows.insert(cid);
            }
            for entry in row.methods.values() {
                collect_var_polarities(arena, entry.ty, cur_pol, col)?;
            }
            Ok(())
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_var_polarities(arena, *ct, Polarity::Invariant, col)?;
            }
            Ok(())
        }
    }
}

/// Resolves the [`Variance`] of the `idx`-th parameter on `stamp` (covering built-ins and user types).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Nominal type [`StampId`].
/// * `idx` - 0-based parameter position.
///
/// # Returns
/// Parameter [`Variance`].
#[must_use]
pub fn constructor_param_variance(arena: &TypeArena, stamp: StampId, idx: usize) -> Variance {
    if stamp == builtin_stamps::OPTION
        || stamp == builtin_stamps::RESULT
        || stamp == builtin_stamps::LIST
        || stamp == builtin_stamps::IARRAY
        || stamp == builtin_stamps::LAZY_T
        || stamp == builtin_stamps::SEQ_T
        || stamp == builtin_stamps::EITHER_T
    {
        return Variance::Covariant;
    }
    if stamp == builtin_stamps::REF
        || stamp == builtin_stamps::ARRAY
        || stamp == builtin_stamps::ATOMIC_T
        || stamp == builtin_stamps::ATOMIC_LOC
        || stamp == builtin_stamps::DYNARRAY_T
    {
        return Variance::Invariant;
    }
    arena
        .get_type_decl(stamp)
        .and_then(|d| d.variances.get(idx).copied())
        .unwrap_or(Variance::Invariant)
}

/// Checks whether the `idx`-th parameter of type constructor `stamp` is injective for GADT equations.
///
/// Nominal generative types (`Variant`, `Record`, `Open`, `External`, and built-in stamps) are
/// always injective; `Abstract` and `Alias` constructors are injective only when parameter `idx`
/// carries [`InjectivityFlag::Injective`] (declared via `!'a` or inferred from an injective manifest).
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Type constructor [`StampId`].
/// * `idx` - 0-based parameter position.
///
/// # Returns
/// `true` iff `T(... tau_idx ...) == T(... sigma_idx ...)` implies `tau_idx == sigma_idx`.
#[must_use]
pub fn constructor_param_injective(arena: &TypeArena, stamp: StampId, idx: usize) -> bool {
    let Some(decl) = arena.get_type_decl(stamp) else {
        return true;
    };
    match decl.kind {
        SemTypeKind::Variant(_)
        | SemTypeKind::Record(_)
        | SemTypeKind::Open
        | SemTypeKind::External(_) => true,
        SemTypeKind::Abstract | SemTypeKind::Alias(_) => {
            decl.injectivities.get(idx).copied() == Some(InjectivityFlag::Injective)
        }
    }
}

/// Multiplies an enclosing [`Polarity`] by a type constructor parameter's [`Variance`].
///
/// # Arguments
/// * `enclosing` - Enclosing [`Polarity`].
/// * `param_var` - Declared [`Variance`] of the constructor parameter.
///
/// # Returns
/// Resulting child [`Polarity`].
#[must_use]
const fn combine_variance(enclosing: Polarity, param_var: Variance) -> Polarity {
    match param_var {
        Variance::Covariant => enclosing,
        Variance::Contravariant => enclosing.flip(),
        Variance::Invariant => Polarity::Invariant,
    }
}

/// Classifies whether an AST expression `expr_id` is syntactically [`Expansiveness::NonExpansive`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
/// * `has_params` - `true` when the `let` binding has one or more syntactic parameters.
///
/// # Returns
/// [`Expansiveness`] classification.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `expr_id` is out of bounds.
pub fn classify_expansiveness(
    ast: &AstArena,
    expr_id: ExprId,
    has_params: bool,
) -> OlangResult<Expansiveness> {
    if has_params {
        return Ok(Expansiveness::NonExpansive);
    }
    match &ast.get(expr_id)?.kind {
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Function(_)
        | Expr::Lazy(_)
        | Expr::PackModule { .. }
        | Expr::PolyVariant { arg: None, .. } => Ok(Expansiveness::NonExpansive),
        Expr::Tuple(items) => {
            for (_, sub) in items {
                if classify_expansiveness(ast, *sub, false)? == Expansiveness::Expansive {
                    return Ok(Expansiveness::Expansive);
                }
            }
            Ok(Expansiveness::NonExpansive)
        }
        Expr::Construct { ctor, arg } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                if classify_expansiveness(ast, *hd, false)? == Expansiveness::Expansive
                    || classify_expansiveness(ast, *tl, false)? == Expansiveness::Expansive
                {
                    return Ok(Expansiveness::Expansive);
                }
                return Ok(Expansiveness::NonExpansive);
            }
            arg.as_ref().map_or(Ok(Expansiveness::NonExpansive), |p| {
                classify_expansiveness(ast, *p, false)
            })
        }
        Expr::PolyVariant { arg: Some(p), .. }
        | Expr::Constraint { expr: p, .. }
        | Expr::Coerce { expr: p, .. }
        | Expr::Attributed { expr: p, .. } => classify_expansiveness(ast, *p, false),
        Expr::Array {
            kind: olang_syntax::ast::ArrayKind::ImmutableIarray,
            elems,
        } => {
            for e in elems {
                if classify_expansiveness(ast, *e, false)? == Expansiveness::Expansive {
                    return Ok(Expansiveness::Expansive);
                }
            }
            Ok(Expansiveness::NonExpansive)
        }
        Expr::Let { bindings, body, .. } => {
            for b in bindings {
                if classify_expansiveness(ast, b.expr, !b.params.is_empty())?
                    == Expansiveness::Expansive
                {
                    return Ok(Expansiveness::Expansive);
                }
            }
            classify_expansiveness(ast, *body, false)
        }
        Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array {
            kind: olang_syntax::ast::ArrayKind::MutableOrInferred,
            ..
        }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::Assert(_)
        | Expr::Extension { .. } => Ok(Expansiveness::Expansive),
    }
}

/// Resolves a [`SourceSpan`] via [`olang_syntax::source_map::SourceMap`] into a [`UnifySite`].
///
/// # Arguments
/// * `source_map` - [`olang_syntax::source_map::SourceMap`] for the current unit.
/// * `span` - Target [`SourceSpan`].
///
/// # Returns
/// Resolved [`UnifySite`].
#[must_use]
pub fn span_to_site(
    source_map: &olang_syntax::source_map::SourceMap,
    span: SourceSpan,
) -> UnifySite {
    let loc = source_map.resolve_offset(span.start());
    UnifySite {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
    }
}
