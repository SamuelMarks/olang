// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Skolem occurrence checks, Rémy + Garrigue generalization, constructor variance/injectivity, and value expansiveness.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_syntax::ast::{
    AstArena, ConstructorHead, Expr, InjectivityFlag, LocalDeclItem, ModExpr, MutableFlag,
    ParamLabel, StructItem, Variance,
};
use olang_types::{
    compiler::{ExprId, SkolemId, StampId, TypeLevel, TypeVarId},
    span::SourceSpan,
};

use crate::types::{
    Expansiveness, Polarity, PolyTagSpec, SemTypeKind, Ty, TypeArena, TypeId, TypeScheme,
    TypeVarState, WeakFlag, builtin_stamps,
};

use super::UnifySite;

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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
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
        Ty::ModArrow {
            sig_id, codomain, ..
        } => collect_mod_arrow_polarities(arena, *sig_id, *codomain, cur_pol, col),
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
            let row_cloned = row.clone();
            if row_cloned.kind != olang_syntax::ast::PolyVariantKind::Exact
                && row_cloned.level > col.outer_level
            {
                col.poly_rows.insert(cid);
            }
            if let Some(rt) = row_cloned.row_tail {
                collect_var_polarities(arena, rt, Polarity::Invariant, col)?;
            }
            for spec in row_cloned.tags.values() {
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
            let row_cloned = row.clone();
            if row_cloned.open_flag == olang_syntax::ast::ClosedFlag::Open
                && row_cloned.level > col.outer_level
            {
                col.obj_rows.insert(cid);
            }
            if let Some(rt) = row_cloned.row_tail {
                collect_var_polarities(arena, rt, Polarity::Invariant, col)?;
            }
            for entry in row_cloned.methods.values() {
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

/// Collects generalizable variable polarities across a [`Ty::ModArrow`] parameter signature and codomain.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `sig_id` - Formal module parameter [`crate::types::SigId`].
/// * `codomain` - Result [`TypeId`].
/// * `cur_pol` - Active [`Polarity`] at this position.
/// * `col` - Mutable [`PolarityCollector`].
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_mod_arrow_polarities(
    arena: &TypeArena,
    sig_id: crate::types::SigId,
    codomain: TypeId,
    cur_pol: Polarity,
    col: &mut PolarityCollector,
) -> OlangResult<()> {
    if let Ok(crate::types::SemSig::Structure(body)) = arena.get_sig(sig_id) {
        for &st in body.types.values() {
            if let Some(man) = arena.get_type_decl(st).and_then(|d| d.manifest) {
                collect_var_polarities(arena, man, Polarity::Invariant, col)?;
            }
        }
        for v in body.values.values() {
            collect_var_polarities(arena, v.scheme.body, cur_pol.flip(), col)?;
        }
    }
    collect_var_polarities(arena, codomain, cur_pol, col)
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
        Variance::Bivariant => Polarity::Covariant,
    }
}

/// Classifies whether a parameterless value-binding RHS expression is [`Expansiveness::NonExpansive`]
/// or [`Expansiveness::Expansive`] under Garrigue's relaxed value restriction.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Map from [`ExprId`] to inferred [`TypeId`].
/// * `expr_id` - Candidate right-hand-side [`ExprId`].
///
/// # Returns
/// [`Expansiveness`] classification.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `expr_id` is out of bounds.
pub fn classify_value_expansiveness(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
) -> OlangResult<Expansiveness> {
    classify_expansiveness(ast, arena, expr_types, expr_id, false)
}

/// Classifies whether an AST expression `expr_id` is semantically [`Expansiveness::NonExpansive`].
///
/// Follows OCaml 5 value-restriction rules:
/// * `Expr::Lazy(inner)` delegates to `classify_expansiveness` on `inner`.
/// * `Expr::Record` (and inline-record `Expr::Construct`) is `NonExpansive` iff every declared
///   record field is `Immutable` and every sub-expression is `NonExpansive`.
/// * `Expr::LetLocalItem` with `LocalDeclItem::Open` / `Type` / `ModuleType` / `Exception` /
///   non-expansive `Module` delegates to `body`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Map from [`ExprId`] to inferred [`TypeId`].
/// * `expr_id` - Candidate [`ExprId`].
/// * `has_params` - `true` when the `let` binding has one or more syntactic parameters.
///
/// # Returns
/// [`Expansiveness`] classification.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] if `expr_id` is out of bounds.
pub(crate) fn classify_expansiveness(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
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
        | Expr::PackModule { .. }
        | Expr::PolyVariant { arg: None, .. } => Ok(Expansiveness::NonExpansive),
        Expr::Lazy(inner) => classify_expansiveness(ast, arena, expr_types, *inner, false),
        Expr::Tuple(items) => {
            for (_, sub) in items {
                if classify_expansiveness(ast, arena, expr_types, *sub, false)?
                    == Expansiveness::Expansive
                {
                    return Ok(Expansiveness::Expansive);
                }
            }
            Ok(Expansiveness::NonExpansive)
        }
        Expr::Construct { ctor, arg } => {
            classify_construct_expansiveness(ast, arena, expr_types, expr_id, ctor, *arg)
        }
        Expr::Record { base, fields } => {
            if !record_expr_is_all_immutable(arena, expr_types.get(&expr_id).copied()) {
                return Ok(Expansiveness::Expansive);
            }
            classify_record_subexprs_expansiveness(ast, arena, expr_types, *base, fields)
        }
        Expr::PolyVariant { arg: Some(p), .. }
        | Expr::Constraint { expr: p, .. }
        | Expr::Coerce { expr: p, .. }
        | Expr::Attributed { expr: p, .. } => {
            classify_expansiveness(ast, arena, expr_types, *p, false)
        }
        Expr::Array {
            kind: olang_syntax::ast::ArrayKind::ImmutableIarray,
            elems,
        } => {
            for e in elems {
                if classify_expansiveness(ast, arena, expr_types, *e, false)?
                    == Expansiveness::Expansive
                {
                    return Ok(Expansiveness::Expansive);
                }
            }
            Ok(Expansiveness::NonExpansive)
        }
        Expr::Let { bindings, body, .. } => {
            for b in bindings {
                if classify_expansiveness(ast, arena, expr_types, b.expr, !b.params.is_empty())?
                    == Expansiveness::Expansive
                {
                    return Ok(Expansiveness::Expansive);
                }
            }
            classify_expansiveness(ast, arena, expr_types, *body, false)
        }
        Expr::LetLocalItem { item, body } => {
            if local_item_is_non_expansive(ast, arena, expr_types, item)? {
                classify_expansiveness(ast, arena, expr_types, *body, false)
            } else {
                Ok(Expansiveness::Expansive)
            }
        }
        Expr::LetOp { .. }
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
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

/// Classifies expansiveness of an ADT/inline-record constructor expression.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression types.
/// * `expr_id` - Enclosing [`Expr::Construct`] [`ExprId`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
///
/// # Returns
/// [`Expansiveness`] classification.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn classify_construct_expansiveness(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
) -> OlangResult<Expansiveness> {
    if let ConstructorHead::Cons(hd, tl) = ctor {
        if classify_expansiveness(ast, arena, expr_types, *hd, false)? == Expansiveness::Expansive
            || classify_expansiveness(ast, arena, expr_types, *tl, false)?
                == Expansiveness::Expansive
        {
            return Ok(Expansiveness::Expansive);
        }
        return Ok(Expansiveness::NonExpansive);
    }
    let Some(payload_id) = arg else {
        return Ok(Expansiveness::NonExpansive);
    };
    if let Expr::Record { base, fields } = &ast.get(payload_id)?.kind
        && let ConstructorHead::Named(qctor) = ctor
        && let Some(all_immutable) = inline_record_ctor_mutability(
            arena,
            expr_types.get(&expr_id).copied(),
            qctor.name.as_str(),
        )
    {
        if !all_immutable {
            return Ok(Expansiveness::Expansive);
        }
        return classify_record_subexprs_expansiveness(ast, arena, expr_types, *base, fields);
    }
    classify_expansiveness(ast, arena, expr_types, payload_id, false)
}

/// Checks whether `rec_ty_opt` resolves to a record declaration whose fields are all [`MutableFlag::Immutable`].
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `rec_ty_opt` - Optional inferred record [`TypeId`].
///
/// # Returns
/// `true` iff `rec_ty_opt` is a known record with zero `mutable` fields.
fn record_expr_is_all_immutable(arena: &TypeArena, rec_ty_opt: Option<TypeId>) -> bool {
    let Some(ty) = rec_ty_opt else {
        return false;
    };
    let peeled = arena.peel_head_type(ty);
    let Ok(Ty::Constr { stamp, .. }) = arena.get(peeled) else {
        return false;
    };
    let Some(decl) = arena.get_type_decl(*stamp) else {
        return false;
    };
    if let SemTypeKind::Record(fields) = &decl.kind {
        return fields
            .iter()
            .all(|f| f.mutability == MutableFlag::Immutable);
    }
    false
}

/// Checks whether `ctor_name` on `adt_ty_opt` is a `CtorPayload::InlineRecord` whose fields are all [`MutableFlag::Immutable`].
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `adt_ty_opt` - Optional inferred variant [`TypeId`].
/// * `ctor_name` - Constructor name.
///
/// # Returns
/// `Some(true)` if `ctor_name` is an all-immutable inline record, `Some(false)` if it is an inline record
/// containing a `mutable` field, or `None` if `ctor_name` is not an inline-record variant constructor.
fn inline_record_ctor_mutability(
    arena: &TypeArena,
    adt_ty_opt: Option<TypeId>,
    ctor_name: &str,
) -> Option<bool> {
    let ty = adt_ty_opt?;
    let peeled = arena.peel_head_type(ty);
    let Ok(Ty::Constr { stamp, .. }) = arena.get(peeled) else {
        return None;
    };
    let decl = arena.get_type_decl(*stamp)?;
    if let SemTypeKind::Variant(ctors) = &decl.kind {
        return ctors
            .iter()
            .find(|c| c.name == ctor_name)
            .and_then(|c| match &c.payload {
                crate::types::CtorPayload::InlineRecord(fs) => {
                    Some(fs.iter().all(|f| f.mutability == MutableFlag::Immutable))
                }
                crate::types::CtorPayload::Nullary | crate::types::CtorPayload::Tuple(_) => None,
            });
    }
    None
}

/// Classifies expansiveness of `base` and initialized field expressions in a record literal.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression types.
/// * `base` - Optional `{ base with ... }` [`ExprId`].
/// * `fields` - Slice of [`olang_syntax::ast::RecordExprField`]s.
///
/// # Returns
/// [`Expansiveness::NonExpansive`] iff `base` and all explicit field values are non-expansive.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn classify_record_subexprs_expansiveness(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    base: Option<ExprId>,
    fields: &[olang_syntax::ast::RecordExprField],
) -> OlangResult<Expansiveness> {
    if let Some(b) = base
        && classify_expansiveness(ast, arena, expr_types, b, false)? == Expansiveness::Expansive
    {
        return Ok(Expansiveness::Expansive);
    }
    for rf in fields {
        if let Some(val_e) = rf.value
            && classify_expansiveness(ast, arena, expr_types, val_e, false)?
                == Expansiveness::Expansive
        {
            return Ok(Expansiveness::Expansive);
        }
    }
    Ok(Expansiveness::NonExpansive)
}

/// Checks whether a local `let open` / `let module` / `let type` item is non-expansive.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression types.
/// * `item` - [`LocalDeclItem`].
///
/// # Returns
/// `Ok(true)` iff `item` performs no expansive evaluation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn local_item_is_non_expansive(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    item: &LocalDeclItem,
) -> OlangResult<bool> {
    match item {
        LocalDeclItem::Open { expr, .. } => {
            mod_expr_is_non_expansive(ast, arena, expr_types, *expr)
        }
        LocalDeclItem::Module(mb) => {
            if mb.params.is_empty() {
                mod_expr_is_non_expansive(ast, arena, expr_types, mb.expr)
            } else {
                Ok(true)
            }
        }
        LocalDeclItem::Type { .. }
        | LocalDeclItem::ModuleType { .. }
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Exception(_) => Ok(true),
        LocalDeclItem::Class(_) => Ok(false),
    }
}

/// Checks whether a [`olang_types::compiler::ModExprId`] is syntactically non-expansive (`M.(v)`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression types.
/// * `me_id` - [`olang_types::compiler::ModExprId`].
///
/// # Returns
/// `Ok(true)` iff evaluating `me_id` performs no functor application or mutable allocation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn mod_expr_is_non_expansive(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    me_id: olang_types::compiler::ModExprId,
) -> OlangResult<bool> {
    match &ast.get(me_id)?.kind {
        ModExpr::Path(_) | ModExpr::Functor { .. } => Ok(true),
        ModExpr::Constraint { expr, .. } => {
            mod_expr_is_non_expansive(ast, arena, expr_types, *expr)
        }
        ModExpr::Unpack { expr, .. } => Ok(classify_expansiveness(
            ast, arena, expr_types, *expr, false,
        )? == Expansiveness::NonExpansive),
        ModExpr::Struct(items) => {
            for &it in items {
                match &ast.get(it)?.kind {
                    StructItem::Value { bindings, .. } => {
                        for b in bindings {
                            if classify_expansiveness(
                                ast,
                                arena,
                                expr_types,
                                b.expr,
                                !b.params.is_empty(),
                            )? == Expansiveness::Expansive
                            {
                                return Ok(false);
                            }
                        }
                    }
                    StructItem::Eval(e) => {
                        if classify_expansiveness(ast, arena, expr_types, *e, false)?
                            == Expansiveness::Expansive
                        {
                            return Ok(false);
                        }
                    }
                    StructItem::Module(mb) => {
                        if mb.params.is_empty()
                            && !mod_expr_is_non_expansive(ast, arena, expr_types, mb.expr)?
                        {
                            return Ok(false);
                        }
                    }
                    StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                        if !mod_expr_is_non_expansive(ast, arena, expr_types, *expr)? {
                            return Ok(false);
                        }
                    }
                    StructItem::External(_)
                    | StructItem::Type { .. }
                    | StructItem::TypeExt(_)
                    | StructItem::Exception(_)
                    | StructItem::ModuleType { .. }
                    | StructItem::ClassType(_)
                    | StructItem::FloatingAttr(_) => {}
                    StructItem::RecModule(_)
                    | StructItem::Class(_)
                    | StructItem::Extension { .. } => {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        }
        ModExpr::Apply { .. } | ModExpr::Extension { .. } => Ok(false),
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
