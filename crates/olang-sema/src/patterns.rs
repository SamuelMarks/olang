// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix usefulness, exhaustiveness witness synthesis, and redundancy warnings.
//!
//! Analyzes `match` and `function` arms under OCaml 5.5.2 `-w +A` rules:
//! * Emits a `not exhaustive` warning with a synthesized missing witness when inhabited values
//!   remain uncovered (pruning provably uninhabited GADT & OCaml 5.5 `external` constructors!).
//! * Emits an `unused` match-case warning when an arm's pattern is completely subsumed by prior
//!   unguarded arms.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::ast::{
    BoolLit, Constant, ConstructorHead, MatchArm, MatchRhs, Pattern, PolyVariantKind,
};
use olang_types::{compiler::PatId, span::SourceSpan};

use crate::{
    checker::TypeChecker,
    gadts::is_ctor_inhabited,
    types::{CtorPayload, PrimTy, SemTypeKind, Ty, TypeArena, TypeId, builtin_stamps},
};

/// Simplified head constructor token used by the Maranget specialization matrix.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HeadToken {
    /// Boolean literal (`false` or `true`).
    Bool(bool),
    /// Unit `()`.
    Unit,
    /// Named ADT / GADT constructor with positional sub-pattern arity.
    Variant {
        /// Constructor name.
        name: String,
        /// Flattened positional sub-pattern arity (`0` for nullary, `1` for unary/tuple-wrapped).
        arity: usize,
    },
    /// Empty list `[]`.
    Nil,
    /// Non-empty list `_ :: _`.
    Cons,
    /// Polymorphic variant backtick tag with arity (`0` or `1`).
    PolyTag {
        /// Tag name without `` ` ``.
        tag: String,
        /// `0` or `1`.
        arity: usize,
    },
    /// Tuple of fixed `arity`.
    Tuple(usize),
    /// Nominal or inline record product constructor with canonical ordered field names.
    Record(Vec<String>),
    /// Array literal of fixed `len`.
    Array(usize),
    /// Scalar literal (`int`, `char`, `string`, `float`) formatted canonically.
    Scalar(String),
}

/// Normalized Maranget pattern tree with `|` or-patterns expanded as branches and wrappers stripped.
#[derive(Clone, Debug)]
enum NormPat {
    /// Wildcard `_` or variable `x`.
    Wildcard,
    /// Disjunctive `p1 | p2`.
    Or(Box<Self>, Box<Self>),
    /// Constructed head with `args.len() == head_arity`.
    Constructed(HeadToken, Vec<Self>),
}

/// Runs Maranget usefulness (redundancy) and exhaustiveness checks over `arms`!
///
/// `exception` and OCaml 5.3 `effect` handler arms live in separate control-flow channels and are
/// excluded from the value pattern matrix, matching OCaml 5.5.2 semantics.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `scrutinee_ty` - Scrutinee [`TypeId`].
/// * `arms` - Surface [`MatchArm`] slice.
/// * `match_span` - Enclosing `match` / `function` [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] only on invalid arena handles.
pub fn analyze_match_arms(
    tc: &mut TypeChecker<'_>,
    scrutinee_ty: TypeId,
    arms: &[MatchArm],
    match_span: SourceSpan,
) -> OlangResult<()> {
    let mut prior_unguarded: Vec<Vec<NormPat>> = Vec::new();
    let mut has_refutation = false;

    for arm in arms {
        if matches!(arm.rhs, MatchRhs::RefutationDot) {
            has_refutation = true;
            continue;
        }
        let pat_kind = &tc.ast.get(arm.pat)?.kind;
        if matches!(pat_kind, Pattern::Exception(_) | Pattern::Effect { .. }) {
            continue;
        }

        let norm = lower_norm_pat(tc, arm.pat, scrutinee_ty)?;
        if !is_useful(
            tc.arena,
            &prior_unguarded,
            std::slice::from_ref(&norm),
            &[scrutinee_ty],
            0,
        )? {
            tc.emit_warning(
                arm.span,
                OcamlWarningNumber::REDUNDANT_CASE,
                "this match case is unused",
            )?;
        }

        if arm.guard.is_none() {
            prior_unguarded.push(vec![norm]);
        }
    }

    if has_refutation && prior_unguarded.is_empty() {
        return Ok(());
    }

    if let Some(witness) = find_uncovered_witness(tc.arena, &prior_unguarded, &[scrutinee_ty], 0)? {
        tc.emit_warning(
            match_span,
            OcamlWarningNumber::PARTIAL_MATCH,
            format!("this pattern-matching is not exhaustive (missing: {witness})"),
        )?;
    }
    Ok(())
}

/// Converts a surface [`PatId`] into a [`NormPat`], specializing `Pattern::Record` and `#type` dispatch patterns.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - [`PatId`].
/// * `col_ty` - Expected column [`TypeId`] of `pat_id`.
///
/// # Returns
/// Normalized [`NormPat`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
fn lower_norm_pat(tc: &mut TypeChecker<'_>, pat_id: PatId, col_ty: TypeId) -> OlangResult<NormPat> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. } => Ok(NormPat::Wildcard),
        Pattern::Record { fields, .. } => lower_record_norm_pat(tc, fields, col_ty),
        Pattern::TypeDispatch(qtype) => lower_type_dispatch_norm_pat(tc, qtype, node.span),
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Open { pat, .. } => lower_norm_pat(tc, *pat, col_ty),
        Pattern::Lazy(pat) => {
            let root = tc.arena.repr(col_ty)?;
            let inner_ty = if let Ty::Constr { args, .. } = tc.arena.get(root)?.clone() {
                args.first().copied().unwrap_or(col_ty)
            } else {
                col_ty
            };
            lower_norm_pat(tc, *pat, inner_ty)
        }
        Pattern::Or { left, right } => Ok(NormPat::Or(
            Box::new(lower_norm_pat(tc, *left, col_ty)?),
            Box::new(lower_norm_pat(tc, *right, col_ty)?),
        )),
        Pattern::Constant(c) => Ok(constant_to_norm(c)),
        Pattern::Interval { lo, hi } => Ok(NormPat::Constructed(
            HeadToken::Scalar(format!("{lo:?}..{hi:?}")),
            Vec::new(),
        )),
        Pattern::Tuple { items, .. } => {
            let tok = HeadToken::Tuple(items.len());
            let sub_tys = sub_column_types(tc.arena, col_ty, &tok)?;
            let mut subs = Vec::with_capacity(items.len());
            for (idx, (_, p)) in items.iter().enumerate() {
                let sty = sub_tys.get(idx).copied().unwrap_or(col_ty);
                subs.push(lower_norm_pat(tc, *p, sty)?);
            }
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::Array { elems, .. } => {
            let tok = HeadToken::Array(elems.len());
            let sub_tys = sub_column_types(tc.arena, col_ty, &tok)?;
            let mut subs = Vec::with_capacity(elems.len());
            for (idx, &p) in elems.iter().enumerate() {
                let sty = sub_tys.get(idx).copied().unwrap_or(col_ty);
                subs.push(lower_norm_pat(tc, p, sty)?);
            }
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::PolyVariant { tag, arg } => {
            let tok = HeadToken::PolyTag {
                tag: tag.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let subs = if let Some(a) = arg {
                let sub_tys = sub_column_types(tc.arena, col_ty, &tok)?;
                let sty = sub_tys.first().copied().unwrap_or(col_ty);
                vec![lower_norm_pat(tc, *a, sty)?]
            } else {
                Vec::new()
            };
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::Construct { ctor, arg, .. } => match ctor {
            ConstructorHead::Nil => Ok(NormPat::Constructed(HeadToken::Nil, Vec::new())),
            ConstructorHead::Cons(hd, tl) => {
                let sub_tys = sub_column_types(tc.arena, col_ty, &HeadToken::Cons)?;
                let elem_ty = sub_tys.first().copied().unwrap_or(col_ty);
                Ok(NormPat::Constructed(
                    HeadToken::Cons,
                    vec![
                        lower_norm_pat(tc, *hd, elem_ty)?,
                        lower_norm_pat(tc, *tl, col_ty)?,
                    ],
                ))
            }
            ConstructorHead::Named(qc) => {
                let tok = HeadToken::Variant {
                    name: qc.name.as_str().to_owned(),
                    arity: usize::from(arg.is_some()),
                };
                let subs = if let Some(a) = arg {
                    let sub_tys = sub_column_types(tc.arena, col_ty, &tok)?;
                    let sty = sub_tys.first().copied().unwrap_or(col_ty);
                    vec![lower_norm_pat(tc, *a, sty)?]
                } else {
                    Vec::new()
                };
                Ok(NormPat::Constructed(tok, subs))
            }
        },
    }
}

/// Lowers a [`Pattern::Record`] into a product [`HeadToken::Record`] in Maranget's matrix.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `fields` - Record field sub-patterns.
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Lowered [`NormPat`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
fn lower_record_norm_pat(
    tc: &mut TypeChecker<'_>,
    fields: &[olang_syntax::ast::RecordPatField],
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let Some(canon_fields) = extract_record_fields(tc.arena, col_ty)? else {
        return Ok(NormPat::Wildcard);
    };
    let mut names = Vec::with_capacity(canon_fields.len());
    let mut subs = Vec::with_capacity(canon_fields.len());
    for (fname, fty) in canon_fields {
        let sub_norm = if let Some(rf) = fields.iter().find(|r| r.field.name.as_str() == fname) {
            if let Some(sp) = rf.pat {
                lower_norm_pat(tc, sp, fty)?
            } else {
                NormPat::Wildcard
            }
        } else {
            NormPat::Wildcard
        };
        names.push(fname);
        subs.push(sub_norm);
    }
    Ok(NormPat::Constructed(HeadToken::Record(names), subs))
}

/// Lowers a `#type_path` polymorphic-variant dispatch pattern into an [`NormPat::Or`] chain.
///
/// # Arguments
/// * `tc` - Mutable [`TypeChecker`].
/// * `qtype` - Qualified type path.
/// * `span` - Pattern [`SourceSpan`].
///
/// # Returns
/// Expanded [`NormPat`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unbound or non-polymorphic-variant type paths.
fn lower_type_dispatch_norm_pat(
    tc: &mut TypeChecker<'_>,
    qtype: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    span: SourceSpan,
) -> OlangResult<NormPat> {
    let (stamp, _) = tc
        .env
        .resolve_type_stamp(tc.arena, qtype, tc.source_map, span, tc.symbols)?;
    let tags = crate::rows::expand_poly_type_dispatch(tc.arena, stamp, tc.source_map, span)?;
    let mut acc: Option<NormPat> = None;
    for (tag, spec) in tags {
        let arity = usize::from(!matches!(spec, crate::types::PolyTagSpec::Nullary));
        let np = NormPat::Constructed(
            HeadToken::PolyTag { tag, arity },
            vec![NormPat::Wildcard; arity],
        );
        acc = Some(match acc {
            None => np,
            Some(prev) => NormPat::Or(Box::new(prev), Box::new(np)),
        });
    }
    Ok(acc.unwrap_or(NormPat::Wildcard))
}

/// Converts a [`Constant`] into a nullary [`NormPat::Constructed`].
///
/// # Arguments
/// * `c` - Surface [`Constant`].
///
/// # Returns
/// [`NormPat`].
fn constant_to_norm(c: &Constant) -> NormPat {
    match c {
        Constant::Unit => NormPat::Constructed(HeadToken::Unit, Vec::new()),
        Constant::Bool(BoolLit::False) => NormPat::Constructed(HeadToken::Bool(false), Vec::new()),
        Constant::Bool(BoolLit::True) => NormPat::Constructed(HeadToken::Bool(true), Vec::new()),
        Constant::Int(s, _) | Constant::Float(s) => {
            NormPat::Constructed(HeadToken::Scalar(s.clone()), Vec::new())
        }
        Constant::Char(b) => {
            NormPat::Constructed(HeadToken::Scalar(format!("char:{b}")), Vec::new())
        }
        Constant::String(bs) => NormPat::Constructed(
            HeadToken::Scalar(format!("str:{}", String::from_utf8_lossy(bs))),
            Vec::new(),
        ),
        Constant::RawString { body, .. } => {
            NormPat::Constructed(HeadToken::Scalar(format!("str:{body}")), Vec::new())
        }
    }
}

/// Maranget `U(P, q)` predicate testing whether pattern vector `q` matches at least one value
/// uncovered by matrix `matrix`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (for GADT constructor inhabitation pruning).
/// * `matrix` - Prior unguarded pattern rows.
/// * `q` - Candidate pattern vector.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion depth bound (`<= 12`).
///
/// # Returns
/// `Ok(true)` if `q` is useful relative to `matrix`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn is_useful(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q: &[NormPat],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    if depth > 12 {
        return Ok(false);
    }
    let Some((q_head, q_tail)) = q.split_first() else {
        return Ok(matrix.is_empty());
    };
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let head_ty = col_tys.first().copied().unwrap_or(unit_ty);
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    match q_head {
        NormPat::Or(left, right) => {
            let mut q_left = vec![(**left).clone()];
            q_left.extend_from_slice(q_tail);
            if is_useful(arena, matrix, &q_left, col_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
            let mut q_right = vec![(**right).clone()];
            q_right.extend_from_slice(q_tail);
            is_useful(arena, matrix, &q_right, col_tys, depth.saturating_add(1))
        }
        NormPat::Constructed(tok, sub_args) => {
            let sub_tys = sub_column_types(arena, head_ty, tok)?;
            let mut next_tys = sub_tys;
            next_tys.extend_from_slice(tail_tys);
            let spec_m = specialize_matrix(matrix, tok);
            let mut spec_q = sub_args.clone();
            spec_q.extend_from_slice(q_tail);
            is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))
        }
        NormPat::Wildcard => {
            let used_heads = collect_column0_heads(matrix);
            if let Some(complete_sig) = complete_type_signature(arena, head_ty)? {
                let all_present = complete_sig.iter().all(|t| used_heads.contains(t));
                if all_present {
                    for tok in &complete_sig {
                        let sub_tys = sub_column_types(arena, head_ty, tok)?;
                        let mut next_tys = sub_tys.clone();
                        next_tys.extend_from_slice(tail_tys);
                        let spec_m = specialize_matrix(matrix, tok);
                        let mut spec_q = vec![NormPat::Wildcard; sub_tys.len()];
                        spec_q.extend_from_slice(q_tail);
                        if is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))? {
                            return Ok(true);
                        }
                    }
                    return Ok(false);
                }
            }
            let def_m = default_matrix(matrix);
            is_useful(arena, &def_m, q_tail, tail_tys, depth.saturating_add(1))
        }
    }
}

/// Synthesizes a human-readable uncovered value witness if `matrix` is non-exhaustive, or `None` if exhaustive!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound.
///
/// # Returns
/// `Ok(Some(witness_str))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn find_uncovered_witness(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<Option<String>> {
    Ok(find_uncovered_witness_vec(arena, matrix, col_tys, depth)?
        .and_then(|v| v.into_iter().next()))
}

/// Multi-column Maranget uncovered-witness synthesizer returning one witness string per column in `col_tys`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound.
///
/// # Returns
/// `Ok(Some(witness_vec))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn find_uncovered_witness_vec(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<Option<Vec<String>>> {
    if depth > 10 {
        return Ok(None);
    }
    let Some(&head_ty) = col_tys.first() else {
        return Ok(if matrix.is_empty() {
            Some(Vec::new())
        } else {
            None
        });
    };
    if matrix.is_empty() && depth > 0 {
        return Ok(Some(vec![String::from("_"); col_tys.len()]));
    }
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    if let Some(complete_sig) = complete_type_signature(arena, head_ty)? {
        if complete_sig.is_empty() {
            return Ok(None);
        }
        for tok in &complete_sig {
            let sub_tys = sub_column_types(arena, head_ty, tok)?;
            let arity = sub_tys.len();
            let mut next_tys = sub_tys;
            next_tys.extend_from_slice(tail_tys);
            let spec_m = specialize_matrix(matrix, tok);
            if let Some(sub_vec) =
                find_uncovered_witness_vec(arena, &spec_m, &next_tys, depth.saturating_add(1))?
            {
                let child_args = sub_vec.get(..arity).unwrap_or(&[]);
                let mut out = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
                out.push(format_head_witness(tok, child_args));
                out.extend(sub_vec.into_iter().skip(arity));
                return Ok(Some(out));
            }
        }
        return Ok(None);
    }

    let def_m = default_matrix(matrix);
    if let Some(tail_vec) =
        find_uncovered_witness_vec(arena, &def_m, tail_tys, depth.saturating_add(1))?
    {
        let mut out = Vec::with_capacity(1_usize.saturating_add(tail_vec.len()));
        out.push(String::from("_"));
        out.extend(tail_vec);
        return Ok(Some(out));
    }
    Ok(None)
}

/// Formats a [`HeadToken`] witness string from its `child_args` sub-witnesses for exhaustiveness diagnostics.
///
/// # Arguments
/// * `tok` - Missing [`HeadToken`].
/// * `child_args` - Sub-column witness strings (`len == head_token_arity(tok)`).
///
/// # Returns
/// Formatted OCaml constructor witness (`"Blue"`, `"None"`, `"{ a = false; b = false }"`).
fn format_head_witness(tok: &HeadToken, child_args: &[String]) -> String {
    let first = child_args.first().map_or("_", String::as_str);
    match tok {
        HeadToken::Bool(b) => b.to_string(),
        HeadToken::Unit | HeadToken::Array(_) | HeadToken::Scalar(_) => String::from("()"),
        HeadToken::Nil => String::from("[]"),
        HeadToken::Cons => format!("({first} :: _)"),
        HeadToken::Variant { name, arity: 0 } => name.clone(),
        HeadToken::Variant { name, .. } => format!("{name} {first}"),
        HeadToken::PolyTag { tag, arity: 0 } => format!("`{tag}"),
        HeadToken::PolyTag { tag, .. } => format!("`{tag} {first}"),
        HeadToken::Tuple(n) => {
            let elems: Vec<&str> = (0..*n)
                .map(|i| child_args.get(i).map_or("_", String::as_str))
                .collect();
            format!("({})", elems.join(", "))
        }
        HeadToken::Record(names) => {
            let fields: Vec<String> = names
                .iter()
                .enumerate()
                .map(|(i, fname)| {
                    let v = child_args.get(i).map_or("_", String::as_str);
                    format!("{fname} = {v}")
                })
                .collect();
            format!("{{ {} }}", fields.join("; "))
        }
    }
}

/// Computes the complete inhabited constructor signature of `ty` if `ty` is a finite closed type!
///
/// Prunes provably uninhabited GADT constructors via [`is_ctor_inhabited`].
/// Returns `Ok(None)` for infinite/open types (`int`, `float`, `string`, `char`, `array`, `exn`, `[> ...]`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// `Ok(Some(tokens))` for closed finite types, `Ok(None)` for open/infinite types.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn complete_type_signature(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<HeadToken>>> {
    let root = arena.repr(ty)?;
    match arena.get(root)?.clone() {
        Ty::Prim(PrimTy::Unit) => Ok(Some(vec![HeadToken::Unit])),
        Ty::Prim(PrimTy::Bool) => Ok(Some(vec![HeadToken::Bool(false), HeadToken::Bool(true)])),
        Ty::Tuple(slots) => Ok(Some(vec![HeadToken::Tuple(slots.len())])),
        Ty::Constr { stamp, args, .. } => {
            if stamp == builtin_stamps::LIST {
                return Ok(Some(vec![HeadToken::Nil, HeadToken::Cons]));
            }
            if let Some(decl) = arena.get_type_decl(stamp).cloned() {
                match decl.kind {
                    SemTypeKind::Variant(ctors) => {
                        let mut inhabited = Vec::new();
                        for c in &ctors {
                            if is_ctor_inhabited(arena, c, root)? {
                                let arity = usize::from(!matches!(c.payload, CtorPayload::Nullary));
                                inhabited.push(HeadToken::Variant {
                                    name: c.name.clone(),
                                    arity,
                                });
                            }
                        }
                        return Ok(Some(inhabited));
                    }
                    SemTypeKind::Alias(_) => {
                        if let Some(expanded) = arena.expand_manifest(stamp, &args)? {
                            return complete_type_signature(arena, expanded);
                        }
                    }
                    SemTypeKind::Record(fields) => {
                        let names = fields.into_iter().map(|f| f.name).collect();
                        return Ok(Some(vec![HeadToken::Record(names)]));
                    }
                    SemTypeKind::Abstract | SemTypeKind::Open | SemTypeKind::External(_) => {
                        return Ok(None);
                    }
                }
            }
            Ok(None)
        }
        Ty::PolyVariant(rid) => {
            let (_, row) = arena.repr_poly_row(rid)?;
            if matches!(row.kind, PolyVariantKind::Exact | PolyVariantKind::Closed) {
                let toks = row
                    .tags
                    .iter()
                    .map(|(tag, spec)| HeadToken::PolyTag {
                        tag: tag.clone(),
                        arity: usize::from(!matches!(spec, crate::types::PolyTagSpec::Nullary)),
                    })
                    .collect();
                return Ok(Some(toks));
            }
            Ok(None)
        }
        Ty::Var(_)
        | Ty::Prim(
            PrimTy::Char
            | PrimTy::Int
            | PrimTy::Int32
            | PrimTy::Int64
            | PrimTy::Nativeint
            | PrimTy::Float
            | PrimTy::String
            | PrimTy::Bytes
            | PrimTy::Exn,
        )
        | Ty::Arrow { .. }
        | Ty::ModArrow { .. }
        | Ty::Skolem(_)
        | Ty::Poly(_)
        | Ty::Object(_)
        | Ty::Package { .. } => Ok(None),
    }
}

/// Computes the sub-column [`TypeId`]s introduced when specializing `head_ty` on `tok`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `head_ty` - Scrutinee column [`TypeId`].
/// * `tok` - Specialized [`HeadToken`].
///
/// # Returns
/// Vector of sub-column [`TypeId`]s (`len == tok_arity`).
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn sub_column_types(
    arena: &mut TypeArena,
    head_ty: TypeId,
    tok: &HeadToken,
) -> OlangResult<Vec<TypeId>> {
    let root = arena.repr(head_ty)?;
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    match tok {
        HeadToken::Bool(_) | HeadToken::Unit | HeadToken::Nil | HeadToken::Scalar(_) => {
            Ok(Vec::new())
        }
        HeadToken::Tuple(n) => {
            if let Ty::Tuple(slots) = arena.get(root)?.clone()
                && slots.len() == *n
            {
                return Ok(slots.into_iter().map(|(_, t)| t).collect());
            }
            Ok(vec![unit_ty; *n])
        }
        HeadToken::Record(_) => Ok(extract_record_fields(arena, root)?
            .into_iter()
            .flatten()
            .map(|(_, t)| t)
            .collect()),
        HeadToken::Cons => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(vec![elem, root])
        }
        HeadToken::Variant { name, arity } => {
            if *arity == 0 {
                return Ok(Vec::new());
            }
            let mut found_payload = None;
            if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
                && let Some(decl) = arena.get_type_decl(stamp).cloned()
                && let SemTypeKind::Variant(ctors) = decl.kind
            {
                for c in &ctors {
                    if &c.name == name {
                        found_payload = Some(
                            crate::gadts::instantiate_ctor_expr(
                                arena,
                                c,
                                olang_types::compiler::TypeLevel::ROOT,
                            )?
                            .payload,
                        );
                    }
                }
            }
            if let Some(CtorPayload::Tuple(ts)) = found_payload {
                if let [single] = ts.as_slice() {
                    return Ok(vec![*single]);
                }
                let slots: Vec<_> = ts.into_iter().map(|t| (None, t)).collect();
                return Ok(vec![arena.alloc(Ty::Tuple(slots))]);
            }
            if let Some(CtorPayload::InlineRecord(ifields)) = found_payload {
                return Ok(ifields
                    .iter()
                    .take(1)
                    .map(|first_f| {
                        arena.alloc(Ty::Constr {
                            stamp: first_f.owner_stamp,
                            display_name: first_f.owner_name.clone(),
                            args: first_f.owner_args.clone(),
                        })
                    })
                    .collect());
            }
            Ok(vec![root; *arity])
        }
        HeadToken::PolyTag { tag, arity } => {
            if *arity == 0 {
                return Ok(Vec::new());
            }
            if let Ty::PolyVariant(rid) = arena.get(root)?.clone() {
                let (_, r) = arena.repr_poly_row(rid)?;
                if let Some(crate::types::PolyTagSpec::Single(p)) = r.tags.get(tag) {
                    return Ok(vec![*p]);
                }
            }
            Ok(vec![unit_ty; *arity])
        }
        HeadToken::Array(n) => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(vec![elem; *n])
        }
    }
}

/// Collects all distinct [`HeadToken`]s appearing in column 0 of `matrix`.
///
/// # Arguments
/// * `matrix` - Pattern matrix.
///
/// # Returns
/// Ordered set of [`HeadToken`]s.
fn collect_column0_heads(matrix: &[Vec<NormPat>]) -> BTreeSet<HeadToken> {
    let mut out = BTreeSet::new();
    for first in matrix.iter().filter_map(|r| r.first()) {
        collect_pat_heads(first, &mut out);
    }
    out
}

/// Recursively collects [`HeadToken`]s from a [`NormPat`] (descending into `Or`).
///
/// # Arguments
/// * `p` - [`NormPat`].
/// * `out` - Output [`HeadToken`] set.
fn collect_pat_heads(p: &NormPat, out: &mut BTreeSet<HeadToken>) {
    match p {
        NormPat::Wildcard => {}
        NormPat::Or(l, r) => {
            collect_pat_heads(l, out);
            collect_pat_heads(r, out);
        }
        NormPat::Constructed(tok, _) => {
            out.insert(tok.clone());
        }
    }
}

/// Specializes `matrix` on column-0 constructor `target` (`S(c, P)` in Maranget's algorithm).
///
/// # Arguments
/// * `matrix` - Input pattern rows.
/// * `target` - Constructor [`HeadToken`].
///
/// # Returns
/// Specialized matrix.
fn specialize_matrix(matrix: &[Vec<NormPat>], target: &HeadToken) -> Vec<Vec<NormPat>> {
    let mut out = Vec::new();
    let arity = head_token_arity(target);
    for (head, tail) in matrix.iter().filter_map(|r| r.split_first()) {
        specialize_row(head, tail, target, arity, &mut out);
    }
    out
}

/// Expands a single row `(head, tail)` during `S(c, P)` specialization.
///
/// # Arguments
/// * `head` - Column-0 [`NormPat`].
/// * `tail` - Remaining row columns.
/// * `target` - Target [`HeadToken`].
/// * `arity` - Sub-pattern count of `target`.
/// * `out` - Output specialized rows.
fn specialize_row(
    head: &NormPat,
    tail: &[NormPat],
    target: &HeadToken,
    arity: usize,
    out: &mut Vec<Vec<NormPat>>,
) {
    match head {
        NormPat::Wildcard => {
            let mut r = vec![NormPat::Wildcard; arity];
            r.extend_from_slice(tail);
            out.push(r);
        }
        NormPat::Or(l, r) => {
            specialize_row(l, tail, target, arity, out);
            specialize_row(r, tail, target, arity, out);
        }
        NormPat::Constructed(tok, args) => {
            if tok == target {
                let mut r = args.clone();
                r.extend_from_slice(tail);
                out.push(r);
            }
        }
    }
}

/// Computes the default matrix `D(P)` retaining rows whose column 0 is a wildcard.
///
/// # Arguments
/// * `matrix` - Input pattern matrix.
///
/// # Returns
/// Default matrix with column 0 removed.
fn default_matrix(matrix: &[Vec<NormPat>]) -> Vec<Vec<NormPat>> {
    let mut out = Vec::new();
    for (head, tail) in matrix.iter().filter_map(|r| r.split_first()) {
        default_row(head, tail, &mut out);
    }
    out
}

/// Expands one row during `D(P)` default matrix construction.
///
/// # Arguments
/// * `head` - Column-0 [`NormPat`].
/// * `tail` - Remaining columns.
/// * `out` - Output rows.
fn default_row(head: &NormPat, tail: &[NormPat], out: &mut Vec<Vec<NormPat>>) {
    match head {
        NormPat::Wildcard => out.push(tail.to_vec()),
        NormPat::Or(l, r) => {
            default_row(l, tail, out);
            default_row(r, tail, out);
        }
        NormPat::Constructed(_, _) => {}
    }
}

/// Returns the sub-pattern column arity of `tok`.
///
/// # Arguments
/// * `tok` - [`HeadToken`].
///
/// # Returns
/// Sub-pattern count.
const fn head_token_arity(tok: &HeadToken) -> usize {
    match tok {
        HeadToken::Bool(_) | HeadToken::Unit | HeadToken::Nil | HeadToken::Scalar(_) => 0,
        HeadToken::Cons => 2,
        HeadToken::Variant { arity, .. } | HeadToken::PolyTag { arity, .. } => *arity,
        HeadToken::Tuple(n) | HeadToken::Array(n) => *n,
        HeadToken::Record(names) => names.len(),
    }
}

/// Extracts canonical ordered `(field_name, instantiated_field_ty)` pairs if `ty` resolves to a record type.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate column [`TypeId`].
///
/// # Returns
/// `Ok(Some(fields))` when `ty` is a record (after expanding public aliases), or `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
fn extract_record_fields(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<(String, TypeId)>>> {
    let root = arena.repr(ty)?;
    let Ty::Constr { stamp, args, .. } = arena.get(root)?.clone() else {
        return Ok(None);
    };
    let Some((param_vars, SemTypeKind::Record(dfields))) = arena
        .get_type_decl(stamp)
        .map(|d| (d.param_vars.clone(), d.kind.clone()))
    else {
        return Ok(None);
    };
    let mut subst = BTreeMap::new();
    for (&pv, &at) in param_vars.iter().zip(args.iter()) {
        subst.insert(pv, at);
    }
    let mut pm = BTreeMap::new();
    let mut om = BTreeMap::new();
    let mut out = Vec::with_capacity(dfields.len());
    for f in dfields {
        let fty = arena.substitute_vars(f.field_ty, &subst, &mut pm, &mut om)?;
        out.push((f.name, fty));
    }
    Ok(Some(out))
}
