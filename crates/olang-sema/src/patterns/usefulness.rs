// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget matrix specialization, uncovered witness synthesis, and interval splitting.

use super::normalize::{is_useful, matrix_has_universal_row, shares_vars_or_skolems_with_tail};
use super::{HeadToken, IntSuffixKind, MAX_MARANGET_DEPTH, NormPat, SpecializedColumn};
use crate::gadts::are_types_jointly_inhabited;
use crate::gadts::instantiate_and_unify_ctor_speculative;
use crate::gadts::is_ctor_inhabited;
use crate::gadts::resolve_non_private_aliases;
use crate::types::CtorPayload;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::SemTypeKind;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use olang_error::OlangResult;
use olang_syntax::ast::PolyVariantKind;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Evaluates `U(P, (_ :: q_tail))` with GADT-aware complete signature splitting.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Prior pattern matrix.
/// * `q_tail` - Remaining query patterns after column 0.
/// * `tys` - `(head_ty, tail_tys)`.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if `(_ :: q_tail)` is useful relative to `matrix`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn is_useful_wildcard(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q_tail: &[NormPat],
    tys: (TypeId, &[TypeId]),
    depth: u8,
) -> OlangResult<bool> {
    let (head_ty, tail_tys) = tys;
    if matrix.is_empty() && q_tail.iter().all(|p| matches!(p, NormPat::Wildcard)) {
        let mut all_tys = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
        all_tys.push(head_ty);
        all_tys.extend_from_slice(tail_tys);
        return are_types_jointly_inhabited(arena, &all_tys, 0);
    }

    if let Some(complete_sig) = complete_type_signature(arena, head_ty, matrix)? {
        if complete_sig.is_empty() {
            return Ok(false);
        }
        let is_pure_scalar_sig = complete_sig
            .iter()
            .all(|t| matches!(t, HeadToken::Bool(_) | HeadToken::CharRange { .. }));
        let used_heads = collect_column0_heads(matrix);
        let wildcard_depth_cap = if complete_sig.len() <= 1 {
            8
        } else if complete_sig.len() <= 4 {
            2
        } else {
            1
        };
        let skip_unreferenced_col0 = used_heads.is_empty()
            && (depth > wildcard_depth_cap
                || !shares_vars_or_skolems_with_tail(arena, head_ty, tail_tys)?);
        if skip_unreferenced_col0 && !are_types_jointly_inhabited(arena, &[head_ty], 0)? {
            return Ok(false);
        }
        let all_present = complete_sig
            .iter()
            .all(|t| used_heads.iter().any(|u| head_token_covers(u, t)));

        if !skip_unreferenced_col0 && (!is_pure_scalar_sig || all_present) {
            for want_zero_arity in [true, false] {
                for tok in &complete_sig {
                    if (head_token_arity(tok) == 0) != want_zero_arity {
                        continue;
                    }
                    let snap = arena.snapshot();
                    let branch_useful = match specialize_column_types(arena, head_ty, tok)? {
                        SpecializedColumn::Uninhabited => Ok(false),
                        SpecializedColumn::Inhabited(sub_tys) => {
                            let arity = sub_tys.len();
                            let mut next_tys = sub_tys;
                            next_tys.extend_from_slice(tail_tys);
                            let spec_m = specialize_matrix(matrix, tok);
                            let mut spec_q = vec![NormPat::Wildcard; arity];
                            spec_q.extend_from_slice(q_tail);
                            is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))
                        }
                    };
                    arena.rollback(snap);
                    if branch_useful? {
                        return Ok(true);
                    }
                }
            }
            return Ok(false);
        }
    }

    let def_m = default_matrix(matrix);
    is_useful(arena, &def_m, q_tail, tail_tys, depth.saturating_add(1))
}

/// Synthesizes a human-readable uncovered value witness if `matrix` is non-exhaustive, or `None` if exhaustive!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound (`<= 64`).
///
/// # Returns
/// `Ok(Some(witness_str))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn find_uncovered_witness(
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
/// Propagates GADT equations across sibling columns via [`TypeArena::snapshot`] / [`TypeArena::rollback`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Unguarded pattern rows.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion bound (`<= 64`).
///
/// # Returns
/// `Ok(Some(witness_vec))` when non-exhaustive, `Ok(None)` when exhaustive.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn find_uncovered_witness_vec(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<Option<Vec<String>>> {
    if depth > MAX_MARANGET_DEPTH || matrix_has_universal_row(matrix) {
        return Ok(None);
    }
    let Some(&head_ty) = col_tys.first() else {
        return Ok(Some(Vec::new()));
    };
    if matrix.is_empty() && depth > 0 {
        return if are_types_jointly_inhabited(arena, col_tys, 0)? {
            Ok(Some(vec![String::from("_"); col_tys.len()]))
        } else {
            Ok(None)
        };
    }
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    if let Some(complete_sig) = complete_type_signature(arena, head_ty, matrix)? {
        if complete_sig.is_empty() {
            return Ok(None);
        }
        let used_heads = collect_column0_heads(matrix);
        let wildcard_depth_cap = if complete_sig.len() <= 1 {
            8
        } else if complete_sig.len() <= 4 {
            2
        } else {
            1
        };
        let skip_unreferenced_col0 = used_heads.is_empty()
            && (depth > wildcard_depth_cap
                || !shares_vars_or_skolems_with_tail(arena, head_ty, tail_tys)?);
        if skip_unreferenced_col0 && !are_types_jointly_inhabited(arena, &[head_ty], 0)? {
            return Ok(None);
        }
        if !skip_unreferenced_col0 {
            let tuple_labels = extract_tuple_labels(arena, head_ty)?;
            for tok in &complete_sig {
                let snap = arena.snapshot();
                let sub_res = match specialize_column_types(arena, head_ty, tok)? {
                    SpecializedColumn::Uninhabited => Ok(None),
                    SpecializedColumn::Inhabited(sub_tys) => {
                        let arity = sub_tys.len();
                        let mut next_tys = sub_tys;
                        next_tys.extend_from_slice(tail_tys);
                        let spec_m = specialize_matrix(matrix, tok);
                        find_uncovered_witness_vec(
                            arena,
                            &spec_m,
                            &next_tys,
                            depth.saturating_add(1),
                        )
                        .map(|opt| opt.map(|v| (arity, v)))
                    }
                };
                arena.rollback(snap);
                if let Some((arity, sub_vec)) = sub_res? {
                    let child_args = sub_vec.get(..arity).unwrap_or(&[]);
                    let mut out = Vec::with_capacity(1_usize.saturating_add(tail_tys.len()));
                    out.push(format_head_witness(
                        tok,
                        child_args,
                        tuple_labels.as_deref(),
                    ));
                    out.extend(sub_vec.into_iter().skip(arity));
                    return Ok(Some(out));
                }
            }
            return Ok(None);
        }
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

/// Extracts optional tuple slot labels from `ty` for witness pretty-printing.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate tuple [`TypeId`].
///
/// # Returns
/// Optional vector of `Option<String>` slot label names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn extract_tuple_labels(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<Option<String>>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    if let Ty::Tuple(slots) = arena.get(root)?.clone() {
        return Ok(Some(
            slots
                .into_iter()
                .map(|(lbl, _)| lbl.map(|l| l.as_str().to_owned()))
                .collect(),
        ));
    }
    Ok(None)
}

/// Formats a [`HeadToken`] witness string from its `child_args` sub-witnesses for exhaustiveness diagnostics.
///
/// # Arguments
/// * `tok` - Missing [`HeadToken`].
/// * `child_args` - Sub-column witness strings (`len == head_token_arity(tok)`).
/// * `tuple_labels` - Optional OCaml 5.4 tuple slot labels.
///
/// # Returns
/// Formatted OCaml constructor witness (`"Blue"`, `"None"`, `"'a'"`, `"{ a = false; b = false }"`).
pub(super) fn format_head_witness(
    tok: &HeadToken,
    child_args: &[String],
    tuple_labels: Option<&[Option<String>]>,
) -> String {
    let first = child_args.first().map_or("_", String::as_str);
    match tok {
        HeadToken::Bool(b) => b.to_string(),
        HeadToken::Unit
        | HeadToken::Array(_)
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => String::from("()"),
        HeadToken::CharRange { lo, hi } => format_char_range_witness(*lo, *hi),
        HeadToken::Nil => String::from("[]"),
        HeadToken::Cons => format!("({first} :: _)"),
        HeadToken::Variant { name, arity: 0 } => name.clone(),
        HeadToken::Variant { name, .. } => format!("{name} {first}"),
        HeadToken::PolyTag { tag, arity: 0 } => format!("`{tag}"),
        HeadToken::PolyTag { tag, .. } => format!("`{tag} {first}"),
        HeadToken::Tuple(n) => {
            let elems: Vec<String> = (0..*n)
                .map(|i| {
                    let val = child_args.get(i).map_or("_", String::as_str);
                    if let Some(Some(lbl)) = tuple_labels.and_then(|ls| ls.get(i)) {
                        format!("~{lbl}:{val}")
                    } else {
                        val.to_owned()
                    }
                })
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

/// Picks a readable OCaml character literal witness inside `lo..=hi` (preferring `'a'`, `'_'`, `'0'`, `'A'`).
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound.
///
/// # Returns
/// Valid OCaml character literal string (`"'a'"`, `"'_'"`, `"'\\000'"`).
pub(super) fn format_char_range_witness(lo: u8, hi: u8) -> String {
    let chosen = (*b"a_0A")
        .into_iter()
        .find(|&pref| (lo..=hi).contains(&pref))
        .unwrap_or(lo);
    match chosen {
        b'\'' => String::from("'\\''"),
        b'\\' => String::from("'\\\\'"),
        b'\n' => String::from("'\\n'"),
        b'\r' => String::from("'\\r'"),
        b'\t' => String::from("'\\t'"),
        b' '..=b'~' => format!("'{}'", char::from(chosen)),
        _ => format!("'\\{chosen:03}'"),
    }
}

/// Ranks character intervals `lo..=hi` so readable witness characters (`'a'`, `'_'`, `'0'`, `'A'`)
/// are tried ahead of control bytes during uncovered-witness synthesis.
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound.
///
/// # Returns
/// Priority key (`0` highest .. `3` lowest).
pub(super) fn char_witness_priority(lo: u8, hi: u8) -> u8 {
    if (lo..=hi).contains(&b'a') {
        0_u8
    } else if (lo..=hi).contains(&b'_') || (lo..=hi).contains(&b'0') || (lo..=hi).contains(&b'A') {
        1_u8
    } else if hi >= b' ' && lo <= b'~' {
        2_u8
    } else {
        3_u8
    }
}

/// Computes the complete inhabited constructor signature of `ty` if `ty` is a finite closed type!
///
/// Includes partitioned 8-bit character intervals (`0..=255` on [`PrimTy::Char`]) and prunes
/// provably uninhabited GADT constructors under active `arena` equations via [`is_ctor_inhabited`].
/// Returns `Ok(None)` for infinite/open types (`int`, `float`, `string`, `array`, `exn`, `[> ...]`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Scrutinee column [`TypeId`].
/// * `matrix` - Active pattern matrix (used to partition `PrimTy::Char` along column-0 endpoints).
///
/// # Returns
/// `Ok(Some(tokens))` for closed finite types, `Ok(None)` for open/infinite types.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn complete_type_signature(
    arena: &mut TypeArena,
    ty: TypeId,
    matrix: &[Vec<NormPat>],
) -> OlangResult<Option<Vec<HeadToken>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    match arena.get(root)?.clone() {
        Ty::Prim(PrimTy::Unit) => Ok(Some(vec![HeadToken::Unit])),
        Ty::Prim(PrimTy::Bool) => Ok(Some(vec![HeadToken::Bool(false), HeadToken::Bool(true)])),
        Ty::Prim(PrimTy::Char) => {
            let mut parts = split_char_interval(0, u8::MAX, matrix);
            parts.sort_by_key(|&(lo, hi)| char_witness_priority(lo, hi));
            Ok(Some(
                parts
                    .into_iter()
                    .map(|(lo, hi)| HeadToken::CharRange { lo, hi })
                    .collect(),
            ))
        }
        Ty::Tuple(slots) => Ok(Some(vec![HeadToken::Tuple(slots.len())])),
        Ty::Constr { stamp, .. } => {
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
                    SemTypeKind::Record(fields) => {
                        let names = fields.into_iter().map(|f| f.name).collect();
                        return Ok(Some(vec![HeadToken::Record(names)]));
                    }
                    SemTypeKind::Alias(_)
                    | SemTypeKind::Abstract
                    | SemTypeKind::Open
                    | SemTypeKind::External(_) => {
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
                        arity: usize::from(!matches!(spec, PolyTagSpec::Nullary)),
                    })
                    .collect();
                return Ok(Some(toks));
            }
            Ok(None)
        }
        Ty::Var(_)
        | Ty::Prim(
            PrimTy::Int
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

/// Previews the first sub-column [`TypeId`] of `head_ty` specialized on `tok`, rolling back any
/// speculative GADT equations immediately.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `head_ty` - Parent column [`TypeId`].
/// * `tok` - Constructor [`HeadToken`].
///
/// # Returns
/// First sub-column [`TypeId`] (falling back to `head_ty`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn preview_first_sub_ty(
    arena: &mut TypeArena,
    head_ty: TypeId,
    tok: &HeadToken,
) -> OlangResult<TypeId> {
    let snap = arena.snapshot();
    let res = specialize_column_types(arena, head_ty, tok);
    arena.rollback(snap);
    Ok(match res? {
        SpecializedColumn::Inhabited(sub_tys) => sub_tys.first().copied().unwrap_or(head_ty),
        SpecializedColumn::Uninhabited => head_ty,
    })
}

/// Extracts the first type argument of a single-parameter container (`list`, `array`, `Lazy.t`),
/// falling back to `col_ty`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Container [`TypeId`].
///
/// # Returns
/// First type argument [`TypeId`] or `col_ty`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn unwrap_first_constr_arg(
    arena: &mut TypeArena,
    col_ty: TypeId,
) -> OlangResult<TypeId> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
        Ok(args.first().copied().unwrap_or(col_ty))
    } else {
        Ok(col_ty)
    }
}

/// Specializes `head_ty` on `tok`, binding active GADT constructor equations in `arena` across remaining columns.
///
/// Callers must hold a [`TypeArena::snapshot`] and roll it back after inspecting the specialized
/// sub-matrix.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `head_ty` - Scrutinee column-0 [`TypeId`].
/// * `tok` - Specialized [`HeadToken`].
///
/// # Returns
/// [`SpecializedColumn::Inhabited`] with sub-column types, or [`SpecializedColumn::Uninhabited`].
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn specialize_column_types(
    arena: &mut TypeArena,
    head_ty: TypeId,
    tok: &HeadToken,
) -> OlangResult<SpecializedColumn> {
    let root = resolve_non_private_aliases(arena, head_ty)?;
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    match tok {
        HeadToken::Bool(_)
        | HeadToken::Unit
        | HeadToken::Nil
        | HeadToken::CharRange { .. }
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => Ok(SpecializedColumn::Inhabited(Vec::new())),
        HeadToken::Tuple(n) => {
            if let Ty::Tuple(slots) = arena.get(root)?.clone()
                && slots.len() == *n
            {
                return Ok(SpecializedColumn::Inhabited(
                    slots.into_iter().map(|(_, t)| t).collect(),
                ));
            }
            Ok(SpecializedColumn::Inhabited(vec![unit_ty; *n]))
        }
        HeadToken::Record(_) => Ok(SpecializedColumn::Inhabited(
            extract_record_fields(arena, root)?
                .into_iter()
                .flatten()
                .map(|(_, t)| t)
                .collect(),
        )),
        HeadToken::Cons => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(SpecializedColumn::Inhabited(vec![elem, root]))
        }
        HeadToken::Variant { name, arity } => {
            specialize_variant_column(arena, root, name, *arity, unit_ty)
        }
        HeadToken::PolyTag { tag, arity } => {
            if *arity == 0 {
                return Ok(SpecializedColumn::Inhabited(Vec::new()));
            }
            if let Ty::PolyVariant(rid) = arena.get(root)?.clone() {
                let (_, r) = arena.repr_poly_row(rid)?;
                if let Some(spec) = r.tags.get(tag) {
                    match spec {
                        PolyTagSpec::Nullary => {
                            return Ok(SpecializedColumn::Inhabited(vec![unit_ty; *arity]));
                        }
                        PolyTagSpec::Single(p) => {
                            return Ok(SpecializedColumn::Inhabited(vec![*p]));
                        }
                        PolyTagSpec::Conjunctive { payloads, .. } => {
                            let first_p = payloads.first().copied().unwrap_or(unit_ty);
                            return Ok(SpecializedColumn::Inhabited(vec![first_p]));
                        }
                    }
                }
            }
            Ok(SpecializedColumn::Inhabited(vec![unit_ty; *arity]))
        }
        HeadToken::Array(n) => {
            let elem = if let Ty::Constr { args, .. } = arena.get(root)?.clone() {
                args.into_iter().next().unwrap_or(unit_ty)
            } else {
                unit_ty
            };
            Ok(SpecializedColumn::Inhabited(vec![elem; *n]))
        }
    }
}

/// Specializes a variant/GADT column `root` on constructor `name`, binding GADT equations in `arena`
/// and packaging tuple or `$inline_record` sub-column types.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `root` - Canonical column-0 [`TypeId`].
/// * `name` - Variant constructor name.
/// * `arity` - Sub-pattern arity (`0` or `1`).
/// * `unit_ty` - Fallback `unit` [`TypeId`].
///
/// # Returns
/// [`SpecializedColumn`] indicating inhabitability and sub-column [`TypeId`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn specialize_variant_column(
    arena: &mut TypeArena,
    root: TypeId,
    name: &str,
    arity: usize,
    unit_ty: TypeId,
) -> OlangResult<SpecializedColumn> {
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
    {
        let Some(ctor) = ctors.iter().find(|c| c.name == name) else {
            return Ok(SpecializedColumn::Uninhabited);
        };
        let Some(inst_payload) = instantiate_and_unify_ctor_speculative(arena, ctor, root)? else {
            return Ok(SpecializedColumn::Uninhabited);
        };
        if arity == 0 {
            return Ok(SpecializedColumn::Inhabited(Vec::new()));
        }
        return Ok(SpecializedColumn::Inhabited(vec![
            payload_to_sub_column_ty(arena, inst_payload, unit_ty),
        ]));
    }
    if arity == 0 {
        Ok(SpecializedColumn::Inhabited(Vec::new()))
    } else {
        Ok(SpecializedColumn::Inhabited(vec![root; arity]))
    }
}

/// Resolves a variant constructor argument's sub-column [`TypeId`], falling back to ununified payload on `.` arms.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Scrutinee column [`TypeId`].
/// * `name` - Constructor name.
///
/// # Returns
/// Resolved payload sub-column [`TypeId`] (falling back to `col_ty` for open/non-variant types).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn lower_variant_arg_sub_ty(
    arena: &mut TypeArena,
    col_ty: TypeId,
    name: &str,
) -> OlangResult<TypeId> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    if let Ty::Constr { stamp, .. } = arena.get(root)?.clone()
        && let Some(decl) = arena.get_type_decl(stamp).cloned()
        && let SemTypeKind::Variant(ctors) = decl.kind
        && let Some(ctor) = ctors.iter().find(|c| c.name == name)
    {
        if let Some(inst_payload) = instantiate_and_unify_ctor_speculative(arena, ctor, root)? {
            return Ok(payload_to_sub_column_ty(arena, inst_payload, unit_ty));
        }
        let inst =
            crate::gadts::instantiate_ctor_expr(arena, ctor, crate::gadts::SPECULATIVE_LEVEL)?;
        return Ok(payload_to_sub_column_ty(arena, inst.payload, unit_ty));
    }
    Ok(col_ty)
}

/// Packages an instantiated [`CtorPayload`] into its single flattened Maranget sub-column [`TypeId`].
///
/// Inline records preserve their substituted GADT field types inside a `$inline_record` [`Ty::Constr`]
/// carrier paired with `first_f.owner_stamp`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `payload` - Instantiated [`CtorPayload`].
/// * `unit_ty` - Fallback `unit` [`TypeId`].
///
/// # Returns
/// Sub-column [`TypeId`].
pub(super) fn payload_to_sub_column_ty(
    arena: &mut TypeArena,
    payload: CtorPayload,
    unit_ty: TypeId,
) -> TypeId {
    match payload {
        CtorPayload::Nullary => unit_ty,
        CtorPayload::Tuple(ts) => {
            if let [single] = ts.as_slice() {
                *single
            } else {
                let slots: Vec<_> = ts.into_iter().map(|t| (None, t)).collect();
                arena.alloc(Ty::Tuple(slots))
            }
        }
        CtorPayload::InlineRecord(ifields) => {
            let field_tys: Vec<TypeId> = ifields.iter().map(|f| f.field_ty).collect();
            ifields.first().map_or(unit_ty, |first_f| {
                arena.alloc(Ty::Constr {
                    stamp: first_f.owner_stamp,
                    display_name: String::from("$inline_record"),
                    args: field_tys,
                })
            })
        }
    }
}

/// Splits character interval `lo..=hi` (`lo <= hi`) into disjoint `(seg_lo, seg_hi)` parts along `matrix` cuts.
///
/// # Arguments
/// * `lo` - Inclusive lower byte bound.
/// * `hi` - Inclusive upper byte bound (`lo <= hi`).
/// * `matrix` - Active pattern matrix.
///
/// # Returns
/// Ordered non-overlapping `(seg_lo, seg_hi)` vector partitioning `lo..=hi`.
pub(super) fn split_char_interval(lo: u8, hi: u8, matrix: &[Vec<NormPat>]) -> Vec<(u8, u8)> {
    let mut cuts = BTreeSet::new();
    cuts.insert(lo);
    for row_first in matrix.iter().filter_map(|r| r.first()) {
        collect_char_cuts(row_first, lo, hi, &mut cuts);
    }
    let sorted: Vec<u8> = cuts.into_iter().collect();
    let mut out = Vec::with_capacity(sorted.len());
    for (idx, &seg_lo) in sorted.iter().enumerate() {
        let seg_hi = sorted
            .get(idx.saturating_add(1))
            .map_or(hi, |next_lo| next_lo.saturating_sub(1));
        out.push((seg_lo, seg_hi));
    }
    out
}

/// Collects character interval boundary cut-points inside `(q_lo..=q_hi)` from `pat`.
///
/// # Arguments
/// * `pat` - Column-0 [`NormPat`].
/// * `q_lo` - Query lower byte bound.
/// * `q_hi` - Query upper byte bound.
/// * `cuts` - Destination cut-point set.
pub(super) fn collect_char_cuts(pat: &NormPat, q_lo: u8, q_hi: u8, cuts: &mut BTreeSet<u8>) {
    match pat {
        NormPat::Or(l, r) => {
            collect_char_cuts(l, q_lo, q_hi, cuts);
            collect_char_cuts(r, q_lo, q_hi, cuts);
        }
        NormPat::Constructed(HeadToken::CharRange { lo: r_lo, hi: r_hi }, _) => {
            if *r_lo > q_lo && *r_lo <= q_hi {
                cuts.insert(*r_lo);
            }
            if *r_hi >= q_lo && *r_hi < q_hi {
                cuts.insert(r_hi.saturating_add(1));
            }
        }
        NormPat::Empty
        | NormPat::Wildcard
        | NormPat::Constructed(
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::IntRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => {}
    }
}

/// Splits integer interval `lo..=hi` (`lo <= hi`) into disjoint [`HeadToken::IntRange`] parts along `matrix` cuts.
///
/// # Arguments
/// * `lo` - Inclusive lower integer bound.
/// * `hi` - Inclusive upper integer bound (`lo <= hi`).
/// * `suffix` - Integer literal width suffix.
/// * `matrix` - Active pattern matrix.
///
/// # Returns
/// Ordered non-overlapping [`HeadToken::IntRange`] vector partitioning `lo..=hi`.
pub(super) fn split_int_interval(
    lo: i128,
    hi: i128,
    suffix: IntSuffixKind,
    matrix: &[Vec<NormPat>],
) -> Vec<HeadToken> {
    let mut cuts = BTreeSet::new();
    cuts.insert(lo);
    for row_first in matrix.iter().filter_map(|r| r.first()) {
        collect_int_cuts(row_first, lo, hi, suffix, &mut cuts);
    }
    let sorted: Vec<i128> = cuts.into_iter().collect();
    let mut out = Vec::with_capacity(sorted.len());
    for (idx, &seg_lo) in sorted.iter().enumerate() {
        let seg_hi = sorted
            .get(idx.saturating_add(1))
            .map_or(hi, |next_lo| next_lo.saturating_sub(1));
        out.push(HeadToken::IntRange {
            lo: seg_lo,
            hi: seg_hi,
            suffix,
        });
    }
    out
}

/// Collects integer interval boundary cut-points inside `(q_lo..=q_hi)` from `pat`.
///
/// # Arguments
/// * `pat` - Column-0 [`NormPat`].
/// * `q_lo` - Query lower integer bound.
/// * `q_hi` - Query upper integer bound.
/// * `suffix` - Target [`IntSuffixKind`].
/// * `cuts` - Destination cut-point set.
pub(super) fn collect_int_cuts(
    pat: &NormPat,
    q_lo: i128,
    q_hi: i128,
    suffix: IntSuffixKind,
    cuts: &mut BTreeSet<i128>,
) {
    match pat {
        NormPat::Or(l, r) => {
            collect_int_cuts(l, q_lo, q_hi, suffix, cuts);
            collect_int_cuts(r, q_lo, q_hi, suffix, cuts);
        }
        NormPat::Constructed(
            HeadToken::IntRange {
                lo: r_lo,
                hi: r_hi,
                suffix: r_suf,
            },
            _,
        ) => {
            if *r_suf == suffix {
                if *r_lo > q_lo && *r_lo <= q_hi {
                    cuts.insert(*r_lo);
                }
                if *r_hi >= q_lo && *r_hi < q_hi {
                    cuts.insert(r_hi.saturating_add(1));
                }
            }
        }
        NormPat::Empty
        | NormPat::Wildcard
        | NormPat::Constructed(
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::CharRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => {}
    }
}

/// Reports whether row head token `row_tok` covers elementary target token `target`.
///
/// Because `target` is always pre-split along `matrix`'s column-0 boundaries, interval containment
/// (`r_lo <= t_lo && t_hi <= r_hi`) is exact!
///
/// # Arguments
/// * `row_tok` - [`HeadToken`] from a row of `matrix`.
/// * `target` - Elementary target [`HeadToken`] being specialized.
///
/// # Returns
/// `true` if `row_tok` matches every value represented by `target`.
pub(super) fn head_token_covers(row_tok: &HeadToken, target: &HeadToken) -> bool {
    match (row_tok, target) {
        (
            HeadToken::CharRange { lo: r_lo, hi: r_hi },
            HeadToken::CharRange { lo: t_lo, hi: t_hi },
        ) => *r_lo <= *t_lo && *t_hi <= *r_hi,
        (
            HeadToken::IntRange {
                lo: r_lo,
                hi: r_hi,
                suffix: r_s,
            },
            HeadToken::IntRange {
                lo: t_lo,
                hi: t_hi,
                suffix: t_s,
            },
        ) => r_s == t_s && *r_lo <= *t_lo && *t_hi <= *r_hi,
        (
            HeadToken::Bool(_)
            | HeadToken::Unit
            | HeadToken::Variant { .. }
            | HeadToken::Nil
            | HeadToken::Cons
            | HeadToken::PolyTag { .. }
            | HeadToken::Tuple(_)
            | HeadToken::Record(_)
            | HeadToken::Array(_)
            | HeadToken::CharRange { .. }
            | HeadToken::IntRange { .. }
            | HeadToken::Scalar(_),
            _,
        ) => row_tok == target,
    }
}

/// Collects all distinct [`HeadToken`]s appearing in column 0 of `matrix`.
///
/// # Arguments
/// * `matrix` - Pattern matrix.
///
/// # Returns
/// Ordered set of [`HeadToken`]s.
pub(super) fn collect_column0_heads(matrix: &[Vec<NormPat>]) -> BTreeSet<HeadToken> {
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
pub(super) fn collect_pat_heads(p: &NormPat, out: &mut BTreeSet<HeadToken>) {
    match p {
        NormPat::Empty | NormPat::Wildcard => {}
        NormPat::Or(l, r) => {
            collect_pat_heads(l, out);
            collect_pat_heads(r, out);
        }
        NormPat::Constructed(tok, _) => {
            out.insert(tok.clone());
        }
    }
}

/// Specializes `matrix` on elementary column-0 constructor `target` (`S(c, P)` in Maranget's algorithm).
///
/// # Arguments
/// * `matrix` - Input pattern rows.
/// * `target` - Elementary constructor [`HeadToken`].
///
/// # Returns
/// Specialized matrix.
pub(super) fn specialize_matrix(matrix: &[Vec<NormPat>], target: &HeadToken) -> Vec<Vec<NormPat>> {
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
/// * `target` - Elementary target [`HeadToken`].
/// * `arity` - Sub-pattern count of `target`.
/// * `out` - Output specialized rows.
pub(super) fn specialize_row(
    head: &NormPat,
    tail: &[NormPat],
    target: &HeadToken,
    arity: usize,
    out: &mut Vec<Vec<NormPat>>,
) {
    match head {
        NormPat::Empty => {}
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
            if head_token_covers(tok, target) {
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
pub(super) fn default_matrix(matrix: &[Vec<NormPat>]) -> Vec<Vec<NormPat>> {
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
pub(super) fn default_row(head: &NormPat, tail: &[NormPat], out: &mut Vec<Vec<NormPat>>) {
    match head {
        NormPat::Wildcard => out.push(tail.to_vec()),
        NormPat::Or(l, r) => {
            default_row(l, tail, out);
            default_row(r, tail, out);
        }
        NormPat::Empty | NormPat::Constructed(_, _) => {}
    }
}

/// Returns the sub-pattern column arity of `tok`.
///
/// # Arguments
/// * `tok` - [`HeadToken`].
///
/// # Returns
/// Sub-pattern count.
pub(super) const fn head_token_arity(tok: &HeadToken) -> usize {
    match tok {
        HeadToken::Bool(_)
        | HeadToken::Unit
        | HeadToken::Nil
        | HeadToken::CharRange { .. }
        | HeadToken::IntRange { .. }
        | HeadToken::Scalar(_) => 0,
        HeadToken::Cons => 2,
        HeadToken::Variant { arity, .. } | HeadToken::PolyTag { arity, .. } => *arity,
        HeadToken::Tuple(n) | HeadToken::Array(n) => *n,
        HeadToken::Record(names) => names.len(),
    }
}

/// Builds a `field_name -> TypeId` map if `ty` resolves to a record or `$inline_record` type.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Candidate column [`TypeId`].
///
/// # Returns
/// Map from field name to instantiated [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn extract_record_field_map(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<BTreeMap<String, TypeId>> {
    Ok(extract_record_fields(arena, ty)?
        .unwrap_or_default()
        .into_iter()
        .collect())
}

/// Extracts canonical ordered `(field_name, instantiated_field_ty)` pairs if `ty` resolves to a
/// nominal record or `$inline_record` carrier type.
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
pub(super) fn extract_record_fields(
    arena: &mut TypeArena,
    ty: TypeId,
) -> OlangResult<Option<Vec<(String, TypeId)>>> {
    let root = resolve_non_private_aliases(arena, ty)?;
    let Ty::Constr {
        stamp,
        display_name,
        args,
    } = arena.get(root)?.clone()
    else {
        return Ok(None);
    };
    let Some((param_vars, SemTypeKind::Record(dfields))) = arena
        .get_type_decl(stamp)
        .map(|d| (d.param_vars.clone(), d.kind.clone()))
    else {
        return Ok(None);
    };
    if display_name == "$inline_record" {
        return Ok(Some(
            dfields
                .into_iter()
                .zip(args)
                .map(|(f, aty)| (f.name, aty))
                .collect(),
        ));
    }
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
