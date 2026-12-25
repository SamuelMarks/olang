// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Surface-pattern to NormPat lowering, GADT head equations, and usefulness entrypoints.

use super::usefulness::{
    extract_record_fields, is_useful_wildcard, lower_variant_arg_sub_ty, preview_first_sub_ty,
    specialize_column_types, specialize_matrix, split_char_interval, split_int_interval,
    unwrap_first_constr_arg,
};
use super::{HeadToken, IntSuffixKind, MAX_MARANGET_DEPTH, NormPat, SpecializedColumn};
use crate::checker::TypeChecker;
use crate::gadts::resolve_non_private_aliases;
use crate::types::PolyTagSpec;
use crate::types::PrimTy;
use crate::types::SemTypeKind;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::builtin_stamps;
use olang_error::OlangResult;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecordPatField;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::SkolemId;
use olang_types::compiler::TypeVarId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Lowers a surface [`PatId`] into a [`NormPat`], normalizing records, `#type`, intervals, and labeled tuples.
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
/// Returns [`olang_error::OlangError`] on invalid arena handles or unbound `#type` paths.
pub(super) fn lower_norm_pat(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let node = tc.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(NormPat::Wildcard),
        Pattern::Record { fields, .. } => lower_record_norm_pat(tc, fields, col_ty),
        Pattern::TypeDispatch(qtype) => lower_type_dispatch_norm_pat(tc, qtype, node.span),
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => lower_norm_pat(tc, *pat, col_ty),
        Pattern::Lazy(pat) => {
            let inner_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            lower_norm_pat(tc, *pat, inner_ty)
        }
        Pattern::Or { left, right } => Ok(NormPat::Or(
            Box::new(lower_norm_pat(tc, *left, col_ty)?),
            Box::new(lower_norm_pat(tc, *right, col_ty)?),
        )),
        Pattern::Constant(c) => Ok(constant_to_norm(c)),
        Pattern::Interval { lo, hi } => Ok(interval_to_norm(lo, hi)),
        Pattern::Tuple { items, closed } => lower_tuple_norm_pat(tc, items, *closed, col_ty),
        Pattern::Array { elems, .. } => {
            let tok = HeadToken::Array(elems.len());
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
            let mut subs = Vec::with_capacity(elems.len());
            for &p in elems {
                subs.push(lower_norm_pat(tc, p, elem_ty)?);
            }
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::PolyVariant { tag, arg } => {
            let tok = HeadToken::PolyTag {
                tag: tag.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let subs = if let Some(a) = arg {
                let sty = preview_first_sub_ty(tc.arena, col_ty, &tok)?;
                vec![lower_norm_pat(tc, *a, sty)?]
            } else {
                Vec::new()
            };
            Ok(NormPat::Constructed(tok, subs))
        }
        Pattern::Construct { ctor, arg, .. } => lower_construct_norm_pat(tc, ctor, *arg, col_ty),
    }
}

/// Checks whether `col_ty` resolves to a custom user/stdlib variant declaring `[]` or `( :: )`
/// (e.g. `Printf.Args.t` / `Format.Args.t`) rather than built-in `'a list`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// `Ok(true)` when `col_ty` is a custom variant defining `[]` or `( :: )`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn is_custom_list_variant_ty(
    arena: &mut TypeArena,
    col_ty: TypeId,
) -> OlangResult<bool> {
    let root = resolve_non_private_aliases(arena, col_ty)?;
    if let Ty::Constr { stamp, .. } = arena.get(root)?
        && *stamp != builtin_stamps::LIST
        && let Some(decl) = arena.get_type_decl(*stamp)
        && let SemTypeKind::Variant(ctors) = &decl.kind
    {
        return Ok(ctors.iter().any(|c| c.name == "[]" || c.name == "( :: )"));
    }
    Ok(false)
}

/// Lowers a [`Pattern::Construct`] into a [`NormPat`], binding speculative GADT equations while
/// lowering payload sub-patterns and rolling them back on exit.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ctor` - [`ConstructorHead<PatId>`].
/// * `arg` - Optional payload [`PatId`].
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Lowered [`NormPat`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn lower_construct_norm_pat(
    tc: &mut TypeChecker<'_>,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    match ctor {
        ConstructorHead::Nil => {
            if is_custom_list_variant_ty(tc.arena, col_ty)? {
                return Ok(NormPat::Constructed(
                    HeadToken::Variant {
                        name: String::from("[]"),
                        arity: 0,
                    },
                    Vec::new(),
                ));
            }
            Ok(NormPat::Constructed(HeadToken::Nil, Vec::new()))
        }
        ConstructorHead::Cons(hd, tl) => {
            if is_custom_list_variant_ty(tc.arena, col_ty)? {
                let snap = tc.arena.snapshot();
                let sub_res = (|| -> OlangResult<(NormPat, NormPat)> {
                    let sty = lower_variant_arg_sub_ty(tc.arena, col_ty, "( :: )")?;
                    let root_sty = resolve_non_private_aliases(tc.arena, sty)?;
                    let (hd_ty, tl_ty) = if let Ty::Tuple(slots) = tc.arena.get(root_sty)?.clone()
                        && let [(_, h), (_, t)] = slots.as_slice()
                    {
                        (*h, *t)
                    } else {
                        (col_ty, col_ty)
                    };
                    Ok((
                        lower_norm_pat(tc, *hd, hd_ty)?,
                        lower_norm_pat(tc, *tl, tl_ty)?,
                    ))
                })();
                tc.arena.rollback(snap);
                let (nh, nt) = sub_res?;
                return Ok(NormPat::Constructed(
                    HeadToken::Variant {
                        name: String::from("( :: )"),
                        arity: 1,
                    },
                    vec![NormPat::Constructed(HeadToken::Tuple(2), vec![nh, nt])],
                ));
            }
            let elem_ty = unwrap_first_constr_arg(tc.arena, col_ty)?;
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
                let snap = tc.arena.snapshot();
                let sty = lower_variant_arg_sub_ty(tc.arena, col_ty, qc.name.as_str())?;
                let sub_res = lower_norm_pat(tc, a, sty);
                tc.arena.rollback(snap);
                vec![sub_res?]
            } else {
                Vec::new()
            };
            Ok(NormPat::Constructed(tok, subs))
        }
    }
}

/// Projects an OCaml 5.4 [`Pattern::Tuple`] onto `col_ty`'s canonical slots, filling `..` omissions with wildcards.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface `(Option<LabelIdent>, PatId)` tuple items.
/// * `closed` - [`ClosedFlag::Closed`] vs [`ClosedFlag::Open`] (`..`).
/// * `col_ty` - Scrutinee column [`TypeId`].
///
/// # Returns
/// Canonicalized [`NormPat::Constructed`] with [`HeadToken::Tuple`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn lower_tuple_norm_pat(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let snap = tc.arena.snapshot();
    let res = (|| -> OlangResult<NormPat> {
        let resolved = resolve_projected_tuple_slots(tc, items, closed, col_ty)?;
        for (sty, pat_opt) in &resolved {
            if let Some(pid) = pat_opt {
                bind_top_ctor_equation_speculative(tc, *pid, *sty)?;
            }
        }
        let arity = resolved.len();
        let mut subs = Vec::with_capacity(arity);
        for (sty, pat_opt) in resolved {
            let np = if let Some(pid) = pat_opt {
                lower_norm_pat(tc, pid, sty)?
            } else {
                NormPat::Wildcard
            };
            subs.push(np);
        }
        Ok(NormPat::Constructed(HeadToken::Tuple(arity), subs))
    })();
    tc.arena.rollback(snap);
    res
}

/// Computes canonical `(slot_ty, Option<PatId>)` pairs for a tuple pattern against `col_ty`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Surface `(Option<LabelIdent>, PatId)` tuple items.
/// * `closed` - [`ClosedFlag`].
/// * `col_ty` - Column [`TypeId`].
///
/// # Returns
/// Canonical slot vector `(slot_ty, matched_pat_opt)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn resolve_projected_tuple_slots(
    tc: &mut TypeChecker<'_>,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    col_ty: TypeId,
) -> OlangResult<Vec<(TypeId, Option<PatId>)>> {
    let root = resolve_non_private_aliases(tc.arena, col_ty)?;
    if let Ty::Tuple(slots) = tc.arena.get(root)?.clone()
        && let Some(projected) = project_tuple_pat_items(items, closed, &slots)
    {
        return Ok(slots
            .into_iter()
            .zip(projected)
            .map(|((_, sty), p)| (sty, p))
            .collect());
    }
    Ok(items.iter().map(|(_, p)| (col_ty, Some(*p))).collect())
}

/// Projects `items` onto `slots` by matching optional [`LabelIdent`]s left-to-right onto unused
/// canonical slots, filling omitted slots with `None` when `closed == ClosedFlag::Open`.
///
/// # Arguments
/// * `items` - Surface `(Option<LabelIdent>, PatId)` components.
/// * `closed` - [`ClosedFlag::Closed`] vs [`ClosedFlag::Open`].
/// * `slots` - Canonical [`Ty::Tuple`] slot list.
///
/// # Returns
/// `Some(projected_pats)` (`len == slots.len()`) when projection succeeds, else `None`.
pub(super) fn project_tuple_pat_items(
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    slots: &[(Option<LabelIdent>, TypeId)],
) -> Option<Vec<Option<PatId>>> {
    let mut matched: BTreeMap<usize, PatId> = BTreeMap::new();
    for (lbl_opt, pat_id) in items {
        let slot_idx = slots.iter().enumerate().find_map(|(idx, (slbl, _))| {
            if !matched.contains_key(&idx) && slbl == lbl_opt {
                Some(idx)
            } else {
                None
            }
        })?;
        matched.insert(slot_idx, *pat_id);
    }
    if closed == ClosedFlag::Closed && matched.len() != slots.len() {
        return None;
    }
    Some((0..slots.len()).map(|idx| matched.remove(&idx)).collect())
}

/// Speculatively binds a sibling tuple slot's head GADT constructor equation so sibling slots see refined types.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Slot [`PatId`].
/// * `slot_ty` - Slot [`TypeId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn bind_top_ctor_equation_speculative(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
    slot_ty: TypeId,
) -> OlangResult<()> {
    let kind = tc.ast.get(pat_id)?.kind.clone();
    match kind {
        Pattern::Alias { pat, .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Open { pat, .. } => bind_top_ctor_equation_speculative(tc, pat, slot_ty),
        Pattern::Construct {
            ctor: ConstructorHead::Named(qc),
            arg,
            ..
        } => {
            let tok = HeadToken::Variant {
                name: qc.name.as_str().to_owned(),
                arity: usize::from(arg.is_some()),
            };
            let _ = specialize_column_types(tc.arena, slot_ty, &tok)?;
            Ok(())
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct {
            ctor: ConstructorHead::Nil | ConstructorHead::Cons(_, _),
            ..
        }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Extension { .. } => Ok(()),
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
pub(super) fn lower_record_norm_pat(
    tc: &mut TypeChecker<'_>,
    fields: &[RecordPatField],
    col_ty: TypeId,
) -> OlangResult<NormPat> {
    let Some(canon_fields) = extract_record_fields_with_env(tc, fields, col_ty)? else {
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

/// Extracts canonical record fields from `col_ty`, falling back to resolving the first pattern
/// field in `tc.env` when `col_ty` is an unrefined skolem or type variable.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `fields` - Surface [`RecordPatField`] slice.
/// * `col_ty` - Column [`TypeId`].
///
/// # Returns
/// Optional ordered `(field_name, field_ty)` pairs.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn extract_record_fields_with_env(
    tc: &mut TypeChecker<'_>,
    fields: &[RecordPatField],
    col_ty: TypeId,
) -> OlangResult<Option<Vec<(String, TypeId)>>> {
    if let Some(found) = extract_record_fields(tc.arena, col_ty)? {
        return Ok(Some(found));
    }
    let Some(first_rf) = fields.first() else {
        return Ok(None);
    };
    let zspan = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let Ok(finfo) = tc.env.resolve_field(
        tc.arena,
        &first_rf.field,
        None,
        tc.source_map,
        zspan,
        tc.symbols,
    ) else {
        return Ok(None);
    };
    let Some(decl) = tc.arena.get_type_decl(finfo.owner_stamp).cloned() else {
        return Ok(None);
    };
    if let SemTypeKind::Record(dfields) = decl.kind {
        return Ok(Some(
            dfields.into_iter().map(|f| (f.name, f.field_ty)).collect(),
        ));
    }
    Ok(None)
}

/// Lowers a `#type_path` polymorphic-variant dispatch pattern into a balanced [`NormPat::Or`] tree.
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
pub(super) fn lower_type_dispatch_norm_pat(
    tc: &mut TypeChecker<'_>,
    qtype: &olang_syntax::ast::QualIdent<LowerIdent>,
    span: SourceSpan,
) -> OlangResult<NormPat> {
    let (stamp, _) = tc
        .env
        .resolve_type_stamp(tc.arena, qtype, tc.source_map, span, tc.symbols)?;
    let tags = crate::rows::expand_poly_type_dispatch(tc.arena, stamp, tc.source_map, span)?;
    let mut leaves = Vec::with_capacity(tags.len());
    for (tag, spec) in tags {
        let arity = usize::from(!matches!(spec, PolyTagSpec::Nullary));
        leaves.push(NormPat::Constructed(
            HeadToken::PolyTag { tag, arity },
            vec![NormPat::Wildcard; arity],
        ));
    }
    Ok(build_balanced_or(&leaves).unwrap_or(NormPat::Wildcard))
}

/// Folds a non-empty slice of [`NormPat`] alternatives into a balanced binary [`NormPat::Or`] tree.
///
/// # Arguments
/// * `pats` - Slice of disjunctive [`NormPat`]s.
///
/// # Returns
/// `Some(NormPat)` when `pats` is non-empty, else `None`.
pub(super) fn build_balanced_or(pats: &[NormPat]) -> Option<NormPat> {
    if let [single] = pats {
        return Some(single.clone());
    }
    if pats.is_empty() {
        return None;
    }
    let mid = pats.len().checked_div(2)?;
    let left = build_balanced_or(pats.get(..mid)?)?;
    let right = build_balanced_or(pats.get(mid..)?)?;
    Some(NormPat::Or(Box::new(left), Box::new(right)))
}

/// Converts a [`Constant`] into a normalized [`NormPat::Constructed`].
///
/// Normalizes integer literals numerically (`"42"`, `"0x2a"`, `"0X2A"`, `"0o52"`, `"0b101010"`,
/// `"42_"` all map to `IntRange { lo: 42, hi: 42, suffix }`) and characters to `CharRange`.
///
/// # Arguments
/// * `c` - Surface [`Constant`].
///
/// # Returns
/// Normalized [`NormPat`].
pub(super) fn constant_to_norm(c: &Constant) -> NormPat {
    match c {
        Constant::Unit => NormPat::Constructed(HeadToken::Unit, Vec::new()),
        Constant::Bool(BoolLit::False) => NormPat::Constructed(HeadToken::Bool(false), Vec::new()),
        Constant::Bool(BoolLit::True) => NormPat::Constructed(HeadToken::Bool(true), Vec::new()),
        Constant::Char(b) => {
            NormPat::Constructed(HeadToken::CharRange { lo: *b, hi: *b }, Vec::new())
        }
        Constant::Int(raw, suf) => {
            let suffix = IntSuffixKind::from_ast(*suf);
            parse_ocaml_int_literal(raw, *suf).map_or_else(
                || {
                    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
                    NormPat::Constructed(
                        HeadToken::Scalar(format!("int:{cleaned}{}", suffix.suffix_str())),
                        Vec::new(),
                    )
                },
                |val| {
                    NormPat::Constructed(
                        HeadToken::IntRange {
                            lo: val,
                            hi: val,
                            suffix,
                        },
                        Vec::new(),
                    )
                },
            )
        }
        Constant::Float(raw) => {
            let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
            NormPat::Constructed(HeadToken::Scalar(format!("float:{cleaned}")), Vec::new())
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

/// Converts an inclusive [`Pattern::Interval`] (`lo .. hi`) into a normalized [`NormPat`].
///
/// Inverted intervals (`'z'..'a'`, `10..0`) lower to [`NormPat::Empty`].
///
/// # Arguments
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
///
/// # Returns
/// Normalized [`NormPat`].
pub(super) fn interval_to_norm(lo: &Constant, hi: &Constant) -> NormPat {
    match (lo, hi) {
        (Constant::Char(a), Constant::Char(b)) => {
            if a <= b {
                NormPat::Constructed(HeadToken::CharRange { lo: *a, hi: *b }, Vec::new())
            } else {
                NormPat::Empty
            }
        }
        (Constant::Int(s_lo, suf_lo), Constant::Int(s_hi, suf_hi)) => {
            let suffix = IntSuffixKind::from_ast(*suf_lo);
            if let (Some(v_lo), Some(v_hi)) = (
                parse_ocaml_int_literal(s_lo, *suf_lo),
                parse_ocaml_int_literal(s_hi, *suf_hi),
            ) {
                if v_lo <= v_hi {
                    NormPat::Constructed(
                        HeadToken::IntRange {
                            lo: v_lo,
                            hi: v_hi,
                            suffix,
                        },
                        Vec::new(),
                    )
                } else {
                    NormPat::Empty
                }
            } else {
                NormPat::Constructed(HeadToken::Scalar(format!("{lo:?}..{hi:?}")), Vec::new())
            }
        }
        (
            Constant::Char(_)
            | Constant::Int(..)
            | Constant::Float(_)
            | Constant::String(_)
            | Constant::RawString { .. }
            | Constant::Bool(_)
            | Constant::Unit,
            _,
        ) => NormPat::Constructed(HeadToken::Scalar(format!("{lo:?}..{hi:?}")), Vec::new()),
    }
}

/// Strips an optional leading `-` or `+` sign from `cleaned`.
///
/// # Arguments
/// * `cleaned` - Underscore-free integer literal string.
///
/// # Returns
/// Pair `(is_negative, unsigned_slice)`.
pub(super) fn strip_int_sign(cleaned: &str) -> (bool, &str) {
    match cleaned.as_bytes().first().copied() {
        Some(b'-') => (true, cleaned.get(1..).unwrap_or("")),
        Some(b'+') => (false, cleaned.get(1..).unwrap_or("")),
        _ => (false, cleaned),
    }
}

/// Strips an optional OCaml radix prefix (`0x`/`0X`, `0o`/`0O`, `0b`/`0B`) from `unsigned_str`.
///
/// # Arguments
/// * `unsigned_str` - Unsigned integer literal slice.
///
/// # Returns
/// Pair `(radix, digits_slice)`.
pub(super) fn strip_int_radix(unsigned_str: &str) -> (u32, &str) {
    match unsigned_str.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16_u32, unsigned_str.get(2..).unwrap_or("")),
        [b'0', b'o' | b'O', ..] => (8_u32, unsigned_str.get(2..).unwrap_or("")),
        [b'0', b'b' | b'B', ..] => (2_u32, unsigned_str.get(2..).unwrap_or("")),
        _ => (10_u32, unsigned_str),
    }
}

/// Parses an OCaml decimal, hex, octal, or binary integer literal (with optional sign and `_`) into `i128`.
///
/// # Arguments
/// * `raw` - Surface integer literal text (excluding suffix character).
/// * `suffix` - [`IntSuffix`] governing 32/64-bit unsigned radix wrapping.
///
/// # Returns
/// `Some(value)` when `raw` fits in `i128`, or `None` on overflow.
pub(super) fn parse_ocaml_int_literal(raw: &str, suffix: IntSuffix) -> Option<i128> {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    let (is_neg, unsigned_str) = strip_int_sign(&cleaned);
    let (radix, digits) = strip_int_radix(unsigned_str);
    let mag = u128::from_str_radix(digits, radix).ok()?;
    if mag == 0 {
        return Some(0);
    }
    if radix != 10 && !is_neg {
        match suffix {
            IntSuffix::Int32 => {
                if let Ok(u32_val) = u32::try_from(mag) {
                    return Some(i128::from(i32::from_le_bytes(u32_val.to_le_bytes())));
                }
            }
            IntSuffix::Int64 => {
                if let Ok(u64_val) = u64::try_from(mag) {
                    return Some(i128::from(i64::from_le_bytes(u64_val.to_le_bytes())));
                }
            }
            IntSuffix::Int63 | IntSuffix::NativeInt => {}
        }
    }
    if is_neg {
        if mag == 170_141_183_460_469_231_731_687_303_715_884_105_728_u128 {
            Some(i128::MIN)
        } else {
            let pos = i128::try_from(mag).ok()?;
            0_i128.checked_sub(pos)
        }
    } else {
        i128::try_from(mag).ok()
    }
}

/// Reports whether `pat` matches every value of its column type unconditionally (`Wildcard` or universal `Or`).
///
/// # Arguments
/// * `pat` - [`NormPat`] cell.
///
/// # Returns
/// `true` if `pat` covers all values without constructor discrimination.
pub(super) fn pat_is_universal(pat: &NormPat) -> bool {
    match pat {
        NormPat::Wildcard => true,
        NormPat::Or(l, r) => pat_is_universal(l) || pat_is_universal(r),
        NormPat::Empty | NormPat::Constructed(_, _) => false,
    }
}

/// Reports whether `matrix` already contains at least one row whose columns are all universal (`Wildcard`).
///
/// # Arguments
/// * `matrix` - Pattern matrix.
///
/// # Returns
/// `true` if some row in `matrix` matches every tuple of column values.
pub(super) fn matrix_has_universal_row(matrix: &[Vec<NormPat>]) -> bool {
    matrix.iter().any(|row| row.iter().all(pat_is_universal))
}

/// Collects free [`TypeVarId`]s and [`SkolemId`]s reachable inside `ty` for correlated-GADT detection.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `vars` - Destination [`TypeVarId`] set.
/// * `skolems` - Destination [`SkolemId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn collect_free_vars_and_skolems(
    arena: &TypeArena,
    ty: TypeId,
    vars: &mut BTreeSet<TypeVarId>,
    skolems: &mut BTreeSet<SkolemId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)?.clone() {
        Ty::Var(v) => {
            vars.insert(v);
        }
        Ty::Skolem(sk) => {
            skolems.insert(sk.id);
        }
        Ty::Prim(_) => {}
        Ty::Tuple(slots) => {
            for (_, s) in slots {
                collect_free_vars_and_skolems(arena, s, vars, skolems, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_vars_and_skolems(arena, domain, vars, skolems, visited)?;
            collect_free_vars_and_skolems(arena, codomain, vars, skolems, visited)?;
        }
        Ty::ModArrow { codomain, .. } => {
            collect_free_vars_and_skolems(arena, codomain, vars, skolems, visited)?;
        }
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_vars_and_skolems(arena, a, vars, skolems, visited)?;
            }
        }
        Ty::Poly(sc) => {
            collect_free_vars_and_skolems(arena, sc.body, vars, skolems, visited)?;
        }
        Ty::PolyVariant(rid) => {
            for spec in arena.repr_poly_row(rid)?.1.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => {
                        collect_free_vars_and_skolems(arena, *p, vars, skolems, visited)?;
                    }
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_vars_and_skolems(arena, *p, vars, skolems, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            for entry in arena.repr_obj_row(oid)?.1.methods.values() {
                collect_free_vars_and_skolems(arena, entry.ty, vars, skolems, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, cty) in constraints {
                collect_free_vars_and_skolems(arena, cty, vars, skolems, visited)?;
            }
        }
    }
    Ok(())
}

/// Reports whether `head_ty` shares any free [`TypeVarId`] or [`SkolemId`] with `tail_tys`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `head_ty` - Column-0 [`TypeId`].
/// * `tail_tys` - Remaining column [`TypeId`]s.
///
/// # Returns
/// `Ok(true)` if refining `head_ty` via GADT equations could constrain `tail_tys`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn shares_vars_or_skolems_with_tail(
    arena: &TypeArena,
    head_ty: TypeId,
    tail_tys: &[TypeId],
) -> OlangResult<bool> {
    if tail_tys.is_empty() {
        return Ok(false);
    }
    let mut head_vars = BTreeSet::new();
    let mut head_skolems = BTreeSet::new();
    collect_free_vars_and_skolems(
        arena,
        head_ty,
        &mut head_vars,
        &mut head_skolems,
        &mut BTreeSet::new(),
    )?;
    if head_vars.is_empty() && head_skolems.is_empty() {
        return Ok(false);
    }
    let mut tail_vars = BTreeSet::new();
    let mut tail_skolems = BTreeSet::new();
    let mut tail_visited = BTreeSet::new();
    for &t in tail_tys {
        collect_free_vars_and_skolems(
            arena,
            t,
            &mut tail_vars,
            &mut tail_skolems,
            &mut tail_visited,
        )?;
    }
    Ok(!head_vars.is_disjoint(&tail_vars) || !head_skolems.is_disjoint(&tail_skolems))
}

/// Maranget `U(P, q)` predicate testing whether pattern vector `q` matches at least one inhabited
/// value uncovered by `matrix` under active GADT equations.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`] (for correlated GADT equation propagation and pruning).
/// * `matrix` - Prior unguarded pattern rows.
/// * `q` - Candidate pattern vector.
/// * `col_tys` - Column [`TypeId`]s.
/// * `depth` - Recursion depth bound (`<= 64`).
///
/// # Returns
/// `Ok(true)` if `q` is useful relative to `matrix`.
///
/// # Errors
/// Returns [`olang_error::OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn is_useful(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q: &[NormPat],
    col_tys: &[TypeId],
    depth: u8,
) -> OlangResult<bool> {
    if depth > MAX_MARANGET_DEPTH || matrix_has_universal_row(matrix) {
        return Ok(false);
    }
    let Some((q_head, q_tail)) = q.split_first() else {
        return Ok(matrix.is_empty());
    };
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let head_ty = col_tys.first().copied().unwrap_or(unit_ty);
    let tail_tys = col_tys.get(1..).unwrap_or(&[]);

    match q_head {
        NormPat::Empty => Ok(false),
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
        NormPat::Constructed(tok, sub_args) => is_useful_constructed(
            arena,
            matrix,
            (tok, sub_args, q_tail),
            (head_ty, tail_tys),
            depth,
        ),
        NormPat::Wildcard => is_useful_wildcard(arena, matrix, q_tail, (head_ty, tail_tys), depth),
    }
}

/// Evaluates `U(P, (c(r_1..r_a) :: q_tail))` with interval splitting and GADT equation rollback.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `matrix` - Prior pattern matrix.
/// * `q_parts` - `(tok, sub_args, q_tail)`.
/// * `tys` - `(head_ty, tail_tys)`.
/// * `depth` - Current recursion depth.
///
/// # Returns
/// `Ok(true)` if at least one elementary specialization of `tok` is useful.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
pub(super) fn is_useful_constructed(
    arena: &mut TypeArena,
    matrix: &[Vec<NormPat>],
    q_parts: (&HeadToken, &[NormPat], &[NormPat]),
    tys: (TypeId, &[TypeId]),
    depth: u8,
) -> OlangResult<bool> {
    let (tok, sub_args, q_tail) = q_parts;
    let (head_ty, tail_tys) = tys;

    if let HeadToken::CharRange { lo, hi } = tok {
        for (seg_lo, seg_hi) in split_char_interval(*lo, *hi, matrix) {
            let part = HeadToken::CharRange {
                lo: seg_lo,
                hi: seg_hi,
            };
            let spec_m = specialize_matrix(matrix, &part);
            if is_useful(arena, &spec_m, q_tail, tail_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let HeadToken::IntRange { lo, hi, suffix } = tok {
        for part in split_int_interval(*lo, *hi, *suffix, matrix) {
            let spec_m = specialize_matrix(matrix, &part);
            if is_useful(arena, &spec_m, q_tail, tail_tys, depth.saturating_add(1))? {
                return Ok(true);
            }
        }
        return Ok(false);
    }

    let snap = arena.snapshot();
    let res = match specialize_column_types(arena, head_ty, tok)? {
        SpecializedColumn::Uninhabited => Ok(false),
        SpecializedColumn::Inhabited(sub_tys) => {
            let mut next_tys = sub_tys;
            next_tys.extend_from_slice(tail_tys);
            let spec_m = specialize_matrix(matrix, tok);
            let mut spec_q = sub_args.to_vec();
            spec_q.extend_from_slice(q_tail);
            is_useful(arena, &spec_m, &spec_q, &next_tys, depth.saturating_add(1))
        }
    };
    arena.rollback(snap);
    res
}
