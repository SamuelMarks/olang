// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Polymorphic variant 31-bit hash registry, `[>`/`[<`/`&` row unification, and `< .. >` object rows.
//!
//! Enforces OCaml 5.5.2 polymorphic variant hash non-collision (`PolyVariantTagHash`), closed/open
//! row bounds, conjunctive payload intersections, `#type` dispatch expansion, and structural
//! `< m : t; .. >` object row unification.

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{ClosedFlag, PolyVariantKind, PresenceFlag, PrivateFlag},
    source_map::SourceMap,
};
use olang_types::{ocaml_abi::PolyVariantTagHash, paths::NonEmptyText, span::SourceSpan};

use crate::{
    types::{
        ObjMethodEntry, ObjRowId, ObjRowState, PolyRowId, PolyRowState, PolyTagSpec, SemTypeKind,
        Ty, TypeArena, TypeId,
    },
    unify::{UnifyCtx, unify_inner},
};

/// Registry detecting 31-bit polymorphic variant tag hash collisions (`acc = acc * 223 + byte`).
#[derive(Clone, Debug, Default)]
pub struct PolyTagHashTable {
    /// Mapping from 31-bit hash (`raw_u31`) to the first seen tag identifier.
    seen: BTreeMap<u32, String>,
}

impl PolyTagHashTable {
    /// Creates an empty [`PolyTagHashTable`].
    ///
    /// # Returns
    /// Fresh [`PolyTagHashTable`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seen: BTreeMap::new(),
        }
    }

    /// Computes the 31-bit hash of `tag` and checks against any previously registered distinct tag.
    ///
    /// # Arguments
    /// * `tag` - Polymorphic variant tag name without leading `` ` ``.
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - [`SourceSpan`] of the tag occurrence.
    ///
    /// # Returns
    /// Verified [`PolyVariantTagHash`].
    ///
    /// # Errors
    /// Returns [`OlangError::TypeMismatch`] if two distinct tag names collide on the same 31-bit hash.
    pub fn register_tag(
        &mut self,
        tag: &str,
        source_map: &SourceMap,
        span: SourceSpan,
    ) -> OlangResult<PolyVariantTagHash> {
        let non_empty = NonEmptyText::new(tag)?;
        let hash = PolyVariantTagHash::from_tag_name(&non_empty);
        let raw_hash = hash.raw_u31();
        if let Some(prev) = self.seen.get(&raw_hash)
            && prev != tag
        {
            let loc = source_map.resolve_offset(span.start());
            return Err(OlangError::TypeMismatch {
                file: loc.file,
                line: loc.line.get(),
                column: loc.column.get(),
                expected_ty: format!("`{prev}"),
                actual_ty: format!("`{tag}"),
                detail: format!(
                    "polymorphic variant tags `{prev} and `{tag} have the same 31-bit hash {raw_hash}"
                ),
            });
        }
        self.seen.insert(raw_hash, tag.to_owned());
        Ok(hash)
    }
}

/// Unifies two polymorphic variant rows `ra` (`actual_ty`) and `rb` (`expected_ty`).
///
/// Enforces:
/// * Closed/Exact upper bounds (``does not allow tag(s) `Tag`` when a tag is missing from the upper bound).
/// * Required `>` lower bounds in ``[< ... > `Tag ]`` rows.
/// * Payload unification across matching tags (including conjunctive `&` overloading!).
/// * Row linking so open `[>` and closed `[<` rows share refined tag sets.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual_ty` - Enclosing actual [`TypeId`].
/// * `expected_ty` - Enclosing expected [`TypeId`].
/// * `ra` - Left [`PolyRowId`].
/// * `rb` - Right [`PolyRowId`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if upper/lower row bounds or tag payloads conflict.
pub(crate) fn unify_poly_rows(
    arena: &mut TypeArena,
    actual_ty: TypeId,
    expected_ty: TypeId,
    ra: PolyRowId,
    rb: PolyRowId,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let (ca, row_a) = arena.repr_poly_row(ra)?;
    let (cb, row_b) = arena.repr_poly_row(rb)?;
    if ca == cb {
        return Ok(());
    }
    let row_a = row_a.clone();
    let row_b = row_b.clone();

    check_poly_upper_bounds(arena, actual_ty, expected_ty, &row_a, &row_b, ctx)?;
    check_poly_upper_bounds(arena, actual_ty, expected_ty, &row_b, &row_a, ctx)?;

    let merged_kind = merge_poly_kinds(row_a.kind, row_b.kind);
    let mut merged_tags: BTreeMap<String, PolyTagSpec> = BTreeMap::new();
    for (tag, sa) in &row_a.tags {
        if let Some(sb) = row_b.tags.get(tag) {
            let spec = unify_poly_tag_specs(
                arena,
                actual_ty,
                expected_ty,
                tag,
                sa.clone(),
                sb.clone(),
                ctx,
            )?;
            merged_tags.insert(tag.clone(), spec);
        } else if row_b.kind == PolyVariantKind::Open {
            merged_tags.insert(tag.clone(), sa.clone());
        }
    }
    for (tag, sb) in &row_b.tags {
        if !row_a.tags.contains_key(tag) && row_a.kind == PolyVariantKind::Open {
            merged_tags.insert(tag.clone(), sb.clone());
        }
    }

    let mut merged_gt = row_a.gt_tags.clone();
    merged_gt.extend(row_b.gt_tags.iter().cloned());
    if row_a.kind == PolyVariantKind::Open && row_b.kind == PolyVariantKind::Closed {
        merged_gt.extend(row_a.tags.keys().cloned());
    }
    if row_b.kind == PolyVariantKind::Open && row_a.kind == PolyVariantKind::Closed {
        merged_gt.extend(row_b.tags.keys().cloned());
    }

    if matches!(
        merged_kind,
        PolyVariantKind::Exact | PolyVariantKind::Closed
    ) {
        for req in &merged_gt {
            if !merged_tags.contains_key(req) {
                return Err(ctx.site.mismatch(
                    arena,
                    actual_ty,
                    expected_ty,
                    format!("row is missing required tag `{req}"),
                ));
            }
        }
    }

    verify_row_tag_hashes(merged_tags.keys().chain(merged_gt.iter()), ctx)?;

    let merged_level = row_a.level.min(row_b.level);
    let (fresh_id, _) = arena.alloc_poly_row(PolyRowState {
        kind: merged_kind,
        tags: merged_tags,
        gt_tags: merged_gt,
        row_tail: None,
        link: None,
        level: merged_level,
    });
    let merged_tail = arena.repr_poly_row(fresh_id)?.1.row_tail;
    arena.set_poly_row(
        ca,
        PolyRowState {
            link: Some(fresh_id),
            ..row_a.clone()
        },
    )?;
    arena.set_poly_row(
        cb,
        PolyRowState {
            link: Some(fresh_id),
            ..row_b.clone()
        },
    )?;
    reconcile_row_tails(arena, row_a.row_tail, row_b.row_tail, merged_tail, ctx)
}

/// Checks that no two distinct tags in `tags` collide on the same 31-bit OCaml polymorphic-variant hash.
///
/// # Arguments
/// * `tags` - Iterator of tag names in the unified row.
/// * `ctx` - Active [`UnifyCtx`] providing diagnostic location.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if two distinct tags share the same 31-bit hash.
fn verify_row_tag_hashes<'a>(
    tags: impl IntoIterator<Item = &'a String>,
    ctx: &UnifyCtx<'_>,
) -> OlangResult<()> {
    let mut seen: BTreeMap<u32, &'a str> = BTreeMap::new();
    for tag in tags {
        if let Ok(non_empty) = NonEmptyText::new(tag.as_str()) {
            let raw_hash = PolyVariantTagHash::from_tag_name(&non_empty).raw_u31();
            if let Some(&prev) = seen.get(&raw_hash)
                && prev != tag.as_str()
            {
                return Err(OlangError::TypeMismatch {
                    file: ctx.site.file.clone(),
                    line: ctx.site.line,
                    column: ctx.site.column,
                    expected_ty: format!("`{prev}"),
                    actual_ty: format!("`{tag}"),
                    detail: format!(
                        "polymorphic variant tags `{prev} and `{tag} have the same 31-bit hash {raw_hash}"
                    ),
                });
            }
            seen.insert(raw_hash, tag.as_str());
        }
    }
    Ok(())
}

/// Reconciles `row_tail` unification variables of two unified rows against `merged_tail`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `tail_a` - Optional `row_tail` from the left row.
/// * `tail_b` - Optional `row_tail` from the right row.
/// * `merged_tail` - Optional `row_tail` of the merged row (`None` when closed/exact).
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError`] if unifying open tail variables fails.
fn reconcile_row_tails(
    arena: &mut TypeArena,
    tail_a: Option<TypeId>,
    tail_b: Option<TypeId>,
    merged_tail: Option<TypeId>,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let target = merged_tail.unwrap_or_else(|| arena.alloc(Ty::Prim(crate::types::PrimTy::Unit)));
    for cand in [tail_a, tail_b].into_iter().flatten() {
        let croot = arena.repr(cand)?;
        if matches!(arena.get(croot)?, Ty::Var(_)) {
            let _ = unify_inner(arena, croot, target, ctx);
        }
    }
    Ok(())
}

/// Checks that required/present tags in `src` do not violate closed/exact upper bounds of `bound`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `actual_ty` - Actual [`TypeId`].
/// * `expected_ty` - Expected [`TypeId`].
/// * `src` - Row supplying tags.
/// * `bound` - Potentially upper-bounded row (`Exact` or `Closed`).
/// * `ctx` - [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] with ``does not allow tag(s) `Tag`` on violation.
fn check_poly_upper_bounds(
    arena: &TypeArena,
    actual_ty: TypeId,
    expected_ty: TypeId,
    src: &PolyRowState,
    bound: &PolyRowState,
    ctx: &UnifyCtx<'_>,
) -> OlangResult<()> {
    let bound_has_ceiling = matches!(bound.kind, PolyVariantKind::Exact | PolyVariantKind::Closed);
    if !bound_has_ceiling {
        return Ok(());
    }
    let src_requires_tags = matches!(src.kind, PolyVariantKind::Exact | PolyVariantKind::Open);
    if src_requires_tags {
        for tag in src.tags.keys() {
            if !bound.tags.contains_key(tag) {
                return Err(ctx.site.mismatch(
                    arena,
                    actual_ty,
                    expected_ty,
                    format!("target row does not allow tag(s) `{tag}"),
                ));
            }
        }
    }
    for req_tag in &src.gt_tags {
        if !bound.tags.contains_key(req_tag) {
            return Err(ctx.site.mismatch(
                arena,
                actual_ty,
                expected_ty,
                format!("target row does not allow tag(s) `{req_tag}"),
            ));
        }
    }
    Ok(())
}

/// Combines two [`PolyVariantKind`] bounds (`Exact` > `Closed` > `Open`).
///
/// # Arguments
/// * `ka` - First [`PolyVariantKind`].
/// * `kb` - Second [`PolyVariantKind`].
///
/// # Returns
/// Tightest [`PolyVariantKind`].
#[must_use]
const fn merge_poly_kinds(ka: PolyVariantKind, kb: PolyVariantKind) -> PolyVariantKind {
    match (ka, kb) {
        (PolyVariantKind::Exact, _) | (_, PolyVariantKind::Exact) => PolyVariantKind::Exact,
        (PolyVariantKind::Closed, _) | (_, PolyVariantKind::Closed) => PolyVariantKind::Closed,
        (PolyVariantKind::Open, PolyVariantKind::Open) => PolyVariantKind::Open,
    }
}

/// Unifies two [`PolyTagSpec`] payload descriptors for the same backtick `tag`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual_ty` - Enclosing actual [`TypeId`].
/// * `expected_ty` - Enclosing expected [`TypeId`].
/// * `tag` - Tag name.
/// * `sa` - Left [`PolyTagSpec`].
/// * `sb` - Right [`PolyTagSpec`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Returns
/// Unified [`PolyTagSpec`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if nullary vs payload arities or payload types conflict.
fn unify_poly_tag_specs(
    arena: &mut TypeArena,
    actual_ty: TypeId,
    expected_ty: TypeId,
    tag: &str,
    sa: PolyTagSpec,
    sb: PolyTagSpec,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<PolyTagSpec> {
    match (sa, sb) {
        (PolyTagSpec::Single(pa), PolyTagSpec::Single(pb)) => {
            unify_inner(arena, pa, pb, ctx)?;
            Ok(PolyTagSpec::Single(pa))
        }
        (
            PolyTagSpec::Nullary
            | PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Present,
                ..
            },
            PolyTagSpec::Nullary,
        )
        | (
            PolyTagSpec::Nullary,
            PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Present,
                ..
            },
        ) => Ok(PolyTagSpec::Nullary),
        (PolyTagSpec::Single(p), PolyTagSpec::Conjunctive { payloads, .. })
        | (PolyTagSpec::Conjunctive { payloads, .. }, PolyTagSpec::Single(p)) => {
            if payloads.is_empty() {
                return Err(ctx.site.mismatch(
                    arena,
                    actual_ty,
                    expected_ty,
                    format!("tag `{tag} payload does not match empty conjunctive specification"),
                ));
            }
            for candidate in &payloads {
                unify_inner(arena, p, *candidate, ctx)?;
            }
            Ok(PolyTagSpec::Single(p))
        }
        (
            PolyTagSpec::Conjunctive {
                empty_present: ea,
                payloads: mut pa,
            },
            PolyTagSpec::Conjunctive {
                empty_present: eb,
                payloads: pb,
            },
        ) => {
            let empty_present = if ea == PresenceFlag::Present && eb == PresenceFlag::Present {
                PresenceFlag::Present
            } else {
                PresenceFlag::Absent
            };
            pa.extend(pb);
            Ok(PolyTagSpec::Conjunctive {
                empty_present,
                payloads: pa,
            })
        }
        _ => Err(ctx.site.mismatch(
            arena,
            actual_ty,
            expected_ty,
            format!("arity mismatch on polymorphic variant tag `{tag}"),
        )),
    }
}

/// Expands a `#type_abbrev` dispatch pattern by extracting the closed polymorphic variant tags of `stamp`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `stamp` - Resolved type constructor [`olang_types::compiler::StampId`].
/// * `source_map` - [`SourceMap`] for diagnostics.
/// * `span` - Pattern [`SourceSpan`].
///
/// # Returns
/// Map of `(tag_name -> PolyTagSpec)` belonging to `#type_abbrev`.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if `stamp` is not an exact polymorphic variant abbreviation.
pub fn expand_poly_type_dispatch(
    arena: &TypeArena,
    stamp: olang_types::compiler::StampId,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<BTreeMap<String, PolyTagSpec>> {
    if let Some(decl) = arena.get_type_decl(stamp) {
        let alias_ty = match &decl.kind {
            SemTypeKind::Alias(t) => Some(*t),
            SemTypeKind::Abstract
            | SemTypeKind::Variant(_)
            | SemTypeKind::Record(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => decl.manifest,
        };
        if let Some(man_ty) = alias_ty {
            let root = arena.repr(man_ty)?;
            if let Ty::PolyVariant(row_id) = arena.get(root)? {
                let (_, row) = arena.repr_poly_row(*row_id)?;
                if row.kind == PolyVariantKind::Exact {
                    return Ok(row.tags.clone());
                }
            }
        }
    }
    let loc = source_map.resolve_offset(span.start());
    Err(OlangError::PatternCheck {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        reason: String::from("#type pattern requires a closed polymorphic variant type alias"),
    })
}

/// Unifies two structural `< m : t; .. >` object rows `oa` and `ob`.
///
/// Reports `"object type has no method <m>"` when a closed object row lacks a required method!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `actual_ty` - Enclosing actual [`TypeId`].
/// * `expected_ty` - Enclosing expected [`TypeId`].
/// * `oa` - Left [`ObjRowId`].
/// * `ob` - Right [`ObjRowId`].
/// * `ctx` - Mutable [`UnifyCtx`].
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if a closed object lacks a required method or method types conflict.
pub(crate) fn unify_obj_rows(
    arena: &mut TypeArena,
    actual_ty: TypeId,
    expected_ty: TypeId,
    oa: ObjRowId,
    ob: ObjRowId,
    ctx: &mut UnifyCtx<'_>,
) -> OlangResult<()> {
    let (ca, row_a) = arena.repr_obj_row(oa)?;
    let (cb, row_b) = arena.repr_obj_row(ob)?;
    if ca == cb {
        return Ok(());
    }
    let row_a = row_a.clone();
    let row_b = row_b.clone();

    if row_a.open_flag == ClosedFlag::Closed {
        for (mname, mentry) in &row_b.methods {
            if mentry.visibility == PrivateFlag::Public
                && !row_a
                    .methods
                    .get(mname)
                    .is_some_and(|e| e.visibility == PrivateFlag::Public)
            {
                return Err(ctx.site.mismatch(
                    arena,
                    actual_ty,
                    expected_ty,
                    format!("object type has no method {mname}"),
                ));
            }
        }
    }
    if row_b.open_flag == ClosedFlag::Closed {
        for (mname, mentry) in &row_a.methods {
            if mentry.visibility == PrivateFlag::Public
                && !row_b
                    .methods
                    .get(mname)
                    .is_some_and(|e| e.visibility == PrivateFlag::Public)
            {
                return Err(ctx.site.mismatch(
                    arena,
                    actual_ty,
                    expected_ty,
                    format!("target object type has no method {mname}"),
                ));
            }
        }
    }

    let mut merged: BTreeMap<String, ObjMethodEntry> = row_a.methods.clone();
    for (mname, entry_b) in &row_b.methods {
        if let Some(entry_a) = merged.get(mname).cloned() {
            unify_inner(arena, entry_a.ty, entry_b.ty, ctx)?;
            let vis = if entry_a.visibility == PrivateFlag::Public
                && entry_b.visibility == PrivateFlag::Public
            {
                PrivateFlag::Public
            } else {
                PrivateFlag::Private
            };
            merged.insert(
                mname.clone(),
                ObjMethodEntry {
                    ty: entry_a.ty,
                    visibility: vis,
                },
            );
        } else {
            merged.insert(mname.clone(), entry_b.clone());
        }
    }

    let merged_open =
        if row_a.open_flag == ClosedFlag::Closed || row_b.open_flag == ClosedFlag::Closed {
            ClosedFlag::Closed
        } else {
            ClosedFlag::Open
        };
    let merged_level = row_a.level.min(row_b.level);
    let (fresh_id, _) = arena.alloc_obj_row(ObjRowState {
        methods: merged,
        open_flag: merged_open,
        row_tail: None,
        link: None,
        level: merged_level,
    });
    let merged_tail = arena.repr_obj_row(fresh_id)?.1.row_tail;
    arena.set_obj_row(
        ca,
        ObjRowState {
            link: Some(fresh_id),
            ..row_a.clone()
        },
    )?;
    arena.set_obj_row(
        cb,
        ObjRowState {
            link: Some(fresh_id),
            ..row_b.clone()
        },
    )?;
    reconcile_row_tails(arena, row_a.row_tail, row_b.row_tail, merged_tail, ctx)
}
