// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Tuples, ADTs, polymorphic variants, records, projections, arrays, and Bigarray `.{}` indexing.

use crate::expr_lower::lower_expr;
use crate::module_object_lower::resolve_mod_path_val;
use crate::{CtorDesc, CtorFlavor, LowerCtx, compute_tag_hash_i64};
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::ArrayKind;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::IndexBracket;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::RecordExprField;
use olang_types::compiler::ArrayStorageKind;
use olang_types::compiler::BoundsCheckMode;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use std::collections::BTreeMap;

/// Lowers a tuple expression `(e1, ..., en)` in OCaml right-to-left evaluation order.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `items` - Optional-label `(Option<LabelIdent>, ExprId)` tuple elements.
///
/// # Returns
/// Constructed `!hloml.val` tuple [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-expression lowering failure.
pub(super) fn lower_tuple_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    items: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
) -> OlangResult<SsaVal> {
    let mut vals = Vec::with_capacity(items.len());
    for (_, item_id) in items.iter().rev() {
        vals.push(lower_expr(ctx, fb, *item_id)?);
    }
    vals.reverse();
    Ok(fb.hloml().construct_tuple(&vals))
}

/// Lowers a polymorphic variant constructor expression `` `Tag `` or `` `Tag payload ``.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag` - Backtick constructor tag name without leading `` ` ``.
/// * `arg` - Optional payload [`ExprId`].
///
/// # Returns
/// Constructed `!hloml.val` polymorphic variant [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on payload lowering failure.
pub(super) fn lower_poly_variant_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    tag: &str,
    arg: Option<ExprId>,
) -> OlangResult<SsaVal> {
    let payload = match arg {
        Some(aid) => Some(lower_expr(ctx, fb, aid)?),
        None => None,
    };
    let h = fb.hloml().const_int(compute_tag_hash_i64(tag));
    Ok(fb.hloml().poly_var_make(h, payload))
}

/// Lowers ADT, list `[]`/`::`, `[@@unboxed]`, exception, and effect constructor applications.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Enclosing [`ExprId`] for type-directed constructor resolution.
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// Constructed [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_construct_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    match ctor {
        ConstructorHead::Nil => {
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &[]))
        }
        ConstructorHead::Cons(hd_id, tl_id) => {
            let hd = lower_expr(ctx, fb, *hd_id)?;
            let tl = lower_expr(ctx, fb, *tl_id)?;
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &[hd, tl]))
        }
        ConstructorHead::Named(qual) => {
            let cname = qual.name.as_str();
            let dyn_exn = resolve_dynamic_exn_stamp(ctx, fb, qual.module_path.as_ref(), cname);
            let sem_ty = ctx.typed.expr_types.get(&expr_id).copied();
            let desc = ctx.resolve_ctor_for_sem_ty(sem_ty, qual.module_path.as_ref(), cname);
            let payload_vals = collect_ctor_arg_vals(ctx, fb, arg, desc.as_ref())?;
            if let Some(st_val) = dyn_exn {
                let v_ty = MlirType::Hloml(HlomlType::Val);
                let mut ops: Vec<SsaVal> = payload_vals
                    .into_iter()
                    .map(|v| fb.hloml().coerce_to(v, v_ty))
                    .collect();
                ops.push(fb.hloml().coerce_to(st_val, v_ty));
                return Ok(fb.emit_op1(
                    "hloml.make_exn",
                    &ops,
                    vec![
                        (String::from("exn"), MlirAttr::Str(cname.to_owned())),
                        (
                            String::from("dynamic_tag"),
                            MlirAttr::Flag(AttrFlag::Enabled),
                        ),
                    ],
                    MlirType::Hloml(HlomlType::Adt),
                ));
            }
            if let Some(d) = &desc {
                if let Some(&sole) = payload_vals.first()
                    && d.unboxed == UnboxedFlag::Unboxed
                {
                    return Ok(fb.hloml().coerce_to(sole, expected_ty));
                }
                return match d.flavor {
                    CtorFlavor::Effect => Ok(fb.hloml().effect_new(cname, &payload_vals)),
                    CtorFlavor::Exn => Ok(fb.hloml().make_exn(cname, &payload_vals)),
                    CtorFlavor::Adt => {
                        let tag = fb.hloml().const_int(d.runtime_tag);
                        Ok(fb.hloml().construct_adt(tag, &payload_vals))
                    }
                };
            }
            let tag = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(tag, &payload_vals))
        }
    }
}

/// Resolves a dynamic generative exception stamp for local/functor `exception` constructors if active.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_path` - Optional qualifying [`ModPath`].
/// * `cname` - Exception constructor name.
///
/// # Returns
/// `Some(stamp_ssa)` when `cname` refers to a dynamically generated exception.
pub(crate) fn resolve_dynamic_exn_stamp(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_path: Option<&ModPath>,
    cname: &str,
) -> Option<SsaVal> {
    if let Some(mp) = mod_path {
        let mdesc = resolve_mod_path_val(ctx, fb, mp)?;
        let pos = mdesc.slot_names.iter().position(|s| s == cname)?;
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        return Some(
            fb.hloml()
                .unpack_module(mdesc.ssa, idx, MlirType::Hloml(HlomlType::Int)),
        );
    }
    ctx.val_env.get(&format!("$exn_stamp${cname}")).copied()
}

/// Evaluates constructor payload arguments (flattening inline records and multi-arg tuples).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - Optional payload [`ExprId`].
/// * `desc` - Optional [`CtorDesc`].
///
/// # Returns
/// Evaluated payload [`SsaVal`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn collect_ctor_arg_vals(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arg: Option<ExprId>,
    desc: Option<&CtorDesc>,
) -> OlangResult<Vec<SsaVal>> {
    let Some(aid) = arg else {
        return Ok(Vec::new());
    };
    let arg_kind = ctx.ast.get(aid)?.kind.clone();
    if let Some(d) = desc
        && !d.inline_fields.is_empty()
        && let Expr::Record { fields, .. } = &arg_kind
    {
        return evaluate_ordered_record_fields(ctx, fb, &d.inline_fields, fields);
    }
    let multi_arity = desc.is_none_or(|d| d.arity > 1);
    if multi_arity
        && let Expr::Tuple(items) = &arg_kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        let mut vals = Vec::with_capacity(items.len());
        for (_, sub_id) in items.iter().rev() {
            vals.push(lower_expr(ctx, fb, *sub_id)?);
        }
        vals.reverse();
        return Ok(vals);
    }
    Ok(vec![lower_expr(ctx, fb, aid)?])
}

/// Evaluates record field initializers in right-to-left OCaml order, then permutes into canonical slot order.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `canonical_names` - Ordered slot names from the type declaration.
/// * `fields` - Surface [`RecordExprField`]s.
///
/// # Returns
/// Canonical slot-ordered [`SsaVal`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn evaluate_ordered_record_fields(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    canonical_names: &[String],
    fields: &[RecordExprField],
) -> OlangResult<Vec<SsaVal>> {
    let unit_fallback = fb.hloml().const_unit();
    let mut evaluated = BTreeMap::new();
    for rf in fields.iter().rev() {
        let fname = rf.field.name.as_str().to_owned();
        let val = match rf.value {
            Some(eid) => lower_expr(ctx, fb, eid)?,
            None => ctx.val_env.get(&fname).copied().unwrap_or(unit_fallback),
        };
        evaluated.insert(fname, val);
    }
    if canonical_names.is_empty() {
        return Ok(evaluated.into_values().collect());
    }
    let mut slots = Vec::with_capacity(canonical_names.len());
    for cname in canonical_names {
        let v = evaluated.get(cname).copied().unwrap_or(unit_fallback);
        slots.push(v);
    }
    Ok(slots)
}

/// Lowers `{ f = v }` record construction (with `[@@unboxed]` erasure) and `{ base with f = v }` updates.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_expr_id` - Enclosing record [`ExprId`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - Surface [`RecordExprField`] slice.
///
/// # Returns
/// Record (or erased `[@@unboxed]` scalar) [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_record_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_expr_id: ExprId,
    base: Option<ExprId>,
    fields: &[RecordExprField],
) -> OlangResult<SsaVal> {
    let first_desc = fields
        .first()
        .and_then(|rf| ctx.resolve_field_for_expr(rec_expr_id, rf.field.name.as_str()));
    let expected_rec_ty = ctx.expr_mlir_type(rec_expr_id);
    if let Some(base_id) = base {
        let base_val = lower_expr(ctx, fb, base_id)?;
        let unit_fallback = fb.hloml().const_unit();
        if first_desc
            .as_ref()
            .is_some_and(|d| d.unboxed == UnboxedFlag::Unboxed)
        {
            let rf_opt = fields.first();
            let val = match rf_opt.and_then(|rf| rf.value) {
                Some(eid) => lower_expr(ctx, fb, eid)?,
                None => rf_opt
                    .and_then(|rf| ctx.val_env.get(rf.field.name.as_str()).copied())
                    .unwrap_or(base_val),
            };
            return Ok(fb.hloml().coerce_to(val, expected_rec_ty));
        }
        if let Some(d) = first_desc.as_ref().filter(|d| d.is_flat_float) {
            let mut updates_map = BTreeMap::new();
            for rf in fields {
                let fname = rf.field.name.as_str();
                let slot = ctx
                    .resolve_field_for_expr(rec_expr_id, fname)
                    .map_or(0, |fd| fd.slot_index);
                let val = match rf.value {
                    Some(eid) => lower_expr(ctx, fb, eid)?,
                    None => ctx.val_env.get(fname).copied().unwrap_or(unit_fallback),
                };
                updates_map.insert(slot, val);
            }
            let base_fa = fb
                .hloml()
                .coerce_to(base_val, MlirType::Hloml(HlomlType::FloatArray));
            let mut all_slots = Vec::with_capacity(d.all_fields.len());
            for pos in 0..d.all_fields.len() {
                let slot_i64 = i64::try_from(pos).unwrap_or(0);
                let elem = if let Some(&upd) = updates_map.get(&slot_i64) {
                    upd
                } else {
                    let idx_v = fb.hloml().const_int(slot_i64);
                    fb.hloml()
                        .float_array_get(base_fa, idx_v, BoundsCheckMode::ProvablyInBounds)
                };
                all_slots.push(elem);
            }
            let new_fa = fb.hloml().construct_float_array(&all_slots);
            return Ok(fb
                .hloml()
                .coerce_to(new_fa, MlirType::Hloml(HlomlType::Record)));
        }
        let mut indices = Vec::with_capacity(fields.len());
        let mut updates = Vec::with_capacity(fields.len());
        for rf in fields {
            let fname = rf.field.name.as_str();
            let slot = ctx
                .resolve_field_for_expr(rec_expr_id, fname)
                .map_or(0, |d| d.slot_index);
            let val = match rf.value {
                Some(eid) => lower_expr(ctx, fb, eid)?,
                None => ctx.val_env.get(fname).copied().unwrap_or(unit_fallback),
            };
            indices.push(slot);
            updates.push(val);
        }
        return Ok(fb.hloml().record_with_update(base_val, &indices, &updates));
    }
    let canonical = first_desc
        .as_ref()
        .map_or_else(Vec::new, |d| d.all_fields.clone());
    let slot_vals = evaluate_ordered_record_fields(ctx, fb, &canonical, fields)?;
    if let Some(&sole) = slot_vals.first()
        && first_desc
            .as_ref()
            .is_some_and(|d| d.unboxed == UnboxedFlag::Unboxed)
    {
        return Ok(fb.hloml().coerce_to(sole, expected_rec_ty));
    }
    let rec_ssa = if first_desc.as_ref().is_some_and(|d| d.is_flat_float) {
        let fa = fb.hloml().construct_float_array(&slot_vals);
        fb.hloml().coerce_to(fa, MlirType::Hloml(HlomlType::Record))
    } else {
        fb.hloml().construct_record(&slot_vals)
    };
    let is_immortal_const = first_desc.as_ref().is_some_and(|d| !d.has_mutable_field)
        && fields
            .iter()
            .all(|rf| rf.value.is_some_and(|eid| is_closed_const_expr(ctx, eid)));
    if is_immortal_const {
        return Ok(fb.hloml().external_call(
            "caml_pin_immortal_const",
            AttrFlag::Disabled,
            &[rec_ssa],
            MlirType::Hloml(HlomlType::Record),
        ));
    }
    Ok(rec_ssa)
}

/// Checks whether `expr_id` is a closed, side-effect-free immutable constant expression matching
/// OCaml 5's `StructuredConst` static allocation criterion.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `true` iff `expr_id` evaluates purely to an immutable compile-time constant.
#[must_use]
pub fn is_closed_const_expr(ctx: &LowerCtx<'_>, expr_id: ExprId) -> bool {
    let Ok(node) = ctx.ast.get(expr_id) else {
        return false;
    };
    if matches!(&node.kind, Expr::Constant(_)) {
        true
    } else if let Expr::Tuple(items) = &node.kind {
        items.iter().all(|(_, id)| is_closed_const_expr(ctx, *id))
    } else if let Expr::PolyVariant { arg, .. } = &node.kind {
        arg.is_none_or(|id| is_closed_const_expr(ctx, id))
    } else if let Expr::Construct { ctor, arg } = &node.kind {
        match ctor {
            ConstructorHead::Nil => true,
            ConstructorHead::Cons(hd_id, tl_id) => {
                is_closed_const_expr(ctx, *hd_id) && is_closed_const_expr(ctx, *tl_id)
            }
            ConstructorHead::Named(qual) => {
                let is_adt = ctx
                    .ctors
                    .get(qual.name.as_str())
                    .is_none_or(|d| d.flavor == CtorFlavor::Adt);
                is_adt && arg.is_none_or(|id| is_closed_const_expr(ctx, id))
            }
        }
    } else if let Expr::Record { base: None, fields } = &node.kind {
        let immutable = fields.first().is_some_and(|rf| {
            ctx.resolve_field_for_expr(expr_id, rf.field.name.as_str())
                .is_some_and(|d| !d.has_mutable_field)
        });
        immutable
            && fields
                .iter()
                .all(|rf| rf.value.is_some_and(|eid| is_closed_const_expr(ctx, eid)))
    } else {
        false
    }
}

/// Lowers `base.field` projection (`atomic_loc_get` on 5.4 `[@atomic]` fields, pass-through on `[@@unboxed]`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Base record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
/// * `res_ty` - Projected [`MlirType`].
///
/// # Returns
/// Projected field [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_field_proj_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    if let Some(desc) = ctx.resolve_field_for_expr(base, field.as_str()) {
        if desc.unboxed == UnboxedFlag::Unboxed {
            return Ok(fb.hloml().coerce_to(rec_val, res_ty));
        }
        let idx = fb.hloml().const_int(desc.slot_index);
        if desc.is_flat_float {
            let fa = fb
                .hloml()
                .coerce_to(rec_val, MlirType::Hloml(HlomlType::FloatArray));
            let raw_f = fb
                .hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds);
            return Ok(fb.hloml().coerce_to(raw_f, res_ty));
        }
        if desc.atomic == AtomicFieldFlag::Atomic {
            let loc = fb.hloml().atomic_field_loc(rec_val, idx);
            return Ok(fb.hloml().atomic_loc_get(loc, res_ty));
        }
        return Ok(fb.hloml().project_field(rec_val, idx, res_ty));
    }
    let zero = fb.hloml().const_int(0);
    Ok(fb.hloml().project_field(rec_val, zero, res_ty))
}

/// Lowers `base.field <- value`, using `atomic_field_loc` + `atomic_loc_set` on 5.4 `[@atomic]` fields.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Base record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
/// * `value` - Assigned [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_field_set_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
    value: ExprId,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    let rhs_val = lower_expr(ctx, fb, value)?;
    let desc = ctx.resolve_field_for_expr(base, field.as_str());
    let idx = fb
        .hloml()
        .const_int(desc.as_ref().map_or(0, |d| d.slot_index));
    if desc.as_ref().is_some_and(|d| d.is_flat_float) {
        let fa = fb
            .hloml()
            .coerce_to(rec_val, MlirType::Hloml(HlomlType::FloatArray));
        return Ok(fb
            .hloml()
            .float_array_set(fa, idx, rhs_val, BoundsCheckMode::ProvablyInBounds));
    }
    if desc.is_some_and(|d| d.atomic == AtomicFieldFlag::Atomic) {
        let loc = fb.hloml().atomic_field_loc(rec_val, idx);
        return Ok(fb.hloml().atomic_loc_set(loc, rhs_val));
    }
    Ok(fb.hloml().mutate_field(rec_val, idx, rhs_val))
}

/// Lowers `a.(i)` / `s.[i]` / `ba.{i, j}` indexing and `<-` indexed assignments.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `bracket` - [`IndexBracket`] delimiter.
/// * `base` - Container [`ExprId`].
/// * `indices` - Index [`ExprId`] slice.
/// * `assign` - Optional assigned [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Element or `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_index_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bracket: IndexBracket,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let container = lower_expr(ctx, fb, base)?;
    let mut idx_vals = Vec::with_capacity(indices.len());
    for &iid in indices {
        idx_vals.push(lower_expr(ctx, fb, iid)?);
    }
    if bracket == IndexBracket::Paren
        && let [sole_idx] = idx_vals.as_slice()
    {
        let storage = ctx.typed.expr_array_storage_kind(base);
        if let Some(rhs_id) = assign {
            let rhs = lower_expr(ctx, fb, rhs_id)?;
            return Ok(match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_set(container, *sole_idx, rhs, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_set(container, *sole_idx, rhs),
            });
        }
        return Ok(match storage {
            ArrayStorageKind::UniformFloat64 => {
                fb.hloml()
                    .float_array_get(container, *sole_idx, BoundsCheckMode::Checked)
            }
            ArrayStorageKind::GenericValue => fb.hloml().array_get(container, *sole_idx, res_ty),
        });
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if bracket == IndexBracket::Brace {
        return lower_bigarray_brace_index(ctx, fb, container, &idx_vals, assign, res_ty);
    }
    let mut call_ops = Vec::with_capacity(idx_vals.len().saturating_add(2));
    call_ops.push(container);
    call_ops.extend(idx_vals);
    let prim = match (bracket, assign) {
        (IndexBracket::Bracket, None) => "caml_bytes_get",
        (IndexBracket::Bracket, Some(rhs_id)) => {
            call_ops.push(lower_expr(ctx, fb, rhs_id)?);
            "caml_bytes_set"
        }
        (_, None) => {
            let idx_arr = fb.hloml().construct_array(call_ops.get(1..).unwrap_or(&[]));
            call_ops.truncate(1);
            call_ops.push(idx_arr);
            "caml_ba_get_generic"
        }
        (_, Some(rhs_id)) => {
            let idx_arr = fb.hloml().construct_array(call_ops.get(1..).unwrap_or(&[]));
            call_ops.truncate(1);
            call_ops.push(idx_arr);
            call_ops.push(lower_expr(ctx, fb, rhs_id)?);
            "caml_ba_set_generic"
        }
    };
    Ok(fb
        .hloml()
        .external_call(prim, AttrFlag::Disabled, &call_ops, res_ty))
}

/// Lowers `ba.{i}`, `ba.{i, j}`, `ba.{i, j, k}`, and `> 3`-D `Bigarray` indexing and mutation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `container` - Lowered `Bigarray` [`SsaVal`].
/// * `idx_vals` - Lowered coordinate [`SsaVal`] slice.
/// * `assign` - Optional assigned RHS [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Element or `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn lower_bigarray_brace_index(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    container: SsaVal,
    idx_vals: &[SsaVal],
    assign: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut ops = Vec::with_capacity(idx_vals.len().saturating_add(2));
    ops.push(container);
    let prim = match (idx_vals.len(), assign) {
        (1, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_1"
        }
        (2, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_2"
        }
        (3, None) => {
            ops.extend_from_slice(idx_vals);
            "caml_ba_get_3"
        }
        (_, None) => {
            ops.push(fb.hloml().construct_array(idx_vals));
            "caml_ba_get_generic"
        }
        (1, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_1"
        }
        (2, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_2"
        }
        (3, Some(rhs)) => {
            ops.extend_from_slice(idx_vals);
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_3"
        }
        (_, Some(rhs)) => {
            ops.push(fb.hloml().construct_array(idx_vals));
            ops.push(lower_expr(ctx, fb, rhs)?);
            "caml_ba_set_generic"
        }
    };
    Ok(fb
        .hloml()
        .external_call(prim, AttrFlag::Disabled, &ops, res_ty))
}

/// Lowers `[| ... |]` and `[|: ... :|]` array, OCaml 5.4 `iarray`, and unboxed `floatarray` literals.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - Surface [`ArrayKind`].
/// * `elems` - Element [`ExprId`]s.
/// * `expected_ty` - Decorated [`MlirType`] (used for type-directed 5.4 `iarray` and `float_array` selection).
///
/// # Returns
/// Constructed array [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_array_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    kind: ArrayKind,
    elems: &[ExprId],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut vals = Vec::with_capacity(elems.len());
    for &eid in elems {
        vals.push(lower_expr(ctx, fb, eid)?);
    }
    if kind == ArrayKind::ImmutableIarray || expected_ty == MlirType::Hloml(HlomlType::Iarray) {
        return Ok(fb.hloml().construct_iarray(&vals));
    }
    if expected_ty == MlirType::Hloml(HlomlType::FloatArray) {
        return Ok(fb.hloml().construct_float_array(&vals));
    }
    Ok(fb.hloml().construct_array(&vals))
}
