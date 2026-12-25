// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Guarded arm materialization, single-pattern compilers, interval checks, and shared or-pattern joins.

use super::maranget_driver::compile_maranget_matrix;
use super::matrix_norm::{MarangetTreeAcc, MatrixRow};
use super::{
    PatBindings, ScrutineeSpec, collect_pattern_vars, emit_match_failure, install_bindings,
};
use crate::CtorDesc;
use crate::CtorFlavor;
use crate::LowerCtx;
use crate::compute_tag_hash_i64;
use crate::lower_constant;
use crate::lower_expr;
use crate::parse_ocaml_int_lit;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::Constant;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::RecordPatField;
use olang_types::compiler::BoundsCheckMode;
use olang_types::compiler::ExprId;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::PatId;
use olang_types::compiler::UpperIdent;
use olang_types::ocaml_abi::OcamlInt63;
use olang_types::span::SourceSpan;
use std::collections::BTreeSet;

/// Materializes a shared multi-predecessor RHS block with SSA block arguments for a single [`MatchArm`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arm_pat` - Arm pattern [`PatId`] used to collect bound variable names.
/// * `rhs_id` - Arm RHS [`ExprId`].
/// * `hits` - Multi-predecessor `(pred_blk, bindings)` hits reaching this arm.
/// * `join_target` - Pair `(join_blk, res_ty)` receiving the coerced RHS value.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern variable traversal or RHS lowering fails.
pub(super) fn materialize_multi_hit_arm_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arm_pat: PatId,
    rhs_id: ExprId,
    hits: &[(BlockId, PatBindings)],
    join_target: (BlockId, MlirType),
) -> OlangResult<()> {
    let (join_blk, res_ty) = join_target;
    let mut val_names_set = BTreeSet::new();
    let mut mod_names_set = BTreeSet::new();
    collect_pattern_vars(ctx.ast, arm_pat, &mut val_names_set)?;
    for (_, b) in hits {
        val_names_set.extend(b.vals.keys().cloned());
        mod_names_set.extend(b.mods.keys().cloned());
    }
    let val_names: Vec<String> = val_names_set.into_iter().collect();
    let mod_names: Vec<String> = mod_names_set.into_iter().collect();

    let mut param_tys = Vec::with_capacity(val_names.len().saturating_add(mod_names.len()));
    for name in &val_names {
        let mut common_ty: Option<MlirType> = None;
        let mut mixed = false;
        for (_, b) in hits {
            if let Some(sv) = b.vals.get(name) {
                match common_ty {
                    None => common_ty = Some(sv.ty),
                    Some(prev) if prev != sv.ty => mixed = true,
                    Some(_) => {}
                }
            } else {
                mixed = true;
            }
        }
        let chosen_ty = if mixed {
            MlirType::Hloml(HlomlType::Val)
        } else {
            common_ty.unwrap_or(MlirType::Hloml(HlomlType::Val))
        };
        param_tys.push(chosen_ty);
    }
    param_tys.extend(std::iter::repeat_n(
        MlirType::Hloml(HlomlType::Module),
        mod_names.len(),
    ));

    let (arm_rhs_blk, arm_params) = fb.create_block(&param_tys);
    for (pred_blk, binds) in hits {
        fb.switch_to_block(*pred_blk)?;
        let mut edge_args = Vec::with_capacity(param_tys.len());
        for (idx, name) in val_names.iter().enumerate() {
            let want_ty = param_tys
                .get(idx)
                .copied()
                .unwrap_or(MlirType::Hloml(HlomlType::Val));
            let raw_v = binds
                .vals
                .get(name)
                .copied()
                .unwrap_or_else(|| fb.hloml().const_unit());
            edge_args.push(fb.hloml().coerce_to(raw_v, want_ty));
        }
        for mname in &mod_names {
            let raw_m = binds
                .mods
                .get(mname)
                .copied()
                .unwrap_or_else(|| fb.hloml().const_unit());
            edge_args.push(
                fb.hloml()
                    .coerce_to(raw_m, MlirType::Hloml(HlomlType::Module)),
            );
        }
        fb.cf_br(arm_rhs_blk, &edge_args);
    }

    fb.switch_to_block(arm_rhs_blk)?;
    let mut joined_binds = PatBindings::default();
    let val_cnt = val_names.len();
    for (name, &p_ssa) in val_names.into_iter().zip(arm_params.iter()) {
        joined_binds.vals.insert(name, p_ssa);
    }
    for (mname, m_ssa) in mod_names
        .into_iter()
        .zip(arm_params.into_iter().skip(val_cnt))
    {
        joined_binds.mods.insert(mname, m_ssa);
    }
    let saved_vals = ctx.val_env.clone();
    let saved_mods = ctx.mod_env.clone();
    install_bindings(ctx, &joined_binds);
    let rhs_res = lower_expr(ctx, fb, rhs_id);
    ctx.val_env = saved_vals;
    ctx.mod_env = saved_mods;
    let v = rhs_res?;
    let coerced = fb.hloml().coerce_to(v, res_ty);
    fb.cf_br(join_blk, &[coerced]);
    Ok(())
}

/// Emits shared per-arm RHS blocks and optional `Match_failure` fallback block from `acc`, joining into `res_ty`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `val_arms` - Original value [`MatchArm`] slice.
/// * `acc` - Completed [`MarangetTreeAcc`].
/// * `res_ty` - Joined result [`MlirType`].
/// * `match_span` - Source [`SourceSpan`] for `Match_failure`.
/// * `fallback_ssa` - Fallback [`SsaVal`] used only if `join_args` were empty.
///
/// # Returns
/// Joined match result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any arm RHS fails to lower.
pub(super) fn materialize_maranget_arm_rhses(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    val_arms: &[MatchArm],
    acc: MarangetTreeAcc,
    res_ty: MlirType,
    match_span: SourceSpan,
    fallback_ssa: SsaVal,
) -> OlangResult<SsaVal> {
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    for (arm, hits) in val_arms.iter().zip(acc.arm_hits) {
        let MatchRhs::Expr(rhs_id) = arm.rhs else {
            continue;
        };
        if hits.is_empty() {
            continue;
        }
        if let [(sole_blk, sole_binds)] = hits.as_slice() {
            fb.switch_to_block(*sole_blk)?;
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            install_bindings(ctx, sole_binds);
            let rhs_res = lower_expr(ctx, fb, rhs_id);
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            let v = rhs_res?;
            let coerced = fb.hloml().coerce_to(v, res_ty);
            fb.cf_br(join_blk, &[coerced]);
            continue;
        }
        materialize_multi_hit_arm_rhs(ctx, fb, arm.pat, rhs_id, &hits, (join_blk, res_ty))?;
    }

    if !acc.fail_preds.is_empty() {
        let (fail_blk, _) = fb.create_block(&[]);
        for pred in acc.fail_preds {
            fb.switch_to_block(pred)?;
            fb.cf_br(fail_blk, &[]);
        }
        fb.switch_to_block(fail_blk)?;
        let fail_val = emit_match_failure(ctx, fb, match_span, res_ty);
        fb.cf_br(join_blk, &[fail_val]);
    }

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(fallback_ssa))
}

/// Compiles value arms into a Maranget column-selecting pattern-matrix decision tree.
///
/// Supports shared RHS blocks, `when`-guard backtracking, immediate-vs-block constructor
/// partitioning, and multi-way `hloml.switch_int` -> `llvm.switch` jump tables.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `val_arms` - Value [`MatchArm`]s.
/// * `res_ty` - Result [`MlirType`].
/// * `match_span` - Span for `Match_failure`.
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern/RHS lowering fails.
pub fn compile_value_arms(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    val_arms: &[MatchArm],
    res_ty: MlirType,
    match_span: SourceSpan,
) -> OlangResult<SsaVal> {
    let mut initial_rows = Vec::with_capacity(val_arms.len());
    for (arm_idx, arm) in val_arms.iter().enumerate() {
        if matches!(arm.rhs, MatchRhs::Expr(_)) {
            initial_rows.push(MatrixRow {
                arm_idx,
                guard: arm.guard,
                cells: vec![Some(arm.pat)],
                bindings: PatBindings::default(),
            });
        }
    }
    let mut acc = MarangetTreeAcc {
        arm_hits: vec![Vec::new(); val_arms.len()],
        fail_preds: Vec::new(),
    };
    compile_maranget_matrix(ctx, fb, &mut acc, initial_rows, vec![scrut])?;
    materialize_maranget_arm_rhses(ctx, fb, val_arms, acc, res_ty, match_span, scrut.val)
}

/// Evaluates an arm's optional `when` guard (backtracking to `targets.0` on `false`) and lowers `rhs_id` into `targets.1`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `guard` - Optional `when` guard [`ExprId`].
/// * `rhs_id` - Matched RHS [`ExprId`].
/// * `bindings` - [`PatBindings`] accumulated by the arm pattern.
/// * `targets` - `(fail_blk, join_blk)` [`BlockId`] pair.
/// * `res_ty` - Result [`MlirType`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on guard or RHS lowering failure.
pub(super) fn emit_guarded_arm_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    guard: Option<ExprId>,
    rhs_id: ExprId,
    bindings: &PatBindings,
    targets: (BlockId, BlockId),
    res_ty: MlirType,
) -> OlangResult<()> {
    let (fail_blk, join_blk) = targets;
    let saved_vals = ctx.val_env.clone();
    let saved_mods = ctx.mod_env.clone();
    install_bindings(ctx, bindings);

    if let Some(guard_id) = guard {
        let g_val = lower_expr(ctx, fb, guard_id)?;
        let g_i1 = fb.hloml().bool_to_i1(g_val);
        let (rhs_blk, _) = fb.create_block(&[]);
        fb.cf_cond_br(g_i1, rhs_blk, &[], fail_blk, &[]);
        fb.switch_to_block(rhs_blk)?;
    }

    let v = lower_expr(ctx, fb, rhs_id)?;
    let rhs_val = fb.hloml().coerce_to(v, res_ty);
    fb.cf_br(join_blk, &[rhs_val]);

    ctx.val_env = saved_vals;
    ctx.mod_env = saved_mods;
    Ok(())
}

/// Compiles a single pattern test against `scrut`, branching to `fail_blk` on mismatch and populating `bindings`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_id` - Pattern [`PatId`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn compile_single_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_id: PatId,
    scrut: ScrutineeSpec,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let node = ctx.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any | Pattern::Constant(Constant::Unit) | Pattern::Extension { .. } => {}
        Pattern::Var(v) => {
            bindings.vals.insert(value_name_str(v), scrut.val);
        }
        Pattern::Alias { pat, alias } => {
            compile_single_pattern(ctx, fb, *pat, scrut, fail_blk, bindings)?;
            bindings.vals.insert(alias.as_str().to_owned(), scrut.val);
        }
        Pattern::Constant(c) => {
            let expected = lower_constant(fb, c);
            emit_eq_check(fb, scrut.val, expected, fail_blk)?;
        }
        Pattern::Interval { lo, hi } => {
            compile_interval_pattern(fb, scrut.val, lo, hi, fail_blk)?;
        }
        Pattern::Tuple { items, closed } => {
            compile_tuple_pattern(ctx, fb, scrut, items, *closed, fail_blk, bindings)?;
        }
        Pattern::Construct { ctor, arg, .. } => {
            compile_construct_pattern(ctx, fb, (pat_id, scrut), ctor, *arg, fail_blk, bindings)?;
        }
        Pattern::PolyVariant { tag, arg } => {
            compile_poly_var_pattern(ctx, fb, scrut.val, tag.as_str(), *arg, fail_blk, bindings)?;
        }
        Pattern::TypeDispatch(qtype) => {
            compile_type_dispatch_pattern(ctx, fb, scrut.val, qtype.name.as_str(), fail_blk)?;
        }
        Pattern::Record { fields, .. } => {
            compile_record_pattern(ctx, fb, scrut, fields, fail_blk, bindings)?;
        }
        Pattern::Array { elems, .. } => {
            compile_array_pattern(ctx, fb, scrut.val, elems, fail_blk, bindings)?;
        }
        Pattern::Or { left, right } => {
            compile_shared_or_pattern(ctx, fb, scrut, (*left, *right), fail_blk, bindings)?;
        }
        Pattern::Constraint { pat: inner, .. }
        | Pattern::Attributed { pat: inner, .. }
        | Pattern::Open { pat: inner, .. } => {
            compile_single_pattern(ctx, fb, *inner, scrut, fail_blk, bindings)?;
        }
        Pattern::Lazy(inner) => {
            let forced = fb
                .hloml()
                .force_lazy(scrut.val, MlirType::Hloml(HlomlType::Val));
            compile_single_pattern(
                ctx,
                fb,
                *inner,
                ScrutineeSpec {
                    val: forced,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
        Pattern::UnpackModule { name, .. } => {
            if let Some(mod_ident) = name {
                let mod_ssa = fb
                    .hloml()
                    .coerce_to(scrut.val, MlirType::Hloml(HlomlType::Module));
                bindings.mods.insert(mod_ident.as_str().to_owned(), mod_ssa);
            }
        }
        Pattern::Exception(inner) | Pattern::Effect { eff_pat: inner, .. } => {
            compile_single_pattern(
                ctx,
                fb,
                *inner,
                ScrutineeSpec {
                    val: scrut.val,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
    }
    Ok(())
}

/// Compiles `` `Tag [pat] `` polymorphic variant patterns via 31-bit hash comparison.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `tag` - Polymorphic variant tag name.
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_poly_var_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    tag: &str,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let pv_hash = fb.hloml().poly_var_hash(scrut);
    let target_hash = fb.hloml().const_int(compute_tag_hash_i64(tag));
    emit_eq_check(fb, pv_hash, target_hash, fail_blk)?;
    if let Some(sub_pat) = arg {
        let idx1 = fb.hloml().const_int(1);
        let payload = fb
            .hloml()
            .project_field(scrut, idx1, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            sub_pat,
            ScrutineeSpec {
                val: payload,
                sem_ty: None,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Compiles fixed-length `[| p1; ... |]` array and OCaml 5.4 `[|: p1; ... :|]` `iarray` patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Sequence [`SsaVal`].
/// * `elems` - Element [`PatId`] slice.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_array_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    elems: &[PatId],
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let len_val = fb.hloml().array_len(scrut);
    let expected_len = fb
        .hloml()
        .const_int(i64::try_from(elems.len()).unwrap_or(0));
    emit_eq_check(fb, len_val, expected_len, fail_blk)?;
    for (i, &el_pat) in elems.iter().enumerate() {
        let idx = fb.hloml().const_int(i64::try_from(i).unwrap_or(0));
        let el_val = fb
            .hloml()
            .array_get(scrut, idx, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            el_pat,
            ScrutineeSpec {
                val: el_val,
                sem_ty: None,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Emits an equality check `scrut == expected`, branching to `fail_blk` on mismatch.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `expected` - Expected constant/tag [`SsaVal`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
pub(super) fn emit_eq_check(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    expected: SsaVal,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, scrut, expected);
    let cond = fb.hloml().bool_to_i1(eq);
    let (cont_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(cond, cont_blk, &[], fail_blk, &[]);
    fb.switch_to_block(cont_blk)
}

/// Extracts a signed 63-bit scalar integer bound from a range [`Constant`].
///
/// # Arguments
/// * `constant` - Range endpoint [`Constant`].
///
/// # Returns
/// Signed 63-bit integer value widened to `i64`.
pub(super) fn range_int_bound(constant: &Constant) -> i64 {
    if let Constant::Int(t, _) = constant {
        OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(t)).raw()
    } else {
        0
    }
}

/// Compiles `lo .. hi` range patterns incorporating **OCaml 5.5.2 Bugfix #2**.
///
/// Uses two explicit signed 63-bit immediate comparisons (`scrut >= lo` then `scrut <= hi`)
/// across short-circuiting blocks instead of `(scrut - lo) <=u (hi - lo)`, eliminating signed
/// 63-bit wraparound miscompilation near `Int.min_int` / `Int.max_int`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
pub(super) fn compile_interval_pattern(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    lo: &Constant,
    hi: &Constant,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let (scrut_cmp, lo_val, hi_val) = match lo {
        Constant::Char(_) => {
            let sc = fb
                .hloml()
                .coerce_to(scrut, MlirType::Hloml(HlomlType::Char));
            (sc, lower_constant(fb, lo), lower_constant(fb, hi))
        }
        Constant::Int(_, _)
        | Constant::Float(_)
        | Constant::String(_)
        | Constant::RawString { .. }
        | Constant::Bool(_)
        | Constant::Unit => {
            let si = fb.hloml().coerce_to(scrut, MlirType::Hloml(HlomlType::Int));
            let lv = fb.hloml().const_int(range_int_bound(lo));
            let hv = fb.hloml().const_int(range_int_bound(hi));
            (si, lv, hv)
        }
    };

    let ge_lo = fb.hloml().cmp(HlomlCmpPred::Ge, scrut_cmp, lo_val);
    let ge_i1 = fb.hloml().bool_to_i1(ge_lo);
    let (mid_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(ge_i1, mid_blk, &[], fail_blk, &[]);
    fb.switch_to_block(mid_blk)?;

    let le_hi = fb.hloml().cmp(HlomlCmpPred::Le, scrut_cmp, hi_val);
    let le_i1 = fb.hloml().bool_to_i1(le_hi);
    let (ok_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(le_i1, ok_blk, &[], fail_blk, &[]);
    fb.switch_to_block(ok_blk)
}

/// Compiles closed and OCaml 5.4 open/reordered (`~y, ..`) labeled tuple patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `items` - Tuple `(optional_label, PatId)` items.
/// * `closed` - [`ClosedFlag`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_tuple_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let _ = closed;
    let sem_slots: Option<Vec<(Option<String>, Option<TypeId>)>> = scrut
        .sem_ty
        .and_then(|tid| ctx.typed.arena.repr(tid).ok())
        .and_then(|root| ctx.typed.arena.get(root).ok())
        .and_then(|ty_node| match ty_node {
            Ty::Tuple(elems) => Some(
                elems
                    .iter()
                    .map(|(lbl, ety)| (lbl.as_ref().map(|l| l.as_str().to_owned()), Some(*ety)))
                    .collect(),
            ),
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => None,
        });
    let expected_slots = sem_slots.unwrap_or_else(|| {
        items
            .iter()
            .map(|(lbl, _)| (lbl.as_ref().map(|l| l.as_str().to_owned()), None))
            .collect()
    });

    let mut used = BTreeSet::new();
    for (pos, (pat_lbl, sub_pat)) in items.iter().enumerate() {
        let want_lbl = pat_lbl.as_ref().map(LabelIdent::as_str);
        let target_idx = expected_slots
            .iter()
            .enumerate()
            .find(|(i, (slot_lbl, _))| !used.contains(i) && slot_lbl.as_deref() == want_lbl)
            .map_or(pos, |(i, _)| i);
        let _ = used.insert(target_idx);
        let child_sem = expected_slots.get(target_idx).and_then(|(_, sty)| *sty);
        let idx_val = fb.hloml().const_int(i64::try_from(target_idx).unwrap_or(0));
        let elem = fb
            .hloml()
            .project_field(scrut.val, idx_val, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            *sub_pat,
            ScrutineeSpec {
                val: elem,
                sem_ty: child_sem,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Emits a single-instruction physical equality check (`scrut == Val_int(runtime_tag)`) for nullary
/// ADT constructors (`[]`, `None`, `Empty`, `Nil`), avoiding multi-block `hloml.read_tag` header loads.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `runtime_tag` - 0-based immediate constructor tag.
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
pub(super) fn emit_imm_ctor_tag_check(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    runtime_tag: i64,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let s_val = fb.hloml().coerce_to(scrut, MlirType::Hloml(HlomlType::Val));
    let c_tag = fb.hloml().const_int(runtime_tag);
    let tag_val = fb.hloml().coerce_to(c_tag, MlirType::Hloml(HlomlType::Val));
    let eq = fb.hloml().cmp(HlomlCmpPred::PhysEq, s_val, tag_val);
    let cond = fb.hloml().bool_to_i1(eq);
    let (cont_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(cond, cont_blk, &[], fail_blk, &[]);
    fb.switch_to_block(cont_blk)
}

/// Compiles ADT, list, `[@@unboxed]`, inline-record, and extensible constructor patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_scrut` - Pair `(pat_id, scrut)` supplying [`PatId`] and [`ScrutineeSpec`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_construct_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_scrut: (PatId, ScrutineeSpec),
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (_, scrut_spec) = pat_scrut;
    let scrut = scrut_spec.val;
    match ctor {
        ConstructorHead::Nil => emit_imm_ctor_tag_check(fb, scrut, 0, fail_blk),
        ConstructorHead::Cons(hd_pat, tl_pat) => {
            let tag = fb.hloml().read_tag(scrut);
            let cons_disc = fb.hloml().const_int(4096);
            emit_eq_check(fb, tag, cons_disc, fail_blk)?;
            let i0 = fb.hloml().const_int(0);
            let i1 = fb.hloml().const_int(1);
            let hd_v = fb
                .hloml()
                .project_field(scrut, i0, MlirType::Hloml(HlomlType::Val));
            let tl_v = fb
                .hloml()
                .project_field(scrut, i1, MlirType::Hloml(HlomlType::Adt));
            compile_single_pattern(
                ctx,
                fb,
                *hd_pat,
                ScrutineeSpec {
                    val: hd_v,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
            compile_single_pattern(
                ctx,
                fb,
                *tl_pat,
                ScrutineeSpec {
                    val: tl_v,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )
        }
        ConstructorHead::Named(qctor) => {
            compile_named_construct_pattern(ctx, fb, pat_scrut, qctor, arg, fail_blk, bindings)
        }
    }
}

/// Compiles a named ADT, `[@@unboxed]`, exception, or effect constructor pattern.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_scrut` - Pair `(pat_id, scrut_spec)` of pattern [`PatId`] and [`ScrutineeSpec`].
/// * `qctor` - Qualified constructor identifier.
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_named_construct_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_scrut: (PatId, ScrutineeSpec),
    qctor: &QualIdent<UpperIdent>,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (pat_id, scrut_spec) = pat_scrut;
    let scrut = scrut_spec.val;
    let cname = qctor.name.as_str();
    let dyn_exn = crate::resolve_dynamic_exn_stamp(ctx, fb, qctor.module_path.as_ref(), cname);
    let default_desc = CtorDesc {
        runtime_tag: 0,
        arity: usize::from(arg.is_some()),
        unboxed: UnboxedFlag::Boxed,
        flavor: CtorFlavor::Adt,
        inline_fields: Vec::new(),
    };
    let sem_ty = scrut_spec
        .sem_ty
        .or_else(|| ctx.typed.pat_types.get(&pat_id).copied());
    let desc = ctx
        .resolve_ctor_for_sem_ty(sem_ty, qctor.module_path.as_ref(), cname)
        .unwrap_or(default_desc);
    if dyn_exn.is_none() && desc.unboxed == UnboxedFlag::Unboxed {
        if let Some(sub) = arg {
            let sub_sem_ty = ctx.typed.pat_types.get(&sub).copied();
            let coerced_scrut = sub_sem_ty.map_or(scrut, |sty| {
                fb.hloml()
                    .coerce_to(scrut, crate::lower_type_id(&ctx.typed.arena, sty))
            });
            compile_single_pattern(
                ctx,
                fb,
                sub,
                ScrutineeSpec {
                    val: coerced_scrut,
                    sem_ty: sub_sem_ty,
                },
                fail_blk,
                bindings,
            )?;
        }
        return Ok(());
    }
    if desc.flavor == CtorFlavor::Adt && arg.is_none() {
        emit_imm_ctor_tag_check(fb, scrut, desc.runtime_tag, fail_blk)?;
    } else {
        let tag = match desc.flavor {
            CtorFlavor::Adt => fb.hloml().read_tag(scrut),
            CtorFlavor::Exn | CtorFlavor::Effect => fb.hloml().read_exn_tag(scrut),
        };
        let target = if let Some(st_val) = dyn_exn {
            st_val
        } else {
            let expected_tag = match desc.flavor {
                CtorFlavor::Adt => desc.runtime_tag.saturating_add(4096),
                CtorFlavor::Exn | CtorFlavor::Effect => compute_tag_hash_i64(cname),
            };
            fb.hloml().const_int(expected_tag)
        };
        emit_eq_check(fb, tag, target, fail_blk)?;
    }
    let slot_offset = usize::from(desc.flavor != CtorFlavor::Adt);
    compile_ctor_arg_pattern(
        ctx,
        fb,
        scrut,
        arg,
        (desc.arity, &desc.inline_fields, slot_offset),
        fail_blk,
        bindings,
    )
}

/// Destructures constructor payload sub-patterns (multi-arg tuples, inline records, or single payload).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Constructor block [`SsaVal`].
/// * `arg` - Optional payload [`PatId`].
/// * `ctor_shape` - Triple `(ctor_arity, inline_fields, slot_offset)` (`slot_offset == 1` for tag-`0` `[slot, ...]` exceptions/effects).
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_ctor_arg_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    arg: Option<PatId>,
    ctor_shape: (usize, &[String], usize),
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (ctor_arity, inline_fields, slot_offset) = ctor_shape;
    let Some(arg_pat) = arg else {
        return Ok(());
    };
    let arg_node = ctx.ast.get(arg_pat)?.clone();
    if !inline_fields.is_empty()
        && let Pattern::Record { fields, .. } = &arg_node.kind
    {
        for rf in fields {
            let fname = rf.field.name.as_str();
            let slot = inline_fields
                .iter()
                .position(|n| n == fname)
                .and_then(|p| i64::try_from(p.saturating_add(slot_offset)).ok())
                .unwrap_or(0);
            let idx = fb.hloml().const_int(slot);
            let fv = fb
                .hloml()
                .project_field(scrut, idx, MlirType::Hloml(HlomlType::Val));
            if let Some(sub) = rf.pat {
                compile_single_pattern(
                    ctx,
                    fb,
                    sub,
                    ScrutineeSpec {
                        val: fv,
                        sem_ty: None,
                    },
                    fail_blk,
                    bindings,
                )?;
            } else {
                bindings.vals.insert(fname.to_owned(), fv);
            }
        }
        return Ok(());
    }
    if ctor_arity > 1
        && let Pattern::Tuple { items, .. } = &arg_node.kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        for (i, (_, sub_pat)) in items.iter().enumerate() {
            let idx = fb
                .hloml()
                .const_int(i64::try_from(i.saturating_add(slot_offset)).unwrap_or(0));
            let fv = fb
                .hloml()
                .project_field(scrut, idx, MlirType::Hloml(HlomlType::Val));
            compile_single_pattern(
                ctx,
                fb,
                *sub_pat,
                ScrutineeSpec {
                    val: fv,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
        return Ok(());
    }
    let fv = if inline_fields.is_empty() {
        let idx0 = fb
            .hloml()
            .const_int(i64::try_from(slot_offset).unwrap_or(0));
        fb.hloml()
            .project_field(scrut, idx0, MlirType::Hloml(HlomlType::Val))
    } else {
        scrut
    };
    compile_single_pattern(
        ctx,
        fb,
        arg_pat,
        ScrutineeSpec {
            val: fv,
            sem_ty: None,
        },
        fail_blk,
        bindings,
    )
}

/// Compiles `#type_abbrev` polymorphic variant dispatch patterns into tag-hash disjunction checks.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `type_name` - Polymorphic variant type abbreviation name.
/// * `fail_blk` - Mismatch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
pub(super) fn compile_type_dispatch_pattern(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    type_name: &str,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let tags = ctx
        .poly_type_tags
        .get(type_name)
        .cloned()
        .unwrap_or_default();
    if tags.is_empty() {
        return Ok(());
    }
    let pv_hash = fb.hloml().poly_var_hash(scrut);
    let (match_blk, _) = fb.create_block(&[]);
    let mut cur = fb.current_block();
    for tag in &tags {
        let (next_tag_blk, _) = fb.create_block(&[]);
        fb.switch_to_block(cur)?;
        let h = fb.hloml().const_int(compute_tag_hash_i64(tag));
        let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, pv_hash, h);
        let cond = fb.hloml().bool_to_i1(eq);
        fb.cf_cond_br(cond, match_blk, &[], next_tag_blk, &[]);
        cur = next_tag_blk;
    }
    fb.switch_to_block(cur)?;
    fb.cf_br(fail_blk, &[]);
    fb.switch_to_block(match_blk)
}

/// Compiles `{ x; y = p }` record destructuring patterns (including `[@@unboxed]` single-field erasure).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Record [`SsaVal`].
/// * `fields` - [`RecordPatField`] slice.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_record_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    fields: &[RecordPatField],
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    for rf in fields {
        let fname = rf.field.name.as_str();
        let meta = ctx.resolve_field_for_sem_ty(scrut.sem_ty, fname);
        let fv = if meta
            .as_ref()
            .is_some_and(|m| m.unboxed == UnboxedFlag::Unboxed)
        {
            scrut.val
        } else if meta.as_ref().is_some_and(|m| m.is_flat_float) {
            let slot = meta.as_ref().map_or(0, |m| m.slot_index);
            let idx = fb.hloml().const_int(slot);
            let fa = fb
                .hloml()
                .coerce_to(scrut.val, MlirType::Hloml(HlomlType::FloatArray));
            fb.hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds)
        } else {
            let slot = meta.as_ref().map_or(0, |m| m.slot_index);
            let idx = fb.hloml().const_int(slot);
            fb.hloml()
                .project_field(scrut.val, idx, MlirType::Hloml(HlomlType::Val))
        };
        if let Some(sub) = rf.pat {
            compile_single_pattern(
                ctx,
                fb,
                sub,
                ScrutineeSpec {
                    val: fv,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        } else {
            bindings.vals.insert(fname.to_owned(), fv);
        }
    }
    Ok(())
}

/// Compiles `left | right` or-patterns using a **single shared join basic block** (`or_join_blk`).
///
/// Both `left` and `right` pattern paths jump to `or_join_blk` passing their bound variables
/// in deterministic sorted order as SSA block arguments, avoiding exponential RHS duplication.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `branches` - `(left_pat, right_pat)` pair.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
pub(super) fn compile_shared_or_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    branches: (PatId, PatId),
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (left, right) = branches;
    let mut var_set = BTreeSet::new();
    collect_pattern_vars(ctx.ast, left, &mut var_set)?;
    let ordered_names: Vec<String> = var_set.into_iter().collect();
    let join_arg_tys = vec![MlirType::Hloml(HlomlType::Val); ordered_names.len()];

    let unit_fallback = fb.hloml().const_unit();
    let (try_right_blk, _) = fb.create_block(&[]);
    let (or_join_blk, join_params) = fb.create_block(&join_arg_tys);

    let mut left_binds = PatBindings::default();
    compile_single_pattern(ctx, fb, left, scrut, try_right_blk, &mut left_binds)?;
    let mut left_args = Vec::with_capacity(ordered_names.len());
    for name in &ordered_names {
        let v = left_binds.vals.get(name).copied().unwrap_or(unit_fallback);
        left_args.push(fb.hloml().ensure_val(v));
    }
    fb.cf_br(or_join_blk, &left_args);

    fb.switch_to_block(try_right_blk)?;
    let mut right_binds = PatBindings::default();
    compile_single_pattern(ctx, fb, right, scrut, fail_blk, &mut right_binds)?;
    let mut right_args = Vec::with_capacity(ordered_names.len());
    for name in &ordered_names {
        let v = right_binds.vals.get(name).copied().unwrap_or(unit_fallback);
        right_args.push(fb.hloml().ensure_val(v));
    }
    fb.cf_br(or_join_blk, &right_args);

    fb.switch_to_block(or_join_blk)?;
    for (name, param_ssa) in ordered_names.into_iter().zip(join_params) {
        bindings.vals.insert(name, param_ssa);
    }
    for (m_name, m_val) in left_binds.mods {
        bindings.mods.insert(m_name, m_val);
    }
    Ok(())
}
