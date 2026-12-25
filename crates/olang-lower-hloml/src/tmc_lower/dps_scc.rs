// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Destination-passing leaf lowering, SCC fixed-point productivity, W71/W72 diagnostics, and DPS/entry compilation.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangResult, warnings::OcamlWarningNumber};
use olang_mlir::builder::{
    AttrFlag, FunctionBuilder, FunctionSpec, HlomlType, MlirType, SsaVal, SymbolVisibility,
};
use olang_syntax::ast::{
    AstNode, Attribute, Expr, FuncParam, FunctionExpr, LetBinding, MatchArm, MatchRhs, ParamLabel,
};
use olang_types::{compiler::ExprId, span::SourceSpan};

use crate::{
    DirectRecPeer, LowerCtx,
    closure_lower::{
        ClosureParamSpec, SavedScope, bind_runtime_func_params, classify_direct_params,
        extract_param_specs, peel_let_rhs_expr, runtime_param_types, scan_arms_free_vars,
        scan_expr_free_vars, scan_params_free_vars, semantic_param_types, single_pat_var_name,
    },
    lower_expr,
    ocmx_lower::{
        DirectEntryEligibility, ZeroCapFn, try_build_unboxed_worker_spec,
        try_synthesize_direct_rec_fn,
    },
    pattern_compile::{ScrutineeSpec, collect_pattern_vars, compile_value_arms},
};

use super::{
    ActiveTmcContext, ActiveTmcPeer, TmcExtractOutcome, TmcFieldSlot, coerce_call_args,
    collect_tail_exprs, construct_tmc_block, emit_tmc_hole_store, evaluate_aligned_peer_call_args,
    extract_tmc_block_call, find_positive_tailcall_attr_span, flatten_apply_chain, has_tmc_attr,
    is_pure_value_arm_pat, match_direct_peer_call, match_direct_peer_call_with,
};

/// Selects whether `compile_tmc_function_variant` builds the direct-return entry or DPS companion.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TmcFunctionVariant {
    /// Direct-return closure entry (`@Unit__rec_<fn>_<id>`).
    Entry,
    /// Destination-passing companion (`@Unit__tmc_dps_<fn>_<id>`).
    Dps,
}

/// Flattened body shape of an uncurried `let rec` function binding.
#[derive(Clone)]
enum TmcBody {
    /// Expression body (`let rec f x y = body`).
    Expr(ExprId),
    /// Trailing unary `function | p -> e` body (`let rec map f = function ...`).
    Cases(Vec<MatchArm>),
}

/// Uncurried function member inside a `let rec` group analyzed by [`try_lower_tmc_rec_group`].
struct GroupFnMember {
    /// Bound function identifier.
    name: String,
    /// Whether this binding carries `[@tail_mod_cons]` / `[@ocaml.tail_mod_cons]`.
    requested_tmc: bool,
    /// Whether every `Cases` arm is a pure value pattern (neither `exception` nor `effect`).
    pure_cases: bool,
    /// Flattened formal [`FuncParam`]s (excluding trailing `Cases` scrutinee).
    params: Vec<FuncParam>,
    /// Formal call-slot descriptors (including trailing `Cases` scrutinee).
    param_specs: Vec<ClosureParamSpec>,
    /// Runtime MLIR parameter types (including trailing `Cases` scrutinee).
    eff_param_tys: Vec<MlirType>,
    /// Concrete semantic parameter types for optional `$unboxed` direct synthesis.
    sem_param_tys: Vec<MlirType>,
    /// Leading `?opt` label names and direct-entry eligibility.
    direct_info: (Vec<String>, DirectEntryEligibility),
    /// Flattened [`TmcBody`].
    body: TmcBody,
    /// Return [`MlirType`] of `entry_sym`.
    ret_ty: MlirType,
    /// Binding [`Attribute`]s for scoped warning filtering.
    attrs: Vec<Attribute>,
    /// Binding [`SourceSpan`].
    span: SourceSpan,
    /// Pre-minted closure entry symbol `@Unit__rec_<name>_<id>`.
    entry_sym: String,
    /// Tail-context [`ExprId`]s inside `body`.
    all_tail: BTreeSet<ExprId>,
    /// Leaf tail [`ExprId`]s inside `body`.
    leaf_tail: BTreeSet<ExprId>,
}

/// Evaluates a leaf tail expression inside an active `[@tail_mod_cons]` entry or DPS companion function.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Leaf tail [`ExprId`].
/// * `node` - Cloned [`AstNode<Expr>`] for `expr_id`.
///
/// # Returns
/// `!hloml.unit` inside `dps_sym`, or `entry_ret_ty` inside `entry_sym`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn lower_tmc_leaf_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    node: &AstNode<Expr>,
) -> OlangResult<SsaVal> {
    let _ = node;
    let Some(tmc) = ctx.active_tmc.take() else {
        return lower_expr(ctx, fb, expr_id);
    };
    let res = lower_tmc_target_expr(ctx, fb, expr_id, &tmc);
    ctx.active_tmc = Some(tmc);
    res
}

/// Lowers `rec_expr` into destination `(cell, rec_idx_v)`, handling both direct leaves and
/// intermediate `let` / `if` / `match` / `sequence` frames.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`] (`ctx.active_tmc` is `None` on entry and exit).
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_expr` - Recursive slot [`ExprId`].
/// * `cell_dst` - Destination `(cell_ssa, slot_index_ssa)`.
/// * `tmc` - Parent [`ActiveTmcContext`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn lower_tmc_slot_into_dst(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_expr: ExprId,
    cell_dst: (SsaVal, SsaVal),
    tmc: &ActiveTmcContext,
) -> OlangResult<SsaVal> {
    let mut sub_all = BTreeSet::new();
    let mut sub_leaves = BTreeSet::new();
    collect_tail_exprs(
        ctx.ast,
        &tmc.all_peer_names,
        rec_expr,
        &mut sub_all,
        &mut sub_leaves,
    )?;
    let mut child_tmc = tmc.clone();
    child_tmc.dst = Some(cell_dst);
    if sub_leaves.len() == 1 && sub_leaves.contains(&rec_expr) {
        return lower_tmc_target_expr(ctx, fb, rec_expr, &child_tmc);
    }
    child_tmc.all_tail_ids = sub_all;
    child_tmc.leaf_tail_ids = sub_leaves;
    ctx.active_tmc = Some(child_tmc);
    let out = lower_expr(ctx, fb, rec_expr);
    ctx.active_tmc = None;
    out
}

/// Recursively lowers a TMC block constructor chain, direct peer tail call, or base expression.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`] (`ctx.active_tmc` is `None` during subexpression evaluation).
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Target [`ExprId`].
/// * `tmc` - Suspended [`ActiveTmcContext`].
///
/// # Returns
/// `!hloml.unit` when `tmc.dst.is_some()`, or `tmc.entry_ret_ty` when `tmc.dst.is_none()`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn lower_tmc_target_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    tmc: &ActiveTmcContext,
) -> OlangResult<SsaVal> {
    let u_ty = MlirType::Hloml(HlomlType::Unit);
    let is_shadowed_let = matches!(ctx.ast.get(expr_id).map(|n| &n.kind), Ok(Expr::Let { .. }));
    let peer_specs: BTreeMap<String, Vec<ClosureParamSpec>> = tmc
        .peers
        .iter()
        .map(|(k, p)| (k.clone(), p.param_specs.clone()))
        .collect();

    if !is_shadowed_let
        && let TmcExtractOutcome::Valid(block_call) =
            extract_tmc_block_call(ctx, &peer_specs, &tmc.all_peer_names, expr_id)
    {
        let dummy_u = fb.hloml().const_unit();
        let mut field_vals = Vec::with_capacity(block_call.slots.len());
        for (idx, slot) in block_call.slots.iter().enumerate() {
            if idx == block_call.rec_slot {
                field_vals.push(dummy_u);
            } else {
                match slot {
                    TmcFieldSlot::Expr(feid) => field_vals.push(lower_expr(ctx, fb, *feid)?),
                    TmcFieldSlot::PunnedVar(vname) => {
                        field_vals.push(ctx.val_env.get(vname).copied().unwrap_or(dummy_u));
                    }
                }
            }
        }
        let cell = construct_tmc_block(fb, block_call.kind, &field_vals);
        let rec_idx_v = fb
            .hloml()
            .const_int(i64::try_from(block_call.rec_slot).unwrap_or(0));
        if let Some((dst_blk, dst_idx)) = tmc.dst {
            let _ = emit_tmc_hole_store(fb, dst_blk, dst_idx, cell);
            return lower_tmc_slot_into_dst(ctx, fb, block_call.rec_expr, (cell, rec_idx_v), tmc);
        }
        let _ = lower_tmc_slot_into_dst(ctx, fb, block_call.rec_expr, (cell, rec_idx_v), tmc)?;
        return Ok(fb.hloml().coerce_to(cell, tmc.entry_ret_ty));
    }

    if !is_shadowed_let
        && let Some((_, peer, call_args)) =
            match_direct_peer_call_with(ctx.ast, &tmc.peers, |p| p.param_specs.as_slice(), expr_id)
    {
        let eval_args = evaluate_aligned_peer_call_args(ctx, fb, &peer.param_specs, &call_args)?;
        if let Some((dst_blk, dst_idx)) = tmc.dst {
            let dps_pref_len = peer
                .dps_arg_tys
                .len()
                .saturating_sub(peer.param_specs.len().saturating_add(2));
            let mut raw: Vec<SsaVal> = tmc
                .dps_prefix_args
                .iter()
                .take(dps_pref_len)
                .copied()
                .collect();
            raw.push(dst_blk);
            raw.push(dst_idx);
            raw.extend(eval_args);
            let coerced = coerce_call_args(fb, &raw, &peer.dps_arg_tys);
            return Ok(fb.func_call(&peer.dps_sym, &coerced, u_ty));
        }
        let mut raw = tmc.entry_prefix_args.clone();
        raw.extend(eval_args);
        let coerced = coerce_call_args(fb, &raw, &peer.entry_arg_tys);
        let ret = fb.func_call(&peer.entry_sym, &coerced, peer.entry_ret_ty);
        return Ok(fb.hloml().coerce_to(ret, tmc.entry_ret_ty));
    }

    let base_val = lower_expr(ctx, fb, expr_id)?;
    if let Some((dst_blk, dst_idx)) = tmc.dst {
        return Ok(emit_tmc_hole_store(fb, dst_blk, dst_idx, base_val));
    }
    Ok(fb.hloml().coerce_to(base_val, tmc.entry_ret_ty))
}

/// Uncurries `binding` into a [`GroupFnMember`] if `binding` defines a named function (`params`, `fun`, or `function`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `binding` - Candidate [`LetBinding`].
/// * `all_peer_names` - All bound variable names in the enclosing `let rec` group.
///
/// # Returns
/// `Ok(Some(member))` for named function bindings, or `Ok(None)` for non-function / wildcard bindings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn extract_group_fn_member(
    ctx: &mut LowerCtx<'_>,
    binding: &LetBinding,
    all_peer_names: &BTreeSet<String>,
) -> OlangResult<Option<GroupFnMember>> {
    let requested_tmc = has_tmc_attr(&binding.attrs);
    let Some(name) = single_pat_var_name(ctx.ast, binding.pat) else {
        return Ok(None);
    };
    let mut params = binding.params.clone();
    let mut rhs = peel_let_rhs_expr(ctx.ast, binding.expr);
    while let Expr::Function(FunctionExpr::Fun {
        params: more, body, ..
    }) = &ctx.ast.get(rhs)?.kind
    {
        params.extend(more.iter().cloned());
        rhs = peel_let_rhs_expr(ctx.ast, *body);
    }

    let v_ty = MlirType::Hloml(HlomlType::Val);
    let is_cases = matches!(
        ctx.ast.get(rhs)?.kind,
        Expr::Function(FunctionExpr::Cases(_))
    );
    let has_runtime_param = params
        .iter()
        .any(|p| matches!(p, FuncParam::Val { .. } | FuncParam::Module { .. }));
    if !has_runtime_param && !is_cases {
        return Ok(None);
    }

    let mut param_specs = extract_param_specs(&params);
    let mut eff_param_tys = runtime_param_types(&params);
    let mut sem_param_tys = semantic_param_types(ctx, &params);
    let (leading_opts, mut elig) = classify_direct_params(&params);
    if params.iter().any(|p| matches!(p, FuncParam::Module { .. })) {
        elig = DirectEntryEligibility::Ineligible;
    }

    let mut all_tail = BTreeSet::new();
    let mut leaf_tail = BTreeSet::new();
    let mut pure_cases = true;
    let (body, ret_ty) = if let Expr::Function(FunctionExpr::Cases(arms)) = &ctx.ast.get(rhs)?.kind
    {
        param_specs.push(ClosureParamSpec {
            label: ParamLabel::Nolabel,
            has_default: AttrFlag::Disabled,
        });
        if has_runtime_param {
            eff_param_tys.push(v_ty);
            sem_param_tys.push(v_ty);
        } else {
            eff_param_tys = vec![v_ty];
            sem_param_tys = vec![v_ty];
        }
        for arm in arms {
            if !is_pure_value_arm_pat(ctx.ast, arm.pat)? {
                pure_cases = false;
            } else if let MatchRhs::Expr(eid) = arm.rhs {
                let mut arm_bound = BTreeSet::new();
                collect_pattern_vars(ctx.ast, arm.pat, &mut arm_bound)?;
                if arm_bound.iter().any(|b| all_peer_names.contains(b)) {
                    let _ = all_tail.insert(eid);
                    let _ = leaf_tail.insert(eid);
                } else {
                    collect_tail_exprs(
                        ctx.ast,
                        all_peer_names,
                        eid,
                        &mut all_tail,
                        &mut leaf_tail,
                    )?;
                }
            }
        }
        let rty = arms
            .iter()
            .find_map(|a| match a.rhs {
                MatchRhs::Expr(eid) => Some(ctx.expr_mlir_type(eid)),
                MatchRhs::RefutationDot => None,
            })
            .unwrap_or(v_ty);
        (TmcBody::Cases(arms.clone()), rty)
    } else {
        collect_tail_exprs(ctx.ast, all_peer_names, rhs, &mut all_tail, &mut leaf_tail)?;
        (TmcBody::Expr(rhs), ctx.expr_mlir_type(rhs))
    };

    let entry_sym = ctx.fresh_symbol(&format!("rec_{name}"));
    Ok(Some(GroupFnMember {
        name,
        requested_tmc,
        pure_cases,
        params,
        param_specs,
        eff_param_tys,
        sem_param_tys,
        direct_info: (leading_opts, elig),
        body,
        ret_ty,
        attrs: binding.attrs.clone(),
        span: binding.span,
        entry_sym,
        all_tail,
        leaf_tail,
    }))
}

/// Computes the maximal fixed-point set of `[@tail_mod_cons]` members that reach at least one valid TMC block constructor.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `members` - Extracted [`GroupFnMember`] slice.
/// * `all_peer_names` - All peer names in the `let rec` group.
///
/// # Returns
/// Surviving productive TMC member names.
fn compute_productive_tmc_set(
    ctx: &LowerCtx<'_>,
    members: &[GroupFnMember],
    all_peer_names: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut active: BTreeSet<String> = members
        .iter()
        .filter(|m| m.requested_tmc && m.pure_cases)
        .map(|m| m.name.clone())
        .collect();

    loop {
        if active.is_empty() {
            break;
        }
        let peer_specs: BTreeMap<String, Vec<ClosureParamSpec>> = members
            .iter()
            .filter(|m| active.contains(&m.name))
            .map(|m| (m.name.clone(), m.param_specs.clone()))
            .collect();

        let mut constructs: BTreeSet<String> = BTreeSet::new();
        let mut rev_tail_edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for m in members.iter().filter(|m| active.contains(&m.name)) {
            for &eid in &m.leaf_tail {
                let is_shadowed = matches!(ctx.ast.get(eid).map(|n| &n.kind), Ok(Expr::Let { .. }));
                if is_shadowed {
                    continue;
                }
                if matches!(
                    extract_tmc_block_call(ctx, &peer_specs, all_peer_names, eid),
                    TmcExtractOutcome::Valid(_)
                ) {
                    let _ = constructs.insert(m.name.clone());
                } else if let Some((callee, _)) = match_direct_peer_call(ctx.ast, &peer_specs, eid)
                {
                    rev_tail_edges
                        .entry(callee)
                        .or_default()
                        .push(m.name.clone());
                }
            }
        }

        let mut reaches = constructs.clone();
        let mut worklist: Vec<String> = constructs.into_iter().collect();
        while let Some(cur) = worklist.pop() {
            if let Some(callers) = rev_tail_edges.get(&cur) {
                for caller in callers {
                    if reaches.insert(caller.clone()) {
                        worklist.push(caller.clone());
                    }
                }
            }
        }
        if reaches.len() == active.len() {
            break;
        }
        active = reaches;
    }
    active
}

/// Emits Warning 72 (`tmc-breaks-tailcall`) across recursive TMC constructor trees and non-TMC tail calls.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `member` - Active TMC [`GroupFnMember`].
/// * `peer_specs` - Surviving TMC peer signature map.
/// * `all_peer_names` - All peer names in the `let rec` group.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if Warning 72 is promoted to a fatal error.
fn emit_active_member_w72_warnings(
    ctx: &mut LowerCtx<'_>,
    member: &GroupFnMember,
    peer_specs: &BTreeMap<String, Vec<ClosureParamSpec>>,
    all_peer_names: &BTreeSet<String>,
) -> OlangResult<()> {
    let mut work: Vec<ExprId> = member.leaf_tail.iter().copied().collect();
    while let Some(eid) = work.pop() {
        let is_shadowed = matches!(ctx.ast.get(eid).map(|n| &n.kind), Ok(Expr::Let { .. }));
        if is_shadowed {
            continue;
        }
        match extract_tmc_block_call(ctx, peer_specs, all_peer_names, eid) {
            TmcExtractOutcome::Valid(bc) => {
                for sp in bc.broken_tailcalls {
                    ctx.emit_lowering_warning(
                        sp,
                        &member.attrs,
                        OcamlWarningNumber::TMC_BREAKS_TAILCALL,
                        "this tail call is turned into a non-tail call by [@tail_mod_cons].",
                    )?;
                }
                let mut sub_all = BTreeSet::new();
                let mut sub_leaves = BTreeSet::new();
                collect_tail_exprs(
                    ctx.ast,
                    all_peer_names,
                    bc.rec_expr,
                    &mut sub_all,
                    &mut sub_leaves,
                )?;
                work.extend(sub_leaves);
            }
            TmcExtractOutcome::Ambiguous { broken_tailcalls } => {
                for sp in broken_tailcalls {
                    ctx.emit_lowering_warning(
                        sp,
                        &member.attrs,
                        OcamlWarningNumber::TMC_BREAKS_TAILCALL,
                        "this tail call is turned into a non-tail call by [@tail_mod_cons].",
                    )?;
                }
            }
            TmcExtractOutcome::NonProductive => {
                if match_direct_peer_call(ctx.ast, peer_specs, eid).is_none()
                    && !flatten_apply_chain(ctx.ast, eid).1.is_empty()
                {
                    let sp = find_positive_tailcall_attr_span(ctx.ast, eid)
                        .or_else(|| ctx.ast.get(eid).ok().map(|n| n.span))
                        .unwrap_or(member.span);
                    ctx.emit_lowering_warning(
                        sp,
                        &member.attrs,
                        OcamlWarningNumber::TMC_BREAKS_TAILCALL,
                        "this tail call is turned into a non-tail call by [@tail_mod_cons].",
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Emits Warning 71 (`unused-tmc-attribute`) and any ambiguous-slot Warning 72 on rejected `[@tail_mod_cons]` members.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `bindings` - Raw `let rec` [`LetBinding`] slice.
/// * `members` - Extracted [`GroupFnMember`] slice.
/// * `active_tmc` - Surviving productive TMC function names.
/// * `all_peer_names` - All peer names in the `let rec` group.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if Warning 71 or Warning 72 is promoted to a fatal error.
fn emit_rejected_tmc_warnings(
    ctx: &mut LowerCtx<'_>,
    bindings: &[LetBinding],
    members: &[GroupFnMember],
    active_tmc: &BTreeSet<String>,
    all_peer_names: &BTreeSet<String>,
) -> OlangResult<()> {
    let cand_specs: BTreeMap<String, Vec<ClosureParamSpec>> = members
        .iter()
        .filter(|m| m.requested_tmc)
        .map(|m| (m.name.clone(), m.param_specs.clone()))
        .collect();

    for m in members {
        if m.requested_tmc && !active_tmc.contains(&m.name) {
            for &eid in &m.leaf_tail {
                if let TmcExtractOutcome::Ambiguous { broken_tailcalls } =
                    extract_tmc_block_call(ctx, &cand_specs, all_peer_names, eid)
                {
                    for sp in broken_tailcalls {
                        ctx.emit_lowering_warning(
                            sp,
                            &m.attrs,
                            OcamlWarningNumber::TMC_BREAKS_TAILCALL,
                            "this tail call is turned into a non-tail call by [@tail_mod_cons].",
                        )?;
                    }
                }
            }
            ctx.emit_lowering_warning(
                m.span,
                &m.attrs,
                OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
                "unused [@tail_mod_cons] attribute: function has no tail-modulo-cons constructor calls.",
            )?;
        }
    }

    let member_names: BTreeSet<&str> = members.iter().map(|m| m.name.as_str()).collect();
    for b in bindings {
        if has_tmc_attr(&b.attrs) {
            let is_extracted = single_pat_var_name(ctx.ast, b.pat)
                .is_some_and(|n| member_names.contains(n.as_str()));
            if !is_extracted {
                ctx.emit_lowering_warning(
                    b.span,
                    &b.attrs,
                    OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
                    "unused [@tail_mod_cons] attribute: binding is not a tail-modulo-cons function.",
                )?;
            }
        }
    }
    Ok(())
}

/// Emits the body of either `dps_sym` ([`TmcFunctionVariant::Dps`]) or `entry_sym` ([`TmcFunctionVariant::Entry`])
/// for one member of a TMC `let rec` group (or a non-TMC peer when `tmc_opt` is `None`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Captured [`SavedScope`].
/// * `members` - All [`GroupFnMember`]s in the `let rec` group.
/// * `member` - Target [`GroupFnMember`] to compile.
/// * `tmc_opt` - `Some((tmc_template, peer_meta, variant))` for TMC members, or `None` for non-TMC peers.
///
/// # Returns
/// Completed [`FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn compile_group_member_function(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    members: &[GroupFnMember],
    member: &GroupFnMember,
    tmc_opt: Option<(&ActiveTmcContext, &ActiveTmcPeer, TmcFunctionVariant)>,
) -> OlangResult<FunctionSpec> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let u_ty = MlirType::Hloml(HlomlType::Unit);
    let cap_cnt = saved.captures.len();
    let peer_cnt = members.len();
    let prefix_len = cap_cnt.saturating_add(peer_cnt);

    let (sym, arg_tys, out_ty) = match tmc_opt {
        Some((_, pm, TmcFunctionVariant::Dps)) => {
            (pm.dps_sym.clone(), pm.dps_arg_tys.clone(), u_ty)
        }
        Some((_, pm, TmcFunctionVariant::Entry)) => (
            pm.entry_sym.clone(),
            pm.entry_arg_tys.clone(),
            pm.entry_ret_ty,
        ),
        None => {
            let mut tys: Vec<MlirType> = saved.captures.iter().map(|(_, v)| v.ty).collect();
            tys.extend(std::iter::repeat_n(
                MlirType::Hloml(HlomlType::Closure),
                peer_cnt,
            ));
            tys.extend_from_slice(&member.eff_param_tys);
            (member.entry_sym.clone(), tys, member.ret_ty)
        }
    };

    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[out_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);

    let entry_prefix: Vec<SsaVal> = entry.iter().take(prefix_len).copied().collect();
    ctx.rec_peers.clear();
    for (m, &pv) in members.iter().zip(entry.iter().skip(cap_cnt)) {
        ctx.val_env.insert(m.name.clone(), pv);
        if m.direct_info.1 == DirectEntryEligibility::Eligible && m.direct_info.0.is_empty() {
            ctx.rec_peers.insert(
                m.name.clone(),
                DirectRecPeer {
                    sym: m.entry_sym.clone(),
                    prefix_args: entry_prefix.clone(),
                    arity: m.eff_param_tys.len(),
                    ret_ty: m.ret_ty,
                },
            );
        }
    }

    let fallback_cl = entry
        .get(cap_cnt)
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: v_ty });
    let param_start = if let Some((tmc_t, _, variant)) = tmc_opt {
        let mut active = tmc_t.clone();
        active.entry_prefix_args.clone_from(&entry_prefix);
        active.dps_prefix_args = entry_prefix;
        if variant == TmcFunctionVariant::Dps {
            let dst_blk = entry.get(prefix_len).copied().unwrap_or(fallback_cl);
            let dst_idx = entry
                .get(prefix_len.saturating_add(1))
                .copied()
                .unwrap_or(fallback_cl);
            active.dst = Some((dst_blk, dst_idx));
            ctx.active_tmc = Some(active);
            prefix_len.saturating_add(2)
        } else {
            active.dst = None;
            ctx.active_tmc = Some(active);
            prefix_len
        }
    } else {
        prefix_len
    };

    bind_runtime_func_params(
        ctx,
        &mut sub_fb,
        &member.params,
        &entry,
        param_start,
        member.span,
    )?;
    let raw_out = match &member.body {
        TmcBody::Expr(eid) => lower_expr(ctx, &mut sub_fb, *eid)?,
        TmcBody::Cases(arms) => {
            let scrut = entry.last().copied().unwrap_or(fallback_cl);
            compile_value_arms(
                ctx,
                &mut sub_fb,
                ScrutineeSpec {
                    val: scrut,
                    sem_ty: None,
                },
                arms,
                out_ty,
                member.span,
            )?
        }
    };
    ctx.active_tmc = None;
    let coerced = sub_fb.hloml().coerce_to(raw_out, out_ty);
    sub_fb.func_return(&[coerced]);
    Ok(sub_fb.finish())
}

/// Attempts to lower a single- or multi-binding `let[@tail_mod_cons] rec` SCC into constant-stack DPS form,
/// emitting Warning 71 / Warning 72 diagnostics on non-transformable or tailcall-breaking sites.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `bindings` - Recursive [`LetBinding`] slice.
///
/// # Returns
/// `Ok(Some(exported_names))` when `>= 1` TMC member was lowered to DPS form, or `Ok(None)` to fall back to standard `let rec`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST/lowering failure or fatal-promoted W71/W72 diagnostics.
pub fn try_lower_tmc_rec_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bindings: &[LetBinding],
) -> OlangResult<Option<Vec<String>>> {
    if !bindings.iter().any(|b| has_tmc_attr(&b.attrs)) {
        return Ok(None);
    }
    let all_peer_names: BTreeSet<String> = bindings
        .iter()
        .filter_map(|b| single_pat_var_name(ctx.ast, b.pat))
        .collect();

    let mut members = Vec::with_capacity(bindings.len());
    let mut has_non_fn_binding = false;
    for b in bindings {
        if let Some(m) = extract_group_fn_member(ctx, b, &all_peer_names)? {
            members.push(m);
        } else {
            has_non_fn_binding = true;
        }
    }

    let active_tmc = if has_non_fn_binding {
        BTreeSet::new()
    } else {
        compute_productive_tmc_set(ctx, &members, &all_peer_names)
    };
    emit_rejected_tmc_warnings(ctx, bindings, &members, &active_tmc, &all_peer_names)?;
    if active_tmc.is_empty() {
        return Ok(None);
    }

    let active_peer_specs: BTreeMap<String, Vec<ClosureParamSpec>> = members
        .iter()
        .filter(|m| active_tmc.contains(&m.name))
        .map(|m| (m.name.clone(), m.param_specs.clone()))
        .collect();
    for m in members.iter().filter(|m| active_tmc.contains(&m.name)) {
        emit_active_member_w72_warnings(ctx, m, &active_peer_specs, &all_peer_names)?;
    }

    emit_compiled_tmc_scc_group(ctx, fb, &members, &active_tmc, &all_peer_names)
}

/// Compiles all DPS companions and entry functions for `members` and binds `make_rec_closures` in `ctx`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `members` - All [`GroupFnMember`]s in the `let rec` group.
/// * `active_tmc` - Surviving productive TMC member names.
/// * `all_peer_names` - All peer names in the `let rec` group.
///
/// # Returns
/// `Ok(Some(exported_names))`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn emit_compiled_tmc_scc_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    members: &[GroupFnMember],
    active_tmc: &BTreeSet<String>,
    all_peer_names: &BTreeSet<String>,
) -> OlangResult<Option<Vec<String>>> {
    let mut shared_free = BTreeSet::new();
    for m in members {
        ctx.fn_params.insert(m.name.clone(), m.param_specs.clone());
        let mut bset = all_peer_names.clone();
        scan_params_free_vars(ctx.ast, &m.params, &mut bset, &mut shared_free)?;
        match &m.body {
            TmcBody::Expr(eid) => scan_expr_free_vars(ctx.ast, *eid, &mut bset, &mut shared_free)?,
            TmcBody::Cases(arms) => {
                scan_arms_free_vars(ctx.ast, arms, all_peer_names, &mut shared_free)?;
            }
        }
    }

    let saved = SavedScope::capture(ctx, Some(&shared_free));
    let outer_caps = saved.outer_capture_vals();
    let mut peers_map = build_active_tmc_peers_map(ctx, members, active_tmc, &outer_caps);

    let is_sole_zero_cap = members.len() == 1 && outer_caps.is_empty();
    let peers_snapshot = peers_map.clone();
    for m in members {
        let Some(pm) = peers_map.get_mut(&m.name) else {
            continue;
        };
        let tmc_ctx = ActiveTmcContext {
            fn_name: m.name.clone(),
            all_peer_names: all_peer_names.clone(),
            peers: peers_snapshot.clone(),
            entry_prefix_args: Vec::new(),
            dps_prefix_args: Vec::new(),
            entry_ret_ty: m.ret_ty,
            dst: None,
            all_tail_ids: m.all_tail.clone(),
            leaf_tail_ids: m.leaf_tail.clone(),
        };
        let dps_mode = Some((&tmc_ctx, &*pm, TmcFunctionVariant::Dps));
        let mut dps_spec = compile_group_member_function(ctx, &saved, members, m, dps_mode)?;
        if is_sole_zero_cap
            && let Some(stripped) = try_synthesize_direct_rec_fn(&dps_spec, &pm.dps_sym)
        {
            pm.dps_arg_tys.clone_from(&stripped.arg_types);
            dps_spec = stripped;
        }
        ctx.register_finished_fn(dps_spec, m.span);
    }

    let mut entry_specs = Vec::with_capacity(members.len());
    for m in members {
        let spec = if let Some(pm) = peers_map.get(&m.name) {
            let tmc_ctx = ActiveTmcContext {
                fn_name: m.name.clone(),
                all_peer_names: all_peer_names.clone(),
                peers: peers_map.clone(),
                entry_prefix_args: Vec::new(),
                dps_prefix_args: Vec::new(),
                entry_ret_ty: m.ret_ty,
                dst: None,
                all_tail_ids: m.all_tail.clone(),
                leaf_tail_ids: m.leaf_tail.clone(),
            };
            let entry_mode = Some((&tmc_ctx, pm, TmcFunctionVariant::Entry));
            compile_group_member_function(ctx, &saved, members, m, entry_mode)?
        } else {
            compile_group_member_function(ctx, &saved, members, m, None)?
        };
        ctx.register_finished_fn(spec.clone(), m.span);
        entry_specs.push(spec);
    }
    saved.restore(ctx);

    Ok(Some(register_group_closures_and_direct_entry(
        ctx,
        fb,
        members,
        &entry_specs,
        &outer_caps,
    )))
}

/// Pre-mints [`ActiveTmcPeer`] DPS symbols and argument signatures for all active TMC members.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `members` - All [`GroupFnMember`]s in the `let rec` group.
/// * `active_tmc` - Surviving productive TMC member names.
/// * `outer_caps` - Captured outer environment [`SsaVal`]s.
///
/// # Returns
/// Map from active TMC member name to its [`ActiveTmcPeer`] descriptor.
fn build_active_tmc_peers_map(
    ctx: &mut LowerCtx<'_>,
    members: &[GroupFnMember],
    active_tmc: &BTreeSet<String>,
    outer_caps: &[SsaVal],
) -> BTreeMap<String, ActiveTmcPeer> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let i_ty = MlirType::Hloml(HlomlType::Int);
    let mut prefix_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    prefix_tys.extend(std::iter::repeat_n(
        MlirType::Hloml(HlomlType::Closure),
        members.len(),
    ));
    let mut peers_map = BTreeMap::new();
    for m in members.iter().filter(|m| active_tmc.contains(&m.name)) {
        let dps_sym = ctx.fresh_symbol(&format!("tmc_dps_{}", m.name));
        let mut entry_arg_tys = prefix_tys.clone();
        entry_arg_tys.extend_from_slice(&m.eff_param_tys);
        let mut dps_arg_tys = prefix_tys.clone();
        dps_arg_tys.push(v_ty);
        dps_arg_tys.push(i_ty);
        dps_arg_tys.extend_from_slice(&m.eff_param_tys);
        peers_map.insert(
            m.name.clone(),
            ActiveTmcPeer {
                param_specs: m.param_specs.clone(),
                entry_sym: m.entry_sym.clone(),
                dps_sym,
                entry_arg_tys,
                dps_arg_tys,
                entry_ret_ty: m.ret_ty,
            },
        );
    }
    peers_map
}

/// Allocates `make_rec_closures` for `members` and registers a `_direct` (+ optional `$unboxed`) zero-capture entry for eligible singletons.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `members` - [`GroupFnMember`] slice.
/// * `entry_specs` - Compiled entry [`FunctionSpec`]s parallel to `members`.
/// * `outer_caps` - Captured outer environment [`SsaVal`]s.
///
/// # Returns
/// Ordered exported binding names.
fn register_group_closures_and_direct_entry(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    members: &[GroupFnMember],
    entry_specs: &[FunctionSpec],
    outer_caps: &[SsaVal],
) -> Vec<String> {
    let entry_syms: Vec<String> = members.iter().map(|m| m.entry_sym.clone()).collect();
    let rec_closures = fb.hloml().make_rec_closures(&entry_syms, outer_caps);
    let mut exported = Vec::with_capacity(members.len());
    for (m, &cl_val) in members.iter().zip(rec_closures.iter()) {
        ctx.val_env.insert(m.name.clone(), cl_val);
        exported.push(m.name.clone());
    }

    if let ([m], [entry_spec]) = (members, entry_specs)
        && outer_caps.is_empty()
        && m.direct_info.1 == DirectEntryEligibility::Eligible
    {
        let direct_sym = format!("{}_direct", m.entry_sym);
        if let Some(dspec) = try_synthesize_direct_rec_fn(entry_spec, &direct_sym) {
            let param_tys = dspec.arg_types.clone();
            let worker_sym = format!("{direct_sym}$unboxed");
            let unboxed_worker = if let Some((worker_spec, wrapper_spec)) =
                try_build_unboxed_worker_spec(
                    &dspec,
                    &worker_sym,
                    &m.sem_param_tys,
                    SymbolVisibility::Private,
                ) {
                let wtys = worker_spec.arg_types.clone();
                ctx.module_builder.add_function(worker_spec);
                ctx.module_builder.add_function(wrapper_spec);
                Some((worker_sym, wtys))
            } else {
                ctx.module_builder.add_function(dspec);
                None
            };
            let z = ZeroCapFn {
                sym: direct_sym,
                leading_opt_labels: m.direct_info.0.clone(),
                semantic_param_tys: m.sem_param_tys.clone(),
                param_tys,
                ret_ty: m.ret_ty,
                eligibility: DirectEntryEligibility::Eligible,
                defining_ssa_id: ctx.val_env.get(&m.name).map(|v| v.id),
                unboxed_worker,
            };
            if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
                let qual_key = format!("{}.{}", ctx.active_mod_prefix.join("."), m.name);
                ctx.nested_zero_cap_fns.insert(qual_key, z.clone());
            }
            ctx.zero_cap_fns.insert(m.name.clone(), z);
        }
    }
    exported
}
