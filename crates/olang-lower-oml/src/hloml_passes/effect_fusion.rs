// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Local deep/shallow algebraic effect handler classification and zero-fiber SSA block fusion.

use super::closure_devirt::collapse_trivial_jump_chains;
use super::const_fold_dce::{
    EffcParamLayout, EffcPathState, extract_effc_param_layout, inline_helpers_for_effect_body,
    is_effect_free_callee, is_opaque_effect_op, verify_effc_k_and_performs,
};
use super::escape_stack_alloc::collect_backedge_block_edges;
use super::inliner_and_partials::{
    clone_mapped_non_return_op, fn_contains_generic_op, preallocate_cloned_ssa_map,
    split_block_ops_around_index,
};
use super::{
    coerce_hloml_val, collect_mutated_ssa_ids, eliminate_dead_pure_ops, find_attr,
    fold_pack_unpack_and_box_in_fn, hloml_op_at, prescan_immutable_fn_defs,
};
use crate::sroa_refs::block_idx_usize;
use crate::sroa_refs::remove_unreachable_blocks;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::EffectFusionKind;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Collects `Option::None` tag-0 SSA IDs in `effc_fn` (`const_int(0)` or `construct_adt(const_0)`).
///
/// # Arguments
/// * `effc_fn` - Effect-clause [`FunctionSpec`].
/// * `int_consts` - `!hloml.int` constant map.
///
/// # Returns
/// Set of SSA IDs representing `None`.
pub(super) fn collect_effc_none_ids(
    effc_fn: &FunctionSpec,
    int_consts: &BTreeMap<u32, i64>,
) -> BTreeSet<u32> {
    let mut none_ids: BTreeSet<u32> = int_consts
        .iter()
        .filter_map(|(&cid, &val)| (val == 0).then_some(cid))
        .collect();
    for blk in &effc_fn.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "hloml.construct_adt"
                && operands.len() == 1
                && int_consts.get(&hloml_op_at(operands, 0).id) == Some(&0)
            {
                none_ids.insert(hloml_op_at(results, 0).id);
            }
        }
    }
    none_ids
}

/// Checks whether `op` is a valid tail-wrapping op (`box_val`/`unbox_val` or `Some(tail)` ADT).
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Operation operands.
/// * `tail_id` - Expected tail SSA ID.
/// * `ret_types` - Return types of `effc_fn` (`Option` encoding when `[!hloml.adt]`).
/// * `int_consts` - `!hloml.int` constant map.
///
/// # Returns
/// `true` if `op` wraps `tail_id` without side effects.
pub(super) fn is_effc_tail_wrapper_op(
    op_name: &str,
    operands: &[SsaVal],
    tail_id: u32,
    ret_types: &[MlirType],
    int_consts: &BTreeMap<u32, i64>,
) -> bool {
    ((op_name == "hloml.box_val" || op_name == "hloml.unbox_val")
        && hloml_op_at(operands, 0).id == tail_id)
        || (ret_types == [MlirType::Hloml(HlomlType::Adt)]
            && op_name == "hloml.construct_adt"
            && operands.len() == 2
            && int_consts.get(&hloml_op_at(operands, 0).id) == Some(&1)
            && hloml_op_at(operands, 1).id == tail_id)
}

/// Verifies every DAG path from block `0` to `FuncReturn` in `effc_fn` is one-shot tail-resumptive.
///
/// # Arguments
/// * `effc_fn` - Acyclic, reachability-pruned `effc_fn`.
/// * `int_consts` - Pre-scanned `!hloml.int` constant map for `effc_fn`.
///
/// # Returns
/// `true` if every matched path ends in tail `continue_deep`, `discontinue_deep`, or `raise`,
/// and any unmatched path returns `Option::None`.
pub(super) fn verify_effc_tail_paths(
    effc_fn: &FunctionSpec,
    int_consts: &BTreeMap<u32, i64>,
) -> bool {
    let returns_adt = effc_fn.ret_types == [MlirType::Hloml(HlomlType::Adt)];
    let none_ids = collect_effc_none_ids(effc_fn, int_consts);
    let mut saw_action = false;
    let mut worklist: Vec<(usize, EffcPathState)> = vec![(0, EffcPathState::NoneYet)];

    while let Some((b_idx, mut state)) = worklist.pop() {
        let blk_ops: &[OpKind] = effc_fn.blocks.get(b_idx).map_or(&[], |b| b.ops.as_slice());
        for op in blk_ops {
            match state {
                EffcPathState::NoneYet => match op {
                    OpKind::Generic {
                        op_name, results, ..
                    } => {
                        if op_name == "hloml.continue_deep" {
                            saw_action = true;
                            state = EffcPathState::TailResumed(hloml_op_at(results, 0).id);
                        } else if op_name == "hloml.discontinue_deep" || op_name == "hloml.raise" {
                            saw_action = true;
                            state = EffcPathState::Aborted;
                        }
                    }
                    OpKind::FuncCall { .. } => {}
                    OpKind::CfBr { dest, .. } => {
                        worklist.push((block_idx_usize(*dest), EffcPathState::NoneYet));
                    }
                    OpKind::CfCondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        worklist.push((block_idx_usize(*true_dest), EffcPathState::NoneYet));
                        worklist.push((block_idx_usize(*false_dest), EffcPathState::NoneYet));
                    }
                    OpKind::CfSwitch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        worklist.push((block_idx_usize(*default_dest), EffcPathState::NoneYet));
                        for (_, c_dest, _) in cases {
                            worklist.push((block_idx_usize(*c_dest), EffcPathState::NoneYet));
                        }
                    }
                    OpKind::FuncReturn { operands } => {
                        if !returns_adt || !none_ids.contains(&hloml_op_at(operands, 0).id) {
                            return false;
                        }
                    }
                },
                EffcPathState::TailResumed(tail_id) => {
                    if !advance_effc_tail_resumed_op(
                        effc_fn,
                        op,
                        tail_id,
                        int_consts,
                        &mut state,
                        &mut worklist,
                    ) {
                        return false;
                    }
                }
                EffcPathState::Aborted => match op {
                    OpKind::Generic { op_name, .. } => {
                        if op_name == "hloml.continue_deep" || op_name == "hloml.discontinue_deep" {
                            return false;
                        }
                    }
                    OpKind::CfBr { dest, .. } => {
                        worklist.push((block_idx_usize(*dest), EffcPathState::Aborted));
                    }
                    OpKind::FuncReturn { .. } => {}
                    OpKind::FuncCall { .. } | OpKind::CfCondBr { .. } | OpKind::CfSwitch { .. } => {
                        return false;
                    }
                },
            }
        }
    }
    saw_action
}

/// Advances [`EffcPathState::TailResumed`] across one post-resume instruction in `effc_fn`.
///
/// # Arguments
/// * `effc_fn` - Inspected `effc_fn` [`FunctionSpec`].
/// * `op` - Current instruction [`OpKind`].
/// * `tail_id` - Active tail-resumed SSA value ID.
/// * `int_consts` - Pre-scanned integer constant map.
/// * `state` - Mutable path state updated on pure wrapper ops.
/// * `worklist` - Mutable DFS worklist receiving forwarded `cf.br` successors.
///
/// # Returns
/// `true` if `op` preserves tail-resumptiveness, `false` otherwise.
pub(super) fn advance_effc_tail_resumed_op(
    effc_fn: &FunctionSpec,
    op: &OpKind,
    tail_id: u32,
    int_consts: &BTreeMap<u32, i64>,
    state: &mut EffcPathState,
    worklist: &mut Vec<(usize, EffcPathState)>,
) -> bool {
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            ..
        } => {
            if is_effc_tail_wrapper_op(op_name, operands, tail_id, &effc_fn.ret_types, int_consts) {
                *state = EffcPathState::TailResumed(hloml_op_at(results, 0).id);
                true
            } else {
                op_name == "arith.constant" || op_name == "hloml.const_int"
            }
        }
        OpKind::CfBr { dest, args } => {
            let d_idx = block_idx_usize(*dest);
            let dst_args: &[SsaVal] = effc_fn.blocks.get(d_idx).map_or(&[], |b| b.args.as_slice());
            if args.len() != 1 || hloml_op_at(args, 0).id != tail_id {
                return false;
            }
            worklist.push((
                d_idx,
                EffcPathState::TailResumed(hloml_op_at(dst_args, 0).id),
            ));
            true
        }
        OpKind::FuncReturn { operands } => hloml_op_at(operands, 0).id == tail_id,
        OpKind::FuncCall { .. } | OpKind::CfCondBr { .. } | OpKind::CfSwitch { .. } => false,
    }
}

/// Classifies a deep effect handler `(body_fn, effc_fn)` into an [`EffectFusionKind`].
///
/// Returns:
/// - [`EffectFusionKind::EffectFreeBody`] when `body_fn` (after inlining small local helpers)
///   contains zero `hloml.perform` ops and zero effectful calls;
/// - [`EffectFusionKind::OneShotTailResumptive`] when `effc_fn` is an acyclic single- or
///   multi-block handler whose continuation `k` never escapes and every matched arm terminates
///   in tail-resumptive `hloml.continue_deep` or aborting `discontinue_deep`/`raise`;
/// - [`EffectFusionKind::GeneralFiber`] otherwise.
///
/// # Arguments
/// * `body_fn` - Handler body [`FunctionSpec`].
/// * `effc_fn` - Effect dispatcher [`FunctionSpec`].
/// * `module_fns` - Symbol table of defined functions in the module.
///
/// # Returns
/// Validated [`EffectFusionKind`] classification.
#[must_use]
pub fn classify_effect_handler_region(
    body_fn: &FunctionSpec,
    effc_fn: &FunctionSpec,
    module_fns: &BTreeMap<String, FunctionSpec>,
) -> EffectFusionKind {
    if body_fn.blocks.is_empty() || body_fn.ret_types.len() != 1 {
        return EffectFusionKind::GeneralFiber;
    }
    let expanded_body = inline_helpers_for_effect_body(body_fn, module_fns);
    let mut has_perform = false;
    for blk in &expanded_body.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { op_name, .. } => {
                    if op_name == "hloml.perform" {
                        has_perform = true;
                    } else if is_opaque_effect_op(op_name) {
                        return EffectFusionKind::GeneralFiber;
                    }
                }
                OpKind::FuncCall { callee, .. } => {
                    if !is_effect_free_callee(callee, module_fns) {
                        return EffectFusionKind::GeneralFiber;
                    }
                }
                OpKind::FuncReturn { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. } => {}
            }
        }
    }
    if !has_perform {
        return EffectFusionKind::EffectFreeBody;
    }

    if effc_fn.blocks.is_empty() || effc_fn.ret_types.len() != 1 {
        return EffectFusionKind::GeneralFiber;
    }
    let mut effc_clean = effc_fn.clone();
    remove_unreachable_blocks(&mut effc_clean);
    if !collect_backedge_block_edges(&effc_clean).is_empty() {
        return EffectFusionKind::GeneralFiber;
    }

    let mutated = collect_mutated_ssa_ids(&effc_clean);
    let (_, int_consts, _, _) = prescan_immutable_fn_defs(&effc_clean, &mutated);
    let Some(layout) = extract_effc_param_layout(&effc_clean, &int_consts) else {
        return EffectFusionKind::GeneralFiber;
    };
    let (eff_ids, k_ids) = match &layout {
        EffcParamLayout::Direct { eff_id, k_id, .. } => {
            (BTreeSet::from([*eff_id]), BTreeSet::from([*k_id]))
        }
        EffcParamLayout::TuplePair { eff_ids, k_ids, .. } => (eff_ids.clone(), k_ids.clone()),
    };

    if !verify_effc_k_and_performs(&effc_clean, &eff_ids, &k_ids)
        || !verify_effc_tail_paths(&effc_clean, &int_consts)
    {
        return EffectFusionKind::GeneralFiber;
    }
    EffectFusionKind::OneShotTailResumptive
}

/// Validated handler closures and call-site operands for a fusible `hloml.match_with_deep`.
pub(super) struct ResolvedHandlerSite<'a> {
    /// `(blk_idx, op_idx)` of `hloml.match_with_deep` in the caller.
    pub(super) site: (usize, usize),
    /// Initial argument [`SsaVal`] passed to `body_fn`.
    pub(super) init_arg: SsaVal,
    /// Destination result [`SsaVal`] of `hloml.match_with_deep`.
    pub(super) match_res: SsaVal,
    /// Helper-expanded body [`FunctionSpec`] and its captured environment operands.
    pub(super) body: (FunctionSpec, Vec<SsaVal>),
    /// Return-clause [`FunctionSpec`] and its captured environment operands.
    pub(super) retc: (&'a FunctionSpec, Vec<SsaVal>),
    /// Optional exception-clause [`FunctionSpec`] and its captured environment operands.
    pub(super) exnc: Option<(&'a FunctionSpec, Vec<SsaVal>)>,
}

/// Builds a 1-parameter `retc` or `exnc` trampoline [`BlockSpec`] jumping to `after_match_id`.
///
/// # Arguments
/// * `clause` - `(clause_fn, clause_caps)` pair.
/// * `param_ty` - Incoming block argument [`MlirType`].
/// * `after_match` - `(after_match_id, match_res_ty)` target.
/// * `next_ssa` - Mutable caller SSA counter.
///
/// # Returns
/// Constructed [`BlockSpec`].
pub(super) fn build_clause_trampoline_block(
    clause: (&FunctionSpec, &[SsaVal]),
    param_ty: MlirType,
    after_match: (BlockId, MlirType),
    next_ssa: &mut u32,
) -> BlockSpec {
    let (clause_fn, clause_caps) = clause;
    let (after_id, match_ty) = after_match;
    let param = SsaVal {
        id: *next_ssa,
        ty: param_ty,
    };
    *next_ssa = next_ssa.saturating_add(1);
    let mut ops = Vec::new();
    let ans = emit_inlined_retc_call(clause_fn, clause_caps, param, match_ty, next_ssa, &mut ops);
    ops.push(OpKind::CfBr {
        dest: after_id,
        args: vec![ans],
    });
    BlockSpec {
        args: vec![param],
        ops,
    }
}

/// Clones a single basic block of `expanded_body` into the caller handler region.
///
/// # Arguments
/// * `b_blk` - Source body [`BlockSpec`].
/// * `ssa_map` - SSA remapping table.
/// * `blk_remap` - Block ID remapping table.
/// * `retc_target` - `(retc_blk_id, body_ret_ty)` normal-return jump target.
/// * `exnc_info` - Optional `(exnc_blk_id, exnc_param_ty)` `hloml.raise` jump target.
/// * `next_ssa` - Mutable caller SSA counter.
///
/// # Returns
/// Cloned [`BlockSpec`].
pub(super) fn clone_single_handler_body_block(
    b_blk: &BlockSpec,
    ssa_map: &BTreeMap<u32, SsaVal>,
    blk_remap: &BTreeMap<u32, BlockId>,
    retc_target: (BlockId, MlirType),
    exnc_info: Option<(BlockId, MlirType)>,
    next_ssa: &mut u32,
) -> BlockSpec {
    let (retc_blk_id, body_ret_ty) = retc_target;
    let mapped_args: Vec<SsaVal> = b_blk
        .args
        .iter()
        .map(|a| ssa_map.get(&a.id).copied().unwrap_or(*a))
        .collect();
    let mut mapped_ops = Vec::with_capacity(b_blk.ops.len());
    for b_op in &b_blk.ops {
        if let Some((exn_id, exn_pty)) = exnc_info
            && let OpKind::Generic {
                op_name, operands, ..
            } = b_op
            && op_name == "hloml.raise"
        {
            let raw_exn = hloml_op_at(operands, 0);
            let raised = ssa_map.get(&raw_exn.id).copied().unwrap_or(raw_exn);
            let coerced = coerce_hloml_val(raised, exn_pty, next_ssa, &mut mapped_ops);
            mapped_ops.push(OpKind::CfBr {
                dest: exn_id,
                args: vec![coerced],
            });
            break;
        }
        match clone_mapped_non_return_op(b_op, ssa_map, blk_remap) {
            Ok(cloned_op) => mapped_ops.push(cloned_op),
            Err(operands) => {
                let raw_ret = hloml_op_at(operands, 0);
                let mapped_ret = ssa_map.get(&raw_ret.id).copied().unwrap_or(raw_ret);
                let rv = coerce_hloml_val(mapped_ret, body_ret_ty, next_ssa, &mut mapped_ops);
                mapped_ops.push(OpKind::CfBr {
                    dest: retc_blk_id,
                    args: vec![rv],
                });
            }
        }
    }
    BlockSpec {
        args: mapped_args,
        ops: mapped_ops,
    }
}

/// Clones `expanded_body` into `caller`, wiring `FuncReturn` to `retc` (and `hloml.raise` to `exnc`).
///
/// # Arguments
/// * `caller` - Mutable caller [`FunctionSpec`].
/// * `resolved` - [`ResolvedHandlerSite`] metadata.
/// * `wire_exnc` - Optional exception block wiring request (`Some((exnc_fn, exnc_caps))` when needed).
///
/// # Returns
/// Tuple `(body_block_indices, optional_exnc_block_and_param_ty, after_match_block_id)`.
pub(super) fn splice_handler_body_into_caller(
    caller: &mut FunctionSpec,
    resolved: &ResolvedHandlerSite<'_>,
    wire_exnc: Option<(&FunctionSpec, &[SsaVal])>,
) -> (BTreeSet<usize>, Option<(BlockId, MlirType)>, BlockId) {
    let (blk_idx, _) = resolved.site;
    let (expanded_body, body_caps) = &resolved.body;
    let (retc_fn, retc_caps) = &resolved.retc;
    let (mut pre_ops, post_ops) = split_block_ops_around_index(caller, resolved.site);

    let mut next_ssa = caller.num_ssa_vals;
    let ssa_map = preallocate_cloned_ssa_map(expanded_body, &mut next_ssa);
    let base_blk = u32::try_from(caller.blocks.len()).unwrap_or(u32::MAX);
    let body_cnt = u32::try_from(expanded_body.blocks.len()).unwrap_or(0);
    let retc_blk_id = BlockId::new(base_blk.saturating_add(body_cnt));
    let exnc_blk_id = BlockId::new(base_blk.saturating_add(body_cnt).saturating_add(1));
    let after_match_id = BlockId::new(
        base_blk
            .saturating_add(body_cnt)
            .saturating_add(1)
            .saturating_add(u32::from(wire_exnc.is_some())),
    );

    let mut blk_remap = BTreeMap::new();
    let mut body_indices = BTreeSet::new();
    for i in 0..body_cnt {
        let abs = base_blk.saturating_add(i);
        blk_remap.insert(i, BlockId::new(abs));
        body_indices.insert(usize::try_from(abs).unwrap_or(usize::MAX));
    }

    let mut entry_vals: Vec<SsaVal> = body_caps
        .iter()
        .zip(expanded_body.arg_types.iter())
        .map(|(&cap_v, &pty)| coerce_hloml_val(cap_v, pty, &mut next_ssa, &mut pre_ops))
        .collect();
    let init_pty = expanded_body
        .arg_types
        .get(body_caps.len())
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    entry_vals.push(coerce_hloml_val(
        resolved.init_arg,
        init_pty,
        &mut next_ssa,
        &mut pre_ops,
    ));
    pre_ops.push(OpKind::CfBr {
        dest: BlockId::new(base_blk),
        args: entry_vals,
    });
    let _ = caller.blocks.get_mut(blk_idx).map(|hb| hb.ops = pre_ops);

    let exnc_info = wire_exnc.map(|(exnc_fn, exnc_caps)| {
        let pty = exnc_fn
            .arg_types
            .get(exnc_caps.len())
            .copied()
            .unwrap_or(MlirType::Hloml(HlomlType::Val));
        (exnc_blk_id, pty)
    });
    let body_ret_ty = expanded_body
        .ret_types
        .first()
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));

    let mut new_blocks: Vec<BlockSpec> = expanded_body
        .blocks
        .iter()
        .map(|b_blk| {
            clone_single_handler_body_block(
                b_blk,
                &ssa_map,
                &blk_remap,
                (retc_blk_id, body_ret_ty),
                exnc_info,
                &mut next_ssa,
            )
        })
        .collect();

    new_blocks.push(build_clause_trampoline_block(
        (retc_fn, retc_caps),
        body_ret_ty,
        (after_match_id, resolved.match_res.ty),
        &mut next_ssa,
    ));
    if let Some(((exnc_fn, exnc_caps), (_, exn_pty))) = wire_exnc.zip(exnc_info) {
        new_blocks.push(build_clause_trampoline_block(
            (exnc_fn, exnc_caps),
            exn_pty,
            (after_match_id, resolved.match_res.ty),
            &mut next_ssa,
        ));
    }
    new_blocks.push(BlockSpec {
        args: vec![resolved.match_res],
        ops: post_ops,
    });
    caller.blocks.append(&mut new_blocks);
    caller.num_ssa_vals = next_ssa;
    (body_indices, exnc_info, after_match_id)
}

/// Elides an [`EffectFusionKind::EffectFreeBody`] `hloml.match_with_deep` without fiber allocation.
///
/// Inlines `body_fn` directly into `caller`, forwarding normal returns to `retc` and wiring `exnc`
/// only when `body_fn` contains `hloml.raise`.
///
/// # Arguments
/// * `caller` - Mutable caller [`FunctionSpec`].
/// * `resolved` - Validated [`ResolvedHandlerSite`].
///
/// # Returns
/// `true` if the handler was elided, or `false` if `body_fn` contains `hloml.raise` with an unresolvable `exnc`.
pub(super) fn elide_effect_free_handler(
    caller: &mut FunctionSpec,
    resolved: &ResolvedHandlerSite<'_>,
) -> bool {
    let body_has_raise = fn_contains_generic_op(&resolved.body.0, "hloml.raise");
    let wire_exnc = if body_has_raise {
        let Some((exnc_fn, exnc_caps)) = &resolved.exnc else {
            return false;
        };
        Some((*exnc_fn, exnc_caps.as_slice()))
    } else {
        None
    };
    let _ = splice_handler_body_into_caller(caller, resolved, wire_exnc);
    collapse_trivial_jump_chains(caller);
    true
}

/// Jump targets for cloning an `effc_fn` tag-dispatch DAG at a single `hloml.perform` site.
pub(super) struct EffcCloneTargets {
    /// Performed `!hloml.effect` [`SsaVal`] in caller SSA space.
    pub(super) eff_val: SsaVal,
    /// Expected result [`MlirType`] of the split `hloml.perform`.
    pub(super) perf_res_ty: MlirType,
    /// `^resume(%resumed_val)` continuation block ID.
    pub(super) resume_id: BlockId,
    /// Optional `(exnc_blk_id, exnc_param_ty)` for `hloml.discontinue_deep`.
    pub(super) exnc_target: Option<(BlockId, MlirType)>,
    /// `(after_match_id, match_res_ty)` for `hloml.raise` inside `effc_fn`.
    pub(super) after_match: (BlockId, MlirType),
}

/// Outcome of cloning a single operation inside an `effc_fn` basic block.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EffcOpCloneStep {
    /// Continue cloning subsequent operations in the block.
    ContinueBlock,
    /// Terminal jump emitted (`continue_deep`, `discontinue_deep`, or `raise`); stop cloning block.
    TerminateBlock,
}

/// Clones one [`OpKind`] inside `effc_clean`, rewriting `continue_deep`/`discontinue_deep`/`raise`/`None` returns.
///
/// # Arguments
/// * `e_op` - Source [`OpKind`] in `effc_clean`.
/// * `layout` - [`EffcParamLayout`] of `effc_clean`.
/// * `targets` - [`EffcCloneTargets`] jump targets.
/// * `ssa_map` - SSA remapping table.
/// * `blk_remap` - Block ID remapping table.
/// * `next_ssa` - Mutable caller SSA counter.
/// * `ops` - Output operation buffer of the cloned block.
///
/// # Returns
/// [`EffcOpCloneStep`] indicating whether subsequent ops in this block should be skipped.
pub(super) fn clone_single_effc_op(
    e_op: &OpKind,
    layout: &EffcParamLayout,
    targets: &EffcCloneTargets,
    ssa_map: &BTreeMap<u32, SsaVal>,
    blk_remap: &BTreeMap<u32, BlockId>,
    next_ssa: &mut u32,
    ops: &mut Vec<OpKind>,
) -> EffcOpCloneStep {
    let mv = |v: SsaVal| ssa_map.get(&v.id).copied().unwrap_or(v);
    match e_op {
        OpKind::Generic {
            op_name,
            operands,
            attrs,
            ..
        } => {
            if let EffcParamLayout::TuplePair { pair_id, .. } = layout
                && op_name == "hloml.project_field"
                && hloml_op_at(operands, 0).id == *pair_id
            {
                return EffcOpCloneStep::ContinueBlock;
            }
            if op_name == "hloml.continue_deep" {
                let resumed = coerce_hloml_val(
                    mv(hloml_op_at(operands, 1)),
                    targets.perf_res_ty,
                    next_ssa,
                    ops,
                );
                ops.push(OpKind::CfBr {
                    dest: targets.resume_id,
                    args: vec![resumed],
                });
                return EffcOpCloneStep::TerminateBlock;
            }
            if let Some((exn_id, exn_pty)) = targets.exnc_target
                && op_name == "hloml.discontinue_deep"
            {
                let coerced_exn =
                    coerce_hloml_val(mv(hloml_op_at(operands, 1)), exn_pty, next_ssa, ops);
                ops.push(OpKind::CfBr {
                    dest: exn_id,
                    args: vec![coerced_exn],
                });
                return EffcOpCloneStep::TerminateBlock;
            }
            if op_name == "hloml.raise" {
                let (after_id, match_ty) = targets.after_match;
                let r_out = SsaVal {
                    id: *next_ssa,
                    ty: match_ty,
                };
                *next_ssa = next_ssa.saturating_add(1);
                ops.push(OpKind::Generic {
                    op_name: String::from("hloml.raise"),
                    operands: vec![mv(hloml_op_at(operands, 0))],
                    results: vec![r_out],
                    attrs: attrs.clone(),
                });
                ops.push(OpKind::CfBr {
                    dest: after_id,
                    args: vec![r_out],
                });
                return EffcOpCloneStep::TerminateBlock;
            }
            ops.extend(clone_mapped_non_return_op(e_op, ssa_map, blk_remap).ok());
            EffcOpCloneStep::ContinueBlock
        }
        OpKind::FuncReturn { .. } => {
            let coerced_eff = coerce_hloml_val(
                targets.eff_val,
                MlirType::Hloml(HlomlType::Effect),
                next_ssa,
                ops,
            );
            let fwd = SsaVal {
                id: *next_ssa,
                ty: targets.perf_res_ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            ops.push(OpKind::Generic {
                op_name: String::from("hloml.perform"),
                operands: vec![coerced_eff],
                results: vec![fwd],
                attrs: Vec::new(),
            });
            ops.push(OpKind::CfBr {
                dest: targets.resume_id,
                args: vec![fwd],
            });
            EffcOpCloneStep::TerminateBlock
        }
        OpKind::FuncCall { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. } => {
            ops.extend(clone_mapped_non_return_op(e_op, ssa_map, blk_remap).ok());
            EffcOpCloneStep::ContinueBlock
        }
    }
}

/// Clones `effc_clean` for a single `hloml.perform` site, rewriting `continue_deep` into direct `cf.br ^resume`.
///
/// # Arguments
/// * `effc_clean` - Reachability-pruned `effc` [`FunctionSpec`].
/// * `layout` - Validated [`EffcParamLayout`] of `effc_clean`.
/// * `effc_caps` - Captured environment values of `effc_clean`.
/// * `targets` - [`EffcCloneTargets`] block IDs and types.
/// * `base_effc_blk` - Starting `BlockId` slot where cloned `effc` blocks will be appended.
/// * `next_ssa` - Mutable caller SSA counter.
/// * `pre_ops` - Pre-perform caller block operations receiving entry argument coercions + `cf.br`.
///
/// # Returns
/// Cloned `effc` [`BlockSpec`]s ready to append onto `caller.blocks`.
pub(super) fn clone_effc_blocks_for_perform(
    effc_clean: &FunctionSpec,
    layout: &EffcParamLayout,
    effc_caps: &[SsaVal],
    targets: &EffcCloneTargets,
    base_effc_blk: u32,
    next_ssa: &mut u32,
    pre_ops: &mut Vec<OpKind>,
) -> Vec<BlockSpec> {
    let mut ssa_map = preallocate_cloned_ssa_map(effc_clean, next_ssa);
    let effc_cnt = u32::try_from(effc_clean.blocks.len()).unwrap_or(0);
    let blk_remap: BTreeMap<u32, BlockId> = (0..effc_cnt)
        .map(|i| (i, BlockId::new(base_effc_blk.saturating_add(i))))
        .collect();

    let mut entry_br_args = Vec::new();
    let mut entry_formal_args = Vec::new();
    for entry_blk in effc_clean.blocks.iter().take(1) {
        for (&cap_v, &param_v) in effc_caps.iter().zip(entry_blk.args.iter()) {
            entry_br_args.push(coerce_hloml_val(cap_v, param_v.ty, next_ssa, pre_ops));
            entry_formal_args.push(ssa_map.get(&param_v.id).copied().unwrap_or(param_v));
        }
        match layout {
            EffcParamLayout::Direct { num_caps, .. } => {
                let eff_param = hloml_op_at(&entry_blk.args, *num_caps);
                entry_br_args.push(coerce_hloml_val(
                    targets.eff_val,
                    eff_param.ty,
                    next_ssa,
                    pre_ops,
                ));
                entry_formal_args.push(ssa_map.get(&eff_param.id).copied().unwrap_or(eff_param));
            }
            EffcParamLayout::TuplePair { eff_ids, .. } => {
                let coerced_eff = coerce_hloml_val(
                    targets.eff_val,
                    MlirType::Hloml(HlomlType::Effect),
                    next_ssa,
                    pre_ops,
                );
                for &eid in eff_ids {
                    ssa_map.insert(eid, coerced_eff);
                }
            }
        }
    }
    pre_ops.push(OpKind::CfBr {
        dest: BlockId::new(base_effc_blk),
        args: entry_br_args,
    });

    let mut cloned = Vec::with_capacity(effc_clean.blocks.len());
    for (idx, e_blk) in effc_clean.blocks.iter().enumerate() {
        let blk_args = if idx == 0 {
            entry_formal_args.clone()
        } else {
            e_blk
                .args
                .iter()
                .map(|a| ssa_map.get(&a.id).copied().unwrap_or(*a))
                .collect()
        };
        let mut ops = Vec::with_capacity(e_blk.ops.len());
        for e_op in &e_blk.ops {
            if clone_single_effc_op(
                e_op, layout, targets, &ssa_map, &blk_remap, next_ssa, &mut ops,
            ) == EffcOpCloneStep::TerminateBlock
            {
                break;
            }
        }
        cloned.push(BlockSpec {
            args: blk_args,
            ops,
        });
    }
    cloned
}

/// Rewrites an [`EffectFusionKind::OneShotTailResumptive`] handler by splitting every `hloml.perform`
/// into direct jumps through cloned `effc_fn` tag-dispatch blocks and back to `^resume(%val)`.
///
/// # Arguments
/// * `caller` - Mutable caller [`FunctionSpec`].
/// * `resolved` - Validated [`ResolvedHandlerSite`].
/// * `effc` - Validated `(effc_fn, effc_caps)` pair.
///
/// # Returns
/// `true` if rewritten into direct handler jumps, or `false` if capture arity or `exnc` failed validation.
pub(super) fn rewrite_performs_to_direct_handler_jumps(
    caller: &mut FunctionSpec,
    resolved: &ResolvedHandlerSite<'_>,
    effc: (&FunctionSpec, &[SsaVal]),
) -> bool {
    let (effc_fn, effc_caps) = effc;
    let mut effc_clean = effc_fn.clone();
    remove_unreachable_blocks(&mut effc_clean);
    let mutated = collect_mutated_ssa_ids(&effc_clean);
    let (_, int_consts, _, _) = prescan_immutable_fn_defs(&effc_clean, &mutated);
    let fallback_layout = EffcParamLayout::Direct {
        num_caps: usize::MAX,
        eff_id: 0,
        k_id: 0,
    };
    let layout = extract_effc_param_layout(&effc_clean, &int_consts).unwrap_or(fallback_layout);
    if layout.num_caps() != effc_caps.len() {
        return false;
    }

    let needs_exnc = fn_contains_generic_op(&resolved.body.0, "hloml.raise")
        || fn_contains_generic_op(&effc_clean, "hloml.discontinue_deep");
    let wire_exnc = if needs_exnc {
        let Some((exnc_fn, exnc_caps)) = &resolved.exnc else {
            return false;
        };
        Some((*exnc_fn, exnc_caps.as_slice()))
    } else {
        None
    };

    let (mut body_indices, exnc_target, after_match_id) =
        splice_handler_body_into_caller(caller, resolved, wire_exnc);
    let mut next_ssa = caller.num_ssa_vals;

    loop {
        let mut perf_site: Option<(usize, usize, SsaVal, SsaVal)> = None;
        for &b_idx in &body_indices {
            let blk_ops: &[OpKind] = caller.blocks.get(b_idx).map_or(&[], |b| b.ops.as_slice());
            for (o_idx, op) in blk_ops.iter().enumerate() {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } = op
                    && op_name == "hloml.perform"
                {
                    perf_site = Some((
                        b_idx,
                        o_idx,
                        hloml_op_at(operands, 0),
                        hloml_op_at(results, 0),
                    ));
                    break;
                }
            }
            if perf_site.is_some() {
                break;
            }
        }

        let Some((b_idx, o_idx, eff_val, perf_res)) = perf_site else {
            break;
        };

        let (mut pre_ops, post_ops) = split_block_ops_around_index(caller, (b_idx, o_idx));
        let resume_idx = caller.blocks.len();
        let resume_id = BlockId::new(u32::try_from(resume_idx).unwrap_or(u32::MAX));
        let base_effc_blk = u32::try_from(resume_idx.saturating_add(1)).unwrap_or(u32::MAX);
        let targets = EffcCloneTargets {
            eff_val,
            perf_res_ty: perf_res.ty,
            resume_id,
            exnc_target,
            after_match: (after_match_id, resolved.match_res.ty),
        };
        let mut effc_blocks = clone_effc_blocks_for_perform(
            &effc_clean,
            &layout,
            effc_caps,
            &targets,
            base_effc_blk,
            &mut next_ssa,
            &mut pre_ops,
        );
        let _ = caller.blocks.get_mut(b_idx).map(|blk| blk.ops = pre_ops);
        caller.blocks.push(BlockSpec {
            args: vec![perf_res],
            ops: post_ops,
        });
        body_indices.insert(resume_idx);
        caller.blocks.append(&mut effc_blocks);
    }

    caller.num_ssa_vals = next_ssa;
    collapse_trivial_jump_chains(caller);
    true
}

/// Collects local `hloml.make_closure` definitions (`closure_ssa_id -> (callee_sym, captures)`) in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Closure symbol and capture map across all basic blocks of `fn_spec`.
pub(super) fn collect_local_closure_defs(
    fn_spec: &FunctionSpec,
) -> BTreeMap<u32, (String, Vec<SsaVal>)> {
    let mut closures = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
                && op_name == "hloml.make_closure"
                && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
            {
                closures.insert(hloml_op_at(results, 0).id, (sym.clone(), operands.clone()));
            }
        }
    }
    closures
}

/// Placeholder empty [`FunctionSpec`] passed when `effc` closure is external/dynamic during classification.
///
/// # Returns
/// Empty private [`FunctionSpec`] with zero blocks.
pub(super) const fn empty_placeholder_fn() -> FunctionSpec {
    FunctionSpec {
        sym_name: String::new(),
        visibility: SymbolVisibility::Private,
        arg_types: Vec::new(),
        ret_types: Vec::new(),
        blocks: Vec::new(),
        num_ssa_vals: 0,
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
    }
}

/// Attempts to fuse a single `hloml.match_with_deep` site inside `caller`.
///
/// # Arguments
/// * `caller` - Mutable caller [`FunctionSpec`].
/// * `site` - `(blk_idx, op_idx)` of `hloml.match_with_deep`.
/// * `operands` - Match operands `[body_cl, init_arg, retc_cl, exnc_cl, effc_cl]`.
/// * `match_res` - Destination [`SsaVal`] of `hloml.match_with_deep`.
/// * `closures` - Local `hloml.make_closure` table for `caller`.
/// * `fn_map` - Defined module [`FunctionSpec`] table.
/// * `placeholder_effc` - Empty fallback [`FunctionSpec`] when `effc` is external/dynamic.
///
/// # Returns
/// `true` if the `hloml.match_with_deep` site was elided or rewritten into direct local jumps.
pub(super) fn try_fuse_single_match_site(
    caller: &mut FunctionSpec,
    site: (usize, usize),
    operands: &[SsaVal],
    match_res: SsaVal,
    closures: &BTreeMap<u32, (String, Vec<SsaVal>)>,
    fn_map: &BTreeMap<String, FunctionSpec>,
    placeholder_effc: &FunctionSpec,
) -> bool {
    let body_cl = hloml_op_at(operands, 0);
    let init_arg = hloml_op_at(operands, 1);
    let retc_cl = hloml_op_at(operands, 2);
    let exnc_cl = hloml_op_at(operands, 3);
    let effc_cl = hloml_op_at(operands, 4);

    let (Some((body_sym, body_caps)), Some((retc_sym, retc_caps))) =
        (closures.get(&body_cl.id), closures.get(&retc_cl.id))
    else {
        return false;
    };
    let (Some(body_fn), Some(retc_fn)) = (fn_map.get(body_sym), fn_map.get(retc_sym)) else {
        return false;
    };
    if body_fn.arg_types.len() != body_caps.len().saturating_add(1)
        || retc_fn.arg_types.len() != retc_caps.len().saturating_add(1)
        || retc_fn.ret_types.len() != 1
    {
        return false;
    }

    let exnc_resolved = closures.get(&exnc_cl.id).and_then(|(xsym, xcaps)| {
        let xfn = fn_map.get(xsym)?;
        (xfn.arg_types.len() == xcaps.len().saturating_add(1) && xfn.ret_types.len() == 1)
            .then_some((xfn, xcaps.clone()))
    });
    let effc_resolved = closures
        .get(&effc_cl.id)
        .and_then(|(esym, ecaps)| fn_map.get(esym).map(|efn| (efn, ecaps)));
    let effc_ref = effc_resolved.map_or(placeholder_effc, |(efn, _)| efn);
    let kind = classify_effect_handler_region(body_fn, effc_ref, fn_map);
    let expanded = inline_helpers_for_effect_body(body_fn, fn_map);
    let site_info = ResolvedHandlerSite {
        site,
        init_arg,
        match_res,
        body: (expanded, body_caps.clone()),
        retc: (retc_fn, retc_caps.clone()),
        exnc: exnc_resolved,
    };
    match kind {
        EffectFusionKind::EffectFreeBody => elide_effect_free_handler(caller, &site_info),
        EffectFusionKind::OneShotTailResumptive => effc_resolved.is_some_and(|(efn, ecaps)| {
            rewrite_performs_to_direct_handler_jumps(caller, &site_info, (efn, ecaps.as_slice()))
        }),
        EffectFusionKind::GeneralFiber => false,
    }
}

/// Runs `hloml-fuse-local-effects` across `module` without allocating fibers where provably safe.
///
/// Elides [`EffectFusionKind::EffectFreeBody`] handlers and rewrites single- and multi-block
/// [`EffectFusionKind::OneShotTailResumptive`] handlers into direct local CFG jumps.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Effect-fused [`MlirModuleSpec`].
#[must_use]
pub fn fuse_local_effects(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    let placeholder_effc = empty_placeholder_fn();

    for _round in 0..2_u8 {
        let fn_map: BTreeMap<String, FunctionSpec> = out
            .functions
            .iter()
            .filter(|f| !f.blocks.is_empty())
            .map(|f| (f.sym_name.clone(), f.clone()))
            .collect();

        let mut changed_round = false;
        for f in &mut out.functions {
            if f.blocks.is_empty() {
                continue;
            }
            let mut skipped_sites: BTreeSet<u32> = BTreeSet::new();
            loop {
                let closures = collect_local_closure_defs(f);
                let mut candidate: Option<((usize, usize), Vec<SsaVal>, SsaVal)> = None;
                for (b_idx, blk) in f.blocks.iter().enumerate() {
                    for (o_idx, op) in blk.ops.iter().enumerate() {
                        if let OpKind::Generic {
                            op_name,
                            operands,
                            results,
                            ..
                        } = op
                            && op_name == "hloml.match_with_deep"
                        {
                            let res = hloml_op_at(results, 0);
                            if !skipped_sites.contains(&res.id) {
                                candidate = Some(((b_idx, o_idx), operands.clone(), res));
                                break;
                            }
                        }
                    }
                    if candidate.is_some() {
                        break;
                    }
                }

                let Some((site, operands, match_res)) = candidate else {
                    break;
                };
                if try_fuse_single_match_site(
                    f,
                    site,
                    &operands,
                    match_res,
                    &closures,
                    &fn_map,
                    &placeholder_effc,
                ) {
                    changed_round = true;
                    fold_pack_unpack_and_box_in_fn(f);
                } else {
                    skipped_sites.insert(match_res.id);
                }
            }
            eliminate_dead_pure_ops(f);
        }
        if !changed_round {
            break;
        }
    }
    out
}

/// Emits the return- or exception-clause call and result coercion for a fused `hloml.match_with_deep` site.
///
/// # Arguments
/// * `retc_fn` - Return- or exception-clause [`FunctionSpec`].
/// * `retc_caps` - Captured environment operands of `retc_fn`.
/// * `body_val` - Argument [`SsaVal`] passed to `retc_fn`.
/// * `match_res_ty` - Expected result [`MlirType`] of `hloml.match_with_deep`.
/// * `trial_ssa` - Mutable SSA allocator.
/// * `trial_ops` - Output operation buffer.
///
/// # Returns
/// Coerced final [`SsaVal`] of type `match_res_ty`.
pub(super) fn emit_inlined_retc_call(
    retc_fn: &FunctionSpec,
    retc_caps: &[SsaVal],
    body_val: SsaVal,
    match_res_ty: MlirType,
    trial_ssa: &mut u32,
    trial_ops: &mut Vec<OpKind>,
) -> SsaVal {
    let retc_ret_ty = retc_fn
        .ret_types
        .first()
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    let mut retc_args = Vec::with_capacity(retc_fn.arg_types.len());
    for (&cap_v, &pty) in retc_caps.iter().zip(retc_fn.arg_types.iter()) {
        retc_args.push(coerce_hloml_val(cap_v, pty, trial_ssa, trial_ops));
    }
    let val_pty = retc_fn
        .arg_types
        .get(retc_caps.len())
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    retc_args.push(coerce_hloml_val(body_val, val_pty, trial_ssa, trial_ops));

    let retc_out = SsaVal {
        id: *trial_ssa,
        ty: retc_ret_ty,
    };
    *trial_ssa = trial_ssa.saturating_add(1);
    trial_ops.push(OpKind::FuncCall {
        callee: retc_fn.sym_name.clone(),
        args: retc_args,
        results: vec![retc_out],
    });
    coerce_hloml_val(retc_out, match_res_ty, trial_ssa, trial_ops)
}
