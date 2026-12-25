// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! GC-leaf call-graph analysis, bounded-loop & fast-return safepoint pruning, and `f64` block-param unboxing.

use super::bounds_elision::{
    FloatBoundsFacts, collect_float_bounds_facts, collect_guarded_loop_body_blocks,
};
use super::{collect_provable_immediates, collect_static_closure_result_ids, oml_op_at};
use crate::hloml_passes::find_attr;
use crate::hloml_passes::rewrite_op_operands;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::GcLeafStatus;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Checks whether a single `OpKind::Generic` operation intrinsically allocates on the GC heap,
/// switches fibers, invokes indirect closures, or enters C/Wasm GC helpers (ignoring `poll_safepoint` and direct calls).
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Operand [`SsaVal`] slice.
/// * `results` - Result [`SsaVal`] slice.
/// * `attrs` - Operation attribute slice.
/// * `static_closures` - Static `oml.alloc_closure` result SSA IDs.
/// * `imm_vals` - Provable immediate SSA IDs (`oml.caml_modify` storing an immediate is leaf Yuasa SATB).
///
/// # Returns
/// `true` if `op_name` intrinsically prevents `GcLeaf` status.
pub(super) fn generic_op_prevents_gc_leaf(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
    static_closures: &BTreeSet<u32>,
    imm_vals: &BTreeSet<u32>,
) -> bool {
    match op_name {
        "oml.alloc_closure" => !static_closures.contains(&oml_op_at(results, 0).id),
        "oml.caml_modify" => !imm_vals.contains(&oml_op_at(operands, 3).id),
        "oml.c_call_noalloc" => matches!(
            find_attr(attrs, "wasm_may_gc"),
            Some(MlirAttr::Flag(AttrFlag::Enabled))
        ),
        "oml.alloc_small"
        | "oml.alloc_shr"
        | "oml.alloc_double_array"
        | "oml.box_float"
        | "oml.alloc_fiber"
        | "oml.apply_closure"
        | "oml.c_call_gc"
        | "oml.runstack"
        | "oml.perform_switch"
        | "oml.resume_fiber"
        | "oml.discontinue_fiber"
        | "oml.reperform_unhandled"
        | "oml.raise_value" => true,
        _ => false,
    }
}

/// Extracts direct callees invoked by `fn_spec` via `OpKind::FuncCall` or `oml.direct_call`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Deduplicated callee symbol names.
pub(super) fn collect_direct_callees(fn_spec: &FunctionSpec) -> BTreeSet<String> {
    let mut callees = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { callee, .. } => {
                    callees.insert(callee.clone());
                }
                OpKind::Generic { op_name, attrs, .. } if op_name == "oml.direct_call" => {
                    if let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee") {
                        callees.insert(sym.clone());
                    }
                }
                OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    callees
}

/// Collects loop header block IDs (`hdr_id >= 1`) in `fn_spec` whose loops are strictly progressing
/// (`step >= 1`), constant-bounded (`<= 4096` iterations), call-free, and free of GC/heap ops.
///
/// # Arguments
/// * `fn_spec` - Candidate `oml` [`FunctionSpec`].
///
/// # Returns
/// Set of safe bounded loop header block indices whose backedge `oml.poll_safepoint`s are redundant.
pub(super) fn collect_bounded_leaf_loop_headers(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut safe_headers = BTreeSet::new();
    if fn_spec.blocks.len() <= 1 {
        return safe_headers;
    }
    let facts = collect_float_bounds_facts(fn_spec);
    let static_closures = collect_static_closure_result_ids(fn_spec);
    let imm_vals = collect_provable_immediates(fn_spec);

    for (h_idx, hdr_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
        let hdr_id = u32::try_from(h_idx).unwrap_or(0);
        let Some(OpKind::CfCondBr {
            cond,
            true_dest,
            false_dest,
            ..
        }) = hdr_blk.ops.last()
        else {
            continue;
        };
        let cond_r = facts.root(cond.id);
        let Some(&(pred_code, raw_lhs_id, rhs_r)) = facts.icmps.get(&cond_r) else {
            continue;
        };
        if pred_code != 2 && pred_code != 3 {
            continue;
        }
        let iv_id = facts
            .param_affine
            .get(&raw_lhs_id)
            .filter(|&&(_, off)| off == 0)
            .map_or(raw_lhs_id, |&(p, _)| p);
        let Some(param_pos) = hdr_blk.args.iter().position(|a| a.id == iv_id) else {
            continue;
        };
        let Some(bound_c) = facts.const_i64.get(&rhs_r).copied() else {
            continue;
        };
        let Some(min_init) =
            verify_strict_positive_loop_iv(fn_spec, &facts, hdr_id, param_pos, iv_id)
        else {
            continue;
        };
        if min_init < 0 || bound_c.saturating_sub(min_init) > 8_192 {
            continue;
        }
        let Some(body_blocks) =
            collect_guarded_loop_body_blocks(fn_spec, hdr_id, true_dest.raw(), false_dest.raw())
        else {
            continue;
        };
        let loop_is_gc_free = body_blocks
            .iter()
            .copied()
            .chain(std::iter::once(hdr_id))
            .all(|bid| {
                fn_spec
                    .blocks
                    .get(usize::try_from(bid).unwrap_or(usize::MAX))
                    .is_some_and(|blk| {
                        blk.ops.iter().all(|op| match op {
                            OpKind::FuncCall { .. } => false,
                            OpKind::Generic {
                                op_name,
                                operands,
                                results,
                                attrs,
                                ..
                            } => {
                                op_name != "oml.direct_call"
                                    && !generic_op_prevents_gc_leaf(
                                        op_name,
                                        operands,
                                        results,
                                        attrs,
                                        &static_closures,
                                        &imm_vals,
                                    )
                            }
                            OpKind::CfBr { .. }
                            | OpKind::CfCondBr { .. }
                            | OpKind::CfSwitch { .. }
                            | OpKind::FuncReturn { .. } => true,
                        })
                    })
            });
        if loop_is_gc_free {
            safe_headers.insert(hdr_id);
        }
    }
    safe_headers
}

/// Verifies that `(hdr_id, param_pos)` (`iv_id`) receives constants on all forward preheader edges
/// and strictly positive steps (`step >= 1`) on every backedge.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`].
/// * `facts` - [`FloatBoundsFacts`].
/// * `hdr_id` - Loop header block index.
/// * `param_pos` - Parameter index inside `hdr_id`.
/// * `iv_id` - Induction SSA ID.
///
/// # Returns
/// `Some(min_init)` when valid and `>= 1` backedge exists.
pub(super) fn verify_strict_positive_loop_iv(
    fn_spec: &FunctionSpec,
    facts: &FloatBoundsFacts,
    hdr_id: u32,
    param_pos: usize,
    iv_id: u32,
) -> Option<i64> {
    let mut min_init: Option<i64> = None;
    let mut has_backedge = false;
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let src_b = u32::try_from(b_idx).unwrap_or(0);
        let mut incoming: Vec<u32> = Vec::new();
        match blk.ops.last() {
            Some(OpKind::CfBr { dest, args }) if dest.raw() == hdr_id => {
                incoming.push(facts.root(oml_op_at(args, param_pos).id));
            }
            Some(OpKind::CfCondBr {
                true_dest,
                true_args,
                false_dest,
                false_args,
                ..
            }) => {
                if true_dest.raw() == hdr_id {
                    incoming.push(facts.root(oml_op_at(true_args, param_pos).id));
                }
                if false_dest.raw() == hdr_id {
                    incoming.push(facts.root(oml_op_at(false_args, param_pos).id));
                }
            }
            _ => {}
        }
        for arg_r in incoming {
            if src_b < hdr_id {
                let init_c = *facts.const_i64.get(&arg_r)?;
                min_init = Some(min_init.map_or(init_c, |m| m.min(init_c)));
            } else {
                let &(base_p, step) = facts.param_affine.get(&arg_r)?;
                if base_p != iv_id || step <= 0 {
                    return None;
                }
                has_backedge = true;
            }
        }
    }
    has_backedge.then_some(min_init?)
}

/// Checks whether `fn_spec` is a bounded, non-tail-calling, non-allocating candidate whose
/// prologue `oml.poll_safepoint` is safe to prune iff all its direct callees are also candidates.
///
/// Preserves `oml.poll_safepoint` on any function with unbounded CFG backedges or tail-position calls
/// so unbounded tail-recursive or `while` spin loops (`wait_cell ()`) continue polling STW handshakes.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
/// * `safe_loop_headers` - Statically bounded leaf loop header IDs for `fn_spec`.
///
/// # Returns
/// `true` if `fn_spec` has no unbounded CFG backedges, no tail calls, and no heap/fiber/GC operations.
pub(super) fn is_acyclic_non_tail_safepoint_candidate(
    fn_spec: &FunctionSpec,
    safe_loop_headers: &BTreeSet<u32>,
) -> bool {
    if fn_spec.blocks.is_empty() {
        return false;
    }
    let static_closures = collect_static_closure_result_ids(fn_spec);
    let imm_vals = collect_provable_immediates(fn_spec);
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let cur_b = u32::try_from(b_idx).unwrap_or(0);
        for (op_idx, op) in blk.ops.iter().enumerate() {
            match op {
                OpKind::CfBr { dest, .. } => {
                    if dest.raw() <= cur_b && !safe_loop_headers.contains(&dest.raw()) {
                        return false;
                    }
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    let bad_t =
                        true_dest.raw() <= cur_b && !safe_loop_headers.contains(&true_dest.raw());
                    let bad_f =
                        false_dest.raw() <= cur_b && !safe_loop_headers.contains(&false_dest.raw());
                    if bad_t || bad_f {
                        return false;
                    }
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    let bad_def = default_dest.raw() <= cur_b
                        && !safe_loop_headers.contains(&default_dest.raw());
                    let bad_case = cases.iter().any(|(_, c_dest, _)| {
                        c_dest.raw() <= cur_b && !safe_loop_headers.contains(&c_dest.raw())
                    });
                    if bad_def || bad_case {
                        return false;
                    }
                }
                OpKind::FuncCall { results, .. } => {
                    let res_id = oml_op_at(results, 0).id;
                    if matches!(
                        blk.ops.get(op_idx.saturating_add(1)),
                        Some(OpKind::FuncReturn { operands })
                            if operands.first().map(|r| r.id) == Some(res_id)
                    ) {
                        return false;
                    }
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if op_name == "oml.direct_call" {
                        let res_id = oml_op_at(results, 0).id;
                        if matches!(
                            blk.ops.get(op_idx.saturating_add(1)),
                            Some(OpKind::FuncReturn { operands: ret_ops })
                                if ret_ops.first().map(|r| r.id) == Some(res_id)
                        ) {
                            return false;
                        }
                    } else if generic_op_prevents_gc_leaf(
                        op_name,
                        operands,
                        results,
                        attrs,
                        &static_closures,
                        &imm_vals,
                    ) {
                        return false;
                    }
                }
                OpKind::FuncReturn { .. } => {}
            }
        }
    }
    true
}

/// Computes the set of intra-module functions (`GcLeafStatus::GcLeaf`) proven free of GC heap
/// allocations, safepoint polls, fiber switches, and indirect calls via monotone fixed-point iteration.
///
/// Self-recursive and mutually recursive intra-module SCCs (such as `checksum_tree` in
/// `05_adt_binary_tree_gc`) remain [`GcLeafStatus::GcLeaf`] when every function in the SCC is
/// allocation-free and invokes only [`GcLeafStatus::GcLeaf`] callees.
///
/// # Arguments
/// * `module_spec` - `oml` [`MlirModuleSpec`] to analyze.
///
/// # Returns
/// Set of symbol names classified as [`GcLeafStatus::GcLeaf`].
#[must_use]
pub fn compute_gc_leaf_set(module_spec: &MlirModuleSpec) -> BTreeSet<String> {
    let mut statuses: BTreeMap<String, GcLeafStatus> = BTreeMap::new();
    let mut call_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for f in &module_spec.functions {
        if f.blocks.is_empty() {
            statuses.insert(f.sym_name.clone(), GcLeafStatus::MayTriggerGc);
            continue;
        }
        let static_closures = collect_static_closure_result_ids(f);
        let imm_vals = collect_provable_immediates(f);
        let mut initial = GcLeafStatus::GcLeaf;
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = op
                    && (op_name == "oml.poll_safepoint"
                        || generic_op_prevents_gc_leaf(
                            op_name,
                            operands,
                            results,
                            attrs,
                            &static_closures,
                            &imm_vals,
                        ))
                {
                    initial = GcLeafStatus::MayTriggerGc;
                }
            }
        }
        statuses.insert(f.sym_name.clone(), initial);
        call_graph.insert(f.sym_name.clone(), collect_direct_callees(f));
    }

    let mut changed = true;
    while changed {
        changed = false;
        for (fn_name, callees) in &call_graph {
            if statuses.get(fn_name).copied() != Some(GcLeafStatus::GcLeaf) {
                continue;
            }
            let calls_may_gc = callees
                .iter()
                .any(|c| statuses.get(c).copied() != Some(GcLeafStatus::GcLeaf));
            if calls_may_gc {
                statuses.insert(fn_name.clone(), GcLeafStatus::MayTriggerGc);
                changed = true;
            }
        }
    }

    statuses
        .into_iter()
        .filter_map(|(name, st)| match st {
            GcLeafStatus::GcLeaf => Some(name),
            GcLeafStatus::MayTriggerGc => None,
        })
        .collect()
}

/// Checks whether `fn_spec` is an acyclic, non-tail-calling DAG in which every path from entry
/// block `0` executes an `oml.alloc_small`, `oml.alloc_shr`, or `oml.float_array_alloc` safepoint.
///
/// # Arguments
/// * `fn_spec` - Candidate `oml` [`FunctionSpec`].
///
/// # Returns
/// `true` if `fn_spec`'s prologue `oml.poll_safepoint` is redundant across all paths.
pub(super) fn every_acyclic_path_hits_alloc_safepoint(fn_spec: &FunctionSpec) -> bool {
    if fn_spec.blocks.is_empty() {
        return false;
    }
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let cur_b = u32::try_from(b_idx).unwrap_or(0);
        for (op_idx, op) in blk.ops.iter().enumerate() {
            match op {
                OpKind::CfBr { dest, .. } if dest.raw() <= cur_b => return false,
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } if true_dest.raw() <= cur_b || false_dest.raw() <= cur_b => return false,
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } if default_dest.raw() <= cur_b
                    || cases.iter().any(|(_, c_dest, _)| c_dest.raw() <= cur_b) =>
                {
                    return false;
                }
                OpKind::FuncCall { results, .. } => {
                    let res_id = oml_op_at(results, 0).id;
                    if matches!(
                        blk.ops.get(op_idx.saturating_add(1)),
                        Some(OpKind::FuncReturn { operands })
                            if operands.first().map(|r| r.id) == Some(res_id)
                    ) {
                        return false;
                    }
                }
                OpKind::Generic {
                    op_name, results, ..
                } if op_name == "oml.direct_call" => {
                    let res_id = oml_op_at(results, 0).id;
                    if matches!(
                        blk.ops.get(op_idx.saturating_add(1)),
                        Some(OpKind::FuncReturn { operands })
                            if operands.first().map(|r| r.id) == Some(res_id)
                    ) {
                        return false;
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::Generic { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    let mut covered: BTreeMap<usize, bool> = BTreeMap::new();
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate().rev() {
        let has_alloc = blk.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, .. }
                    if matches!(
                        op_name.as_str(),
                        "oml.alloc_small" | "oml.alloc_shr" | "oml.float_array_alloc"
                    )
            )
        });
        let succ_covered = match blk.ops.last() {
            Some(OpKind::CfBr { dest, .. }) => covered
                .get(&usize::try_from(dest.raw()).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(false),
            Some(OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            }) => {
                let tc = covered
                    .get(&usize::try_from(true_dest.raw()).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(false);
                let fc = covered
                    .get(&usize::try_from(false_dest.raw()).unwrap_or(usize::MAX))
                    .copied()
                    .unwrap_or(false);
                tc && fc
            }
            _ => false,
        };
        covered.insert(b_idx, has_alloc || succ_covered);
    }
    covered.get(&0).copied().unwrap_or(false)
}

/// Runs `oml-prune-leaf-safepoints` to eliminate redundant `oml.poll_safepoint` operations.
///
/// Prunes safepoints in bounded (acyclic), non-tail-calling, non-allocating intra-module leaf
/// and structural-recursion SCCs as well as acyclic functions whose forward paths all execute
/// an allocation safepoint.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Safepoint-pruned [`MlirModuleSpec`].
#[must_use]
pub fn prune_leaf_safepoints(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut prunable = BTreeSet::new();
    let mut call_graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut safe_headers_map: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    for f in &module.functions {
        let safe_hdrs = collect_bounded_leaf_loop_headers(f);
        if is_acyclic_non_tail_safepoint_candidate(f, &safe_hdrs) {
            prunable.insert(f.sym_name.clone());
            call_graph.insert(f.sym_name.clone(), collect_direct_callees(f));
        }
        if !safe_hdrs.is_empty() {
            safe_headers_map.insert(f.sym_name.clone(), safe_hdrs);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        let snapshot = prunable.clone();
        prunable.retain(|name| {
            let keep = call_graph
                .get(name)
                .into_iter()
                .flatten()
                .all(|c| snapshot.contains(c));
            if !keep {
                changed = true;
            }
            keep
        });
    }

    let mut out = module.clone();
    for f in &mut out.functions {
        let prune_whole_fn =
            prunable.contains(&f.sym_name) || every_acyclic_path_hits_alloc_safepoint(f);
        let safe_hdrs = safe_headers_map.get(&f.sym_name);
        for (b_idx, blk) in f.blocks.iter_mut().enumerate() {
            let cur_b = u32::try_from(b_idx).unwrap_or(0);
            let is_bounded_backedge_blk = safe_hdrs.is_some_and(|hdrs| match blk.ops.last() {
                Some(OpKind::CfBr { dest, .. }) => {
                    dest.raw() <= cur_b && hdrs.contains(&dest.raw())
                }
                _ => false,
            });
            let blk_has_alloc_or_gc_call = blk.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic { op_name, .. }
                        if matches!(
                            op_name.as_str(),
                            "oml.alloc_small"
                                | "oml.alloc_shr"
                                | "oml.float_array_alloc"
                                | "oml.c_call_gc"
                        )
                )
            });
            if prune_whole_fn || blk_has_alloc_or_gc_call || is_bounded_backedge_blk {
                blk.ops.retain(|op| {
                    !matches!(
                        op,
                        OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint"
                    )
                });
            }
        }
        sink_entry_safepoint_past_fast_return(f);
    }
    out
}

/// Checks whether `blk` is a pure leaf `func.return` block free of calls, allocations, and safepoints.
///
/// # Arguments
/// * `blk` - Candidate [`olang_mlir::builder::BlockSpec`].
///
/// # Returns
/// `true` when `blk` returns immediately without executing calls or GC safepoints.
pub(super) fn is_pure_fast_return_block(blk: &olang_mlir::builder::BlockSpec) -> bool {
    if !matches!(blk.ops.last(), Some(OpKind::FuncReturn { .. })) {
        return false;
    }
    blk.ops.iter().all(|op| match op {
        OpKind::FuncCall { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. } => false,
        OpKind::FuncReturn { .. } => true,
        OpKind::Generic { op_name, .. } => !matches!(
            op_name.as_str(),
            "oml.poll_safepoint"
                | "oml.direct_call"
                | "oml.apply_closure"
                | "oml.alloc_small"
                | "oml.alloc_shr"
                | "oml.float_array_alloc"
                | "oml.c_call_gc"
        ),
    })
}

/// Counts incoming CFG edges targeting `target_b` across all blocks of `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `target_b` - Target `BlockId` raw index.
///
/// # Returns
/// Total number of terminator edges targeting `target_b`.
pub(super) fn count_incoming_cfg_edges(fn_spec: &FunctionSpec, target_b: u32) -> usize {
    let mut count: usize = 0;
    for blk in &fn_spec.blocks {
        if let Some(term) = blk.ops.last() {
            match term {
                OpKind::CfBr { dest, .. } => {
                    if dest.raw() == target_b {
                        count = count.saturating_add(1);
                    }
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    if true_dest.raw() == target_b {
                        count = count.saturating_add(1);
                    }
                    if false_dest.raw() == target_b {
                        count = count.saturating_add(1);
                    }
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    if default_dest.raw() == target_b {
                        count = count.saturating_add(1);
                    }
                    for (_, c_dest, _) in cases {
                        if c_dest.raw() == target_b {
                            count = count.saturating_add(1);
                        }
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    count
}

/// Sinks `oml.poll_safepoint` out of `^bb0` into non-fast-return successor blocks when `^bb0`
/// branches between at least one pure `func.return` fast-exit block and single-predecessor work blocks.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to optimize in place.
pub(super) fn sink_entry_safepoint_past_fast_return(fn_spec: &mut FunctionSpec) {
    let Some(b0) = fn_spec.blocks.first() else {
        return;
    };
    let poll_op = b0.ops.iter().find_map(|op| match op {
        OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint" => Some(op.clone()),
        OpKind::Generic { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncCall { .. }
        | OpKind::FuncReturn { .. } => None,
    });
    let Some(poll_op) = poll_op else {
        return;
    };
    let b0_other_calls = b0.ops.iter().any(|op| match op {
        OpKind::FuncCall { .. } => true,
        OpKind::Generic { op_name, .. } => matches!(
            op_name.as_str(),
            "oml.direct_call" | "oml.apply_closure" | "oml.c_call_gc" | "oml.push_exn_trap"
        ),
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    });
    if b0_other_calls || count_incoming_cfg_edges(fn_spec, 0) > 0 {
        return;
    }
    let mut succs = BTreeSet::new();
    match b0.ops.last() {
        Some(OpKind::CfCondBr {
            true_dest,
            false_dest,
            ..
        }) => {
            succs.insert(true_dest.raw());
            succs.insert(false_dest.raw());
        }
        Some(OpKind::CfSwitch {
            default_dest,
            cases,
            ..
        }) => {
            succs.insert(default_dest.raw());
            for (_, cd, _) in cases {
                succs.insert(cd.raw());
            }
        }
        _ => return,
    }
    let mut has_fast = false;
    let mut work_targets = Vec::new();
    for s_raw in succs {
        let s_idx = usize::try_from(s_raw).unwrap_or(0);
        let Some(s_blk) = fn_spec.blocks.get(s_idx) else {
            return;
        };
        if is_pure_fast_return_block(s_blk) {
            has_fast = true;
        } else if count_incoming_cfg_edges(fn_spec, s_raw) == 1 {
            work_targets.push(s_idx);
        } else {
            return;
        }
    }
    if !has_fast || work_targets.is_empty() {
        return;
    }
    let _ = fn_spec.blocks.first_mut().map(|b0_mut| {
        b0_mut.ops.retain(|op| {
            !matches!(
                op,
                OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint"
            )
        });
    });
    for w_idx in work_targets {
        let _ = fn_spec.blocks.get_mut(w_idx).map(|w_blk| {
            let already_polls = w_blk.ops.iter().any(|op| {
                matches!(
                    op,
                    OpKind::Generic { op_name, .. }
                        if matches!(
                            op_name.as_str(),
                            "oml.poll_safepoint"
                                | "oml.alloc_small"
                                | "oml.alloc_shr"
                                | "oml.float_array_alloc"
                                | "oml.c_call_gc"
                        )
                )
            });
            if !already_polls {
                w_blk.ops.insert(0, poll_op.clone());
            }
        });
    }
}

/// Collects incoming non-self SSA argument IDs for every non-entry `!oml.value` block parameter.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Map from block-parameter SSA ID to its non-self predecessor argument IDs.
pub(super) fn collect_value_param_incoming(fn_spec: &FunctionSpec) -> BTreeMap<u32, Vec<u32>> {
    let mut out = BTreeMap::new();
    for (b_idx, target_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
        for (a_idx, &param) in target_blk.args.iter().enumerate() {
            if param.ty != MlirType::Oml(OmlType::Value) {
                continue;
            }
            let mut inc = Vec::new();
            for pred in &fn_spec.blocks {
                for op in &pred.ops {
                    match op {
                        OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => {
                            let _ = args.get(a_idx).map(|v| inc.push(v.id));
                        }
                        OpKind::CfCondBr {
                            true_dest,
                            true_args,
                            false_dest,
                            false_args,
                            ..
                        } => {
                            if usize::try_from(true_dest.raw()) == Ok(b_idx) {
                                let _ = true_args.get(a_idx).map(|v| inc.push(v.id));
                            }
                            if usize::try_from(false_dest.raw()) == Ok(b_idx) {
                                let _ = false_args.get(a_idx).map(|v| inc.push(v.id));
                            }
                        }
                        OpKind::CfSwitch {
                            default_dest,
                            default_args,
                            cases,
                            ..
                        } => {
                            if usize::try_from(default_dest.raw()) == Ok(b_idx) {
                                let _ = default_args.get(a_idx).map(|v| inc.push(v.id));
                            }
                            for (_, c_dest, c_args) in cases {
                                if usize::try_from(c_dest.raw()) == Ok(b_idx) {
                                    let _ = c_args.get(a_idx).map(|v| inc.push(v.id));
                                }
                            }
                        }
                        OpKind::Generic { .. }
                        | OpKind::CfBr { .. }
                        | OpKind::FuncCall { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }
            inc.retain(|&id| id != param.id);
            if !inc.is_empty() {
                out.insert(param.id, inc);
            }
        }
    }
    out
}

/// Promotes optimistic fixed-point `f64`-backed `!oml.value` CFG block parameters to `f64`.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`].
/// * `ds_val` - Entry `!oml.domain_state` parameter.
/// * `direct_f64` - Map from boxed `!oml.value` SSA ID to underlying `f64` [`SsaVal`].
pub(super) fn promote_f64_block_params(
    fn_spec: &mut FunctionSpec,
    ds_val: SsaVal,
    direct_f64: &mut BTreeMap<u32, SsaVal>,
) {
    let param_inc = collect_value_param_incoming(fn_spec);
    let mut cand_params: BTreeSet<u32> = param_inc.keys().copied().collect();
    loop {
        let next_cands: BTreeSet<u32> = cand_params
            .iter()
            .copied()
            .filter(|pid| {
                param_inc.get(pid).is_some_and(|inc| {
                    inc.iter()
                        .all(|vid| direct_f64.contains_key(vid) || cand_params.contains(vid))
                })
            })
            .collect();
        if next_cands.len() == cand_params.len() {
            break;
        }
        cand_params = next_cands;
    }
    if cand_params.is_empty() {
        return;
    }

    let mut next_ssa = fn_spec.num_ssa_vals;
    let mut promoted_slots: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (b_idx, blk) in fn_spec.blocks.iter_mut().enumerate().skip(1) {
        let mut prefix_boxes = Vec::new();
        for (a_idx, param_slot) in blk.args.iter_mut().enumerate() {
            let old_param = *param_slot;
            if cand_params.contains(&old_param.id) {
                let raw_param = SsaVal {
                    id: next_ssa,
                    ty: MlirType::Builtin(BuiltinScalarType::F64),
                };
                next_ssa = next_ssa.saturating_add(1);
                direct_f64.insert(old_param.id, raw_param);
                *param_slot = raw_param;
                promoted_slots.insert((b_idx, a_idx));
                prefix_boxes.push(OpKind::Generic {
                    op_name: String::from("oml.box_float"),
                    operands: vec![ds_val, raw_param],
                    results: vec![old_param],
                    attrs: Vec::new(),
                });
            }
        }
        if !prefix_boxes.is_empty() {
            prefix_boxes.append(&mut blk.ops);
            blk.ops = prefix_boxes;
        }
    }
    fn_spec.num_ssa_vals = next_ssa;

    for blk in &mut fn_spec.blocks {
        for op in &mut blk.ops {
            rewrite_promoted_f64_edge_args(op, &promoted_slots, direct_f64);
        }
    }
}

/// Rewrites terminator branch operands targeting `(block_idx, param_idx)` slots in `promoted_slots` to their `f64` sources.
///
/// # Arguments
/// * `op` - Mutable [`OpKind`] to update.
/// * `promoted_slots` - Set of `(target_block_idx, param_idx)` slots promoted to `f64`.
/// * `direct_f64` - Map from boxed `!oml.value` SSA ID to underlying `f64` [`SsaVal`].
pub(super) fn rewrite_promoted_f64_edge_args(
    op: &mut OpKind,
    promoted_slots: &BTreeSet<(usize, usize)>,
    direct_f64: &BTreeMap<u32, SsaVal>,
) {
    let rewrite_edge = |dest_raw: u32, edge_args: &mut [SsaVal]| {
        let t_blk = usize::try_from(dest_raw).unwrap_or(usize::MAX);
        for (a_idx, arg_slot) in edge_args.iter_mut().enumerate() {
            if promoted_slots.contains(&(t_blk, a_idx)) {
                *arg_slot = direct_f64.get(&arg_slot.id).copied().unwrap_or(*arg_slot);
            }
        }
    };
    match op {
        OpKind::CfBr { dest, args } => rewrite_edge(dest.raw(), args),
        OpKind::CfCondBr {
            true_dest,
            true_args,
            false_dest,
            false_args,
            ..
        } => {
            rewrite_edge(true_dest.raw(), true_args);
            rewrite_edge(false_dest.raw(), false_args);
        }
        OpKind::CfSwitch {
            default_dest,
            default_args,
            cases,
            ..
        } => {
            rewrite_edge(default_dest.raw(), default_args);
            for (_, c_dest, c_args) in cases {
                rewrite_edge(c_dest.raw(), c_args);
            }
        }
        OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
    }
}

/// Unboxes loop/diamond `oml.box_float` values, forwards `oml.unbox_float(oml.box_float(x)) -> x`,
/// and eliminates dead `oml.box_float` allocations across `module`.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Float-unboxed `oml` [`MlirModuleSpec`].
#[must_use]
pub fn unbox_oml_floats(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        let mut direct_f64: BTreeMap<u32, SsaVal> = BTreeMap::new();
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } = op
                    && op_name == "oml.box_float"
                {
                    direct_f64.insert(oml_op_at(results, 0).id, oml_op_at(operands, 1));
                }
            }
        }
        if direct_f64.is_empty() {
            continue;
        }
        if let Some(ds_arg) = f
            .blocks
            .first()
            .and_then(|b0| b0.args.first())
            .copied()
            .filter(|a| a.ty == MlirType::Oml(OmlType::DomainState))
        {
            promote_f64_block_params(f, ds_arg, &mut direct_f64);
        }

        let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
        for blk in &mut f.blocks {
            blk.ops.retain(|op| {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } = op
                    && op_name == "oml.unbox_float"
                    && let Some(&raw_f) = direct_f64.get(&oml_op_at(operands, 0).id)
                {
                    subst.insert(oml_op_at(results, 0).id, raw_f);
                    return false;
                }
                true
            });
        }
        for blk in &mut f.blocks {
            for op in &mut blk.ops {
                rewrite_op_operands(op, &subst);
            }
        }

        let used_ids = collect_live_ssa_uses_in_fn(f);
        for blk in &mut f.blocks {
            blk.ops.retain(|op| match op {
                OpKind::Generic {
                    op_name, results, ..
                } if op_name == "oml.box_float" => used_ids.contains(&oml_op_at(results, 0).id),
                OpKind::Generic { .. }
                | OpKind::FuncCall { .. }
                | OpKind::FuncReturn { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. } => true,
            });
        }
    }
    out
}

/// Collects every SSA value ID referenced as an operand across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// [`BTreeSet`] of live used SSA IDs.
pub(super) fn collect_live_ssa_uses_in_fn(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut used_ids: BTreeSet<u32> = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
                    used_ids.extend(operands.iter().map(|v| v.id));
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    used_ids.extend(args.iter().map(|v| v.id));
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    used_ids.insert(cond.id);
                    used_ids.extend(true_args.iter().map(|v| v.id));
                    used_ids.extend(false_args.iter().map(|v| v.id));
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    used_ids.insert(flag.id);
                    used_ids.extend(default_args.iter().map(|v| v.id));
                    for (_, _, c_args) in cases {
                        used_ids.extend(c_args.iter().map(|v| v.id));
                    }
                }
            }
        }
    }
    used_ids
}

/// Folds trailing `[call -> %c, untag_int(%c) -> %u, tag_int(%u) -> %t, return/br(%t)]` sequences
/// so the call result flows directly into the block terminator.
///
/// # Arguments
/// * `ops` - Mutable basic block operation vector.
pub(super) fn fold_trailing_call_int_retag(ops: &mut Vec<OpKind>) {
    let n = ops.len();
    if n < 4 {
        return;
    }
    let call_val_opt = match (
        ops.get(n.saturating_sub(4)),
        ops.get(n.saturating_sub(3)),
        ops.get(n.saturating_sub(2)),
    ) {
        (
            Some(call_op),
            Some(OpKind::Generic {
                op_name: u_name,
                operands: u_ops,
                results: u_res,
                ..
            }),
            Some(OpKind::Generic {
                op_name: t_name,
                operands: t_ops,
                results: t_res,
                ..
            }),
        ) if u_name == "oml.untag_int" && t_name == "oml.tag_int" => {
            let c_val = match call_op {
                OpKind::Generic {
                    op_name, results, ..
                } if matches!(op_name.as_str(), "oml.direct_call" | "oml.apply_closure") => {
                    results.first().copied()
                }
                OpKind::FuncCall { results, .. } => results.first().copied(),
                OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => None,
            };
            let u_id = oml_op_at(u_res, 0).id;
            let t_id = oml_op_at(t_res, 0).id;
            c_val.and_then(|cv| {
                (oml_op_at(u_ops, 0).id == cv.id && oml_op_at(t_ops, 0).id == u_id)
                    .then_some((t_id, cv))
            })
        }
        _ => None,
    };
    if let Some((t_id, cv)) = call_val_opt {
        let mut subst = BTreeMap::new();
        subst.insert(t_id, cv);
        let _ = ops.last_mut().map(|term| rewrite_op_operands(term, &subst));
        let _ = ops.remove(n.saturating_sub(2));
        let _ = ops.remove(n.saturating_sub(3));
    }
}

/// Checks whether `op` is an `oml.poll_safepoint` operation.
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
///
/// # Returns
/// `true` iff `op` is `"oml.poll_safepoint"`.
pub(super) fn is_poll_safepoint_op(op: &OpKind) -> bool {
    matches!(op, OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint")
}
