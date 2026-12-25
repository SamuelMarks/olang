// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Known-closure devirtualization, chained-apply coalescing, and homogeneous closure-array dispatch.

use super::{
    coerce_hloml_val, collect_used_ssa_ids, find_attr, hloml_op_at, homogenize_variadic_vals,
    is_pure_hloml_op, rewrite_op_operands,
};
use crate::sroa_refs::block_idx_usize;
use crate::sroa_refs::fold_single_predecessor_block_args;
use crate::sroa_refs::remove_unreachable_blocks;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Static descriptor of a known `hloml.make_closure` or `hloml.make_rec_closures` value.
#[derive(Clone)]
pub(super) struct KnownClosure {
    /// Target `func.func` symbol name.
    pub(super) callee: String,
    /// Captured environment operands prepended before call arguments.
    pub(super) prefix_args: Vec<SsaVal>,
    /// Explicit arity attribute when present on `make_closure`.
    pub(super) explicit_arity: Option<usize>,
}

/// Attempts to rewrite `hloml.apply(callee_val, call_args...) -> res` into a direct `func.call`.
///
/// # Arguments
/// * `kc` - Resolved [`KnownClosure`] descriptor.
/// * `sig` - Callee `(arg_types, ret_types)` pair.
/// * `call_args` - Runtime arguments supplied to `hloml.apply`.
/// * `res` - Result [`SsaVal`] of `hloml.apply`.
/// * `subst` - Mutable SSA substitution map.
/// * `next_ssa` - Mutable SSA ID allocator.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if `hloml.apply` was rewritten into `func.call` (and optional residual over-application).
pub(super) fn try_devirtualize_known_apply(
    kc: KnownClosure,
    sig: &(Vec<MlirType>, Vec<MlirType>),
    call_args: &[SsaVal],
    res: SsaVal,
    subst: &mut BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let (param_tys, ret_tys) = sig;
    let expected_params = param_tys.len().saturating_sub(kc.prefix_args.len());
    let arity = kc.explicit_arity.unwrap_or(expected_params);
    let Some(&fn_ret_ty) = ret_tys.first() else {
        return false;
    };
    if arity == 0 || arity != expected_params || call_args.len() < arity {
        return false;
    }

    let direct_slice = call_args.get(..arity).unwrap_or(call_args);
    let mut full_raw = Vec::with_capacity(param_tys.len());
    full_raw.extend_from_slice(&kc.prefix_args);
    full_raw.extend_from_slice(direct_slice);
    let mut coerced_args = Vec::with_capacity(param_tys.len());
    for (&arg_v, &pty) in full_raw.iter().zip(param_tys.iter()) {
        coerced_args.push(coerce_hloml_val(arg_v, pty, next_ssa, new_ops));
    }

    if call_args.len() == arity {
        let call_res = SsaVal {
            id: *next_ssa,
            ty: fn_ret_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::FuncCall {
            callee: kc.callee,
            args: coerced_args,
            results: vec![call_res],
        });
        let final_v = coerce_hloml_val(call_res, res.ty, next_ssa, new_ops);
        subst.insert(res.id, final_v);
        true
    } else if fn_ret_ty == MlirType::Hloml(HlomlType::Closure) {
        let mid_cl = SsaVal {
            id: *next_ssa,
            ty: fn_ret_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::FuncCall {
            callee: kc.callee,
            args: coerced_args,
            results: vec![mid_cl],
        });
        let rem_slice = call_args.get(arity..).unwrap_or_default();
        let mut tail_ops = Vec::with_capacity(rem_slice.len().saturating_add(1));
        tail_ops.push(mid_cl);
        tail_ops.extend_from_slice(rem_slice);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.apply"),
            operands: tail_ops,
            results: vec![res],
            attrs: Vec::new(),
        });
        true
    } else {
        false
    }
}

/// Records statically known `make_closure` and `make_rec_closures` definitions into `known_closures`.
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Captured environment operands.
/// * `results` - Closure result SSA values.
/// * `attrs` - Closure attributes (`callee`, `arity`, `callees`).
/// * `fn_sigs` - Module function signature map.
/// * `known_closures` - Destination table.
pub(super) fn record_known_closure_def(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
    known_closures: &mut BTreeMap<u32, KnownClosure>,
) {
    if op_name == "hloml.make_closure"
        && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
    {
        let res = hloml_op_at(results, 0);
        let explicit_arity = match find_attr(attrs, "arity") {
            Some(MlirAttr::I64(n)) => usize::try_from(*n).ok(),
            _ => None,
        };
        known_closures.insert(
            res.id,
            KnownClosure {
                callee: sym.clone(),
                prefix_args: operands.to_vec(),
                explicit_arity,
            },
        );
    } else if op_name == "hloml.make_rec_closures"
        && let Some(MlirAttr::Str(joined)) = find_attr(attrs, "callees")
    {
        let syms: Vec<&str> = joined.split(',').filter(|s| !s.is_empty()).collect();
        for (&res, &sym) in results.iter().zip(syms.iter()) {
            let mut pref = operands.to_vec();
            if let Some((param_tys, _)) = fn_sigs.get(sym)
                && param_tys
                    .get(operands.len()..operands.len().saturating_add(results.len()))
                    .is_some_and(|sl| {
                        param_tys.len() > operands.len().saturating_add(results.len())
                            && sl.iter().all(|&t| t == MlirType::Hloml(HlomlType::Closure))
                    })
            {
                pref.extend_from_slice(results);
            }
            known_closures.insert(
                res.id,
                KnownClosure {
                    callee: sym.to_owned(),
                    prefix_args: pref,
                    explicit_arity: None,
                },
            );
        }
    }
}

/// Tracks immutable `hloml.construct_tuple` and unmutated `hloml.construct_array` closure tables.
pub(super) struct AggregateClosureState {
    /// Set of array SSA IDs mutated via `hloml.array_set` anywhere in the function.
    pub(super) mutated_arrays: BTreeSet<u32>,
    /// Raw `i64` constant map (`arith.constant`).
    pub(super) raw_i64_consts: BTreeMap<u32, i64>,
    /// `!hloml.int` constant map (`hloml.const_int`).
    pub(super) hloml_int_consts: BTreeMap<u32, i64>,
    /// Tuple or immutable array elements (`agg_id -> element SsaVals`).
    pub(super) aggregates: BTreeMap<u32, Vec<SsaVal>>,
}

impl AggregateClosureState {
    /// Scans `f` for `hloml.array_set` mutations and initializes an empty [`AggregateClosureState`].
    ///
    /// # Arguments
    /// * `f` - Enclosing [`FunctionSpec`].
    ///
    /// # Returns
    /// Initialized [`AggregateClosureState`].
    pub(super) fn for_function(f: &FunctionSpec) -> Self {
        let mut mutated_arrays = BTreeSet::new();
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name, operands, ..
                } = op
                    && op_name == "hloml.array_set"
                {
                    mutated_arrays.insert(hloml_op_at(operands, 0).id);
                }
            }
        }
        Self {
            mutated_arrays,
            raw_i64_consts: BTreeMap::new(),
            hloml_int_consts: BTreeMap::new(),
            aggregates: BTreeMap::new(),
        }
    }

    /// Propagates [`KnownClosure`] entries across `construct_tuple`/`project_field` and constant-indexed `construct_array`/`array_get`.
    ///
    /// # Arguments
    /// * `op_name` - Generic operation name.
    /// * `operands` - Operation operands.
    /// * `results` - Operation results.
    /// * `attrs` - Operation attributes.
    /// * `known_closures` - Active known-closure table.
    pub(super) fn observe_op(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        results: &[SsaVal],
        attrs: &[(String, MlirAttr)],
        known_closures: &mut BTreeMap<u32, KnownClosure>,
    ) {
        let res = hloml_op_at(results, 0);
        match op_name {
            "arith.constant" => {
                if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                    self.raw_i64_consts.insert(res.id, *v);
                }
            }
            "hloml.const_int" => {
                let _ = operands
                    .first()
                    .and_then(|o| self.raw_i64_consts.get(&o.id))
                    .map(|&v| self.hloml_int_consts.insert(res.id, v));
            }
            "hloml.construct_tuple" => {
                self.aggregates.insert(res.id, operands.to_vec());
            }
            "hloml.construct_array" | "hloml.construct_iarray" => {
                if !self.mutated_arrays.contains(&res.id) {
                    self.aggregates.insert(res.id, operands.to_vec());
                }
            }
            "hloml.project_field" | "hloml.array_get" => {
                let agg = hloml_op_at(operands, 0);
                let idx = hloml_op_at(operands, 1);
                let _ = self
                    .hloml_int_consts
                    .get(&idx.id)
                    .and_then(|&k| usize::try_from(k).ok())
                    .and_then(|u_idx| self.aggregates.get(&agg.id).and_then(|els| els.get(u_idx)))
                    .and_then(|elem| known_closures.get(&elem.id).cloned())
                    .map(|kc| known_closures.insert(res.id, kc));
            }
            _ => {}
        }
    }
}

/// Executes one devirtualization and curried-application fusion round over `f`.
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] to rewrite.
/// * `fn_sigs` - Module-wide `(arg_types, ret_types)` signature table.
///
/// # Returns
/// `true` if at least one `hloml.apply` site was fused or devirtualized.
pub(super) fn devirtualize_closures_round(
    f: &mut FunctionSpec,
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
) -> bool {
    let mut agg_state = AggregateClosureState::for_function(f);
    let mut partial_applies: BTreeMap<u32, (SsaVal, Vec<SsaVal>)> = BTreeMap::new();
    let mut known_closures: BTreeMap<u32, KnownClosure> = BTreeMap::new();
    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = f.num_ssa_vals;
    let mut changed = false;

    for blk in &mut f.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());

        for mut op in old_ops {
            rewrite_op_operands(&mut op, &subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                record_known_closure_def(
                    op_name,
                    operands,
                    results,
                    attrs,
                    fn_sigs,
                    &mut known_closures,
                );
                agg_state.observe_op(op_name, operands, results, attrs, &mut known_closures);
                if op_name == "hloml.apply" {
                    let callee_val = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    let call_args: Vec<SsaVal> =
                        operands.get(1..).map_or_else(Vec::new, <[SsaVal]>::to_vec);
                    if let Some((root_cl, prev_args)) = partial_applies.get(&callee_val.id) {
                        let mut merged_ops = Vec::with_capacity(
                            prev_args
                                .len()
                                .saturating_add(call_args.len())
                                .saturating_add(1),
                        );
                        merged_ops.push(*root_cl);
                        merged_ops.extend_from_slice(prev_args);
                        merged_ops.extend_from_slice(&call_args);
                        if res.ty == MlirType::Hloml(HlomlType::Closure) {
                            let combined_args = merged_ops
                                .get(1..)
                                .map_or_else(Vec::new, <[SsaVal]>::to_vec);
                            partial_applies.insert(res.id, (*root_cl, combined_args));
                        }
                        new_ops.push(OpKind::Generic {
                            op_name: String::from("hloml.apply"),
                            operands: merged_ops,
                            results: vec![res],
                            attrs: attrs.clone(),
                        });
                        changed = true;
                        continue;
                    }
                    if let Some(kc) = known_closures.get(&callee_val.id).cloned()
                        && let Some(sig) = fn_sigs.get(&kc.callee)
                        && try_devirtualize_known_apply(
                            kc,
                            sig,
                            &call_args,
                            res,
                            &mut subst,
                            &mut next_ssa,
                            &mut new_ops,
                        )
                    {
                        changed = true;
                        continue;
                    }
                    if res.ty == MlirType::Hloml(HlomlType::Closure) {
                        partial_applies.insert(res.id, (callee_val, call_args));
                    }
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    f.num_ssa_vals = next_ssa;
    changed
}

/// Eliminates unused under-saturated `hloml.apply` PAP allocations on statically known closures.
///
/// In OCaml, applying fewer than `arity` arguments only constructs a partial-application closure
/// without invoking the callee body, making unused under-saturated `hloml.apply` operations pure.
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] to prune.
/// * `fn_sigs` - Module-wide `(arg_types, ret_types)` signature table.
pub(super) fn prune_dead_partial_applies(
    f: &mut FunctionSpec,
    fn_sigs: &BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
) {
    let mut known_closures: BTreeMap<u32, KnownClosure> = BTreeMap::new();
    for blk in &f.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                record_known_closure_def(
                    op_name,
                    operands,
                    results,
                    attrs,
                    fn_sigs,
                    &mut known_closures,
                );
                if op_name == "hloml.apply" {
                    let cl_v = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    if let Some(kc) = known_closures.get(&cl_v.id).cloned() {
                        let supplied = operands.len().saturating_sub(1);
                        let expected_rem = fn_sigs
                            .get(&kc.callee)
                            .map_or(0, |(pts, _)| pts.len().saturating_sub(kc.prefix_args.len()));
                        let arity = kc.explicit_arity.unwrap_or(expected_rem);
                        if supplied > 0 && supplied < arity {
                            let mut next_pref = kc.prefix_args;
                            next_pref.extend_from_slice(operands.get(1..).unwrap_or_default());
                            known_closures.insert(
                                res.id,
                                KnownClosure {
                                    callee: kc.callee,
                                    prefix_args: next_pref,
                                    explicit_arity: Some(arity.saturating_sub(supplied)),
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    loop {
        let used_ids = collect_used_ssa_ids(f);
        let mut removed = false;
        for blk in &mut f.blocks {
            let before = blk.ops.len();
            blk.ops.retain(|op| {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } = op
                    && op_name == "hloml.apply"
                {
                    let cl_v = hloml_op_at(operands, 0);
                    let res = hloml_op_at(results, 0);
                    if !used_ids.contains(&res.id)
                        && let Some(kc) = known_closures.get(&cl_v.id)
                    {
                        let supplied = operands.len().saturating_sub(1);
                        let expected_rem = fn_sigs
                            .get(&kc.callee)
                            .map_or(0, |(pts, _)| pts.len().saturating_sub(kc.prefix_args.len()));
                        let arity = kc.explicit_arity.unwrap_or(expected_rem);
                        if supplied > 0 && supplied < arity {
                            return false;
                        }
                    }
                }
                true
            });
            if blk.ops.len() != before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
}

/// Counts total operand references to every SSA value ID across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Mapping from [`SsaVal::id`] to total operand use count.
pub(super) fn count_ssa_uses(fn_spec: &FunctionSpec) -> BTreeMap<u32, usize> {
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
                    for v in operands {
                        let slot = counts.entry(v.id).or_insert(0);
                        *slot = slot.saturating_add(1);
                    }
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    for v in args {
                        let slot = counts.entry(v.id).or_insert(0);
                        *slot = slot.saturating_add(1);
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    let c_slot = counts.entry(cond.id).or_insert(0);
                    *c_slot = c_slot.saturating_add(1);
                    for v in true_args.iter().chain(false_args.iter()) {
                        let slot = counts.entry(v.id).or_insert(0);
                        *slot = slot.saturating_add(1);
                    }
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    let f_slot = counts.entry(flag.id).or_insert(0);
                    *f_slot = f_slot.saturating_add(1);
                    for v in default_args {
                        let slot = counts.entry(v.id).or_insert(0);
                        *slot = slot.saturating_add(1);
                    }
                    for (_, _, c_args) in cases {
                        for v in c_args {
                            let slot = counts.entry(v.id).or_insert(0);
                            *slot = slot.saturating_add(1);
                        }
                    }
                }
            }
        }
    }
    counts
}

/// Merges single-use curried `hloml.apply(hloml.apply(f, [a..]), [b..])` chains into `hloml.apply(f, [a.., b..])`.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to coalesce in place.
pub fn coalesce_chained_applies(fn_spec: &mut FunctionSpec) {
    let mut next_ssa = fn_spec.num_ssa_vals;
    loop {
        let use_counts = count_ssa_uses(fn_spec);
        let mut merges: BTreeMap<u32, (SsaVal, Vec<SsaVal>)> = BTreeMap::new();

        for blk in &fn_spec.blocks {
            let mut pending: BTreeMap<u32, (SsaVal, Vec<SsaVal>)> = BTreeMap::new();
            for op in &blk.ops {
                match op {
                    OpKind::Generic {
                        op_name,
                        operands,
                        results,
                        ..
                    } if op_name == "hloml.apply" => {
                        let callee_v = hloml_op_at(operands, 0);
                        let res = hloml_op_at(results, 0);
                        let cur_args = operands.get(1..).map_or_else(Vec::new, <[SsaVal]>::to_vec);
                        if let Some((root_cl, prev_args)) = pending.remove(&callee_v.id) {
                            merges.insert(callee_v.id, (root_cl, prev_args));
                            pending.clear();
                        } else {
                            pending.clear();
                            if res.ty == MlirType::Hloml(HlomlType::Closure)
                                && use_counts.get(&res.id) == Some(&1)
                                && !cur_args.is_empty()
                            {
                                pending.insert(res.id, (callee_v, cur_args));
                            }
                        }
                    }
                    OpKind::Generic { op_name, .. } if is_pure_hloml_op(op_name) => {}
                    OpKind::Generic { .. }
                    | OpKind::FuncCall { .. }
                    | OpKind::FuncReturn { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. } => {
                        pending.clear();
                    }
                }
            }
        }

        if merges.is_empty() {
            break;
        }

        for blk in &mut fn_spec.blocks {
            let old_ops = std::mem::take(&mut blk.ops);
            let mut new_ops = Vec::with_capacity(old_ops.len());
            for op in old_ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = &op
                    && op_name == "hloml.apply"
                {
                    let res = hloml_op_at(results, 0);
                    if merges.contains_key(&res.id) {
                        continue;
                    }
                    let callee_v = hloml_op_at(operands, 0);
                    if let Some((root_cl, prev_args)) = merges.get(&callee_v.id) {
                        let cur_args = operands.get(1..).unwrap_or_default();
                        let mut combined =
                            Vec::with_capacity(prev_args.len().saturating_add(cur_args.len()));
                        combined.extend_from_slice(prev_args);
                        combined.extend_from_slice(cur_args);
                        let hom_args =
                            homogenize_variadic_vals(&combined, &mut next_ssa, &mut new_ops);
                        let mut final_ops = Vec::with_capacity(hom_args.len().saturating_add(1));
                        final_ops.push(*root_cl);
                        final_ops.extend(hom_args);
                        new_ops.push(OpKind::Generic {
                            op_name: String::from("hloml.apply"),
                            operands: final_ops,
                            results: results.clone(),
                            attrs: attrs.clone(),
                        });
                        continue;
                    }
                }
                new_ops.push(op);
            }
            blk.ops = new_ops;
        }
    }
    fn_spec.num_ssa_vals = next_ssa;
}

/// Collapses unconditional `cf.br ^dst` edges where `^dst` is a non-entry block with predecessor count `1`.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to simplify in place.
pub(super) fn collapse_trivial_jump_chains(fn_spec: &mut FunctionSpec) {
    remove_unreachable_blocks(fn_spec);
    loop {
        let n = fn_spec.blocks.len();
        let mut pred_counts = vec![0_usize; n];
        for blk in &fn_spec.blocks {
            for op in &blk.ops {
                match op {
                    OpKind::CfBr { dest, .. } => {
                        let _ = pred_counts
                            .get_mut(block_idx_usize(*dest))
                            .map(|c| *c = c.saturating_add(1));
                    }
                    OpKind::CfCondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        for d in [true_dest, false_dest] {
                            let _ = pred_counts
                                .get_mut(block_idx_usize(*d))
                                .map(|c| *c = c.saturating_add(1));
                        }
                    }
                    OpKind::CfSwitch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        let _ = pred_counts
                            .get_mut(block_idx_usize(*default_dest))
                            .map(|c| *c = c.saturating_add(1));
                        for (_, c_dest, _) in cases {
                            let _ = pred_counts
                                .get_mut(block_idx_usize(*c_dest))
                                .map(|c| *c = c.saturating_add(1));
                        }
                    }
                    OpKind::Generic { .. }
                    | OpKind::FuncCall { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
        }

        let mut merge_pair: Option<(usize, usize, Vec<SsaVal>)> = None;
        for (src_idx, blk) in fn_spec.blocks.iter().enumerate() {
            if let Some(OpKind::CfBr { dest, args }) = blk.ops.last() {
                let dst_idx = block_idx_usize(*dest);
                if dst_idx != src_idx && pred_counts.get(dst_idx) == Some(&1) {
                    merge_pair = Some((src_idx, dst_idx, args.clone()));
                    break;
                }
            }
        }

        let Some((src_idx, dst_idx, br_args)) = merge_pair else {
            break;
        };
        let mut dst_params = Vec::new();
        let mut dst_ops = Vec::new();
        let _ = fn_spec.blocks.get_mut(dst_idx).map(|dst_blk| {
            dst_params = std::mem::take(&mut dst_blk.args);
            dst_ops = std::mem::take(&mut dst_blk.ops);
        });
        let mut subst = BTreeMap::new();
        for (p, a) in dst_params.iter().zip(br_args.iter()) {
            subst.insert(p.id, *a);
        }
        for op in &mut dst_ops {
            rewrite_op_operands(op, &subst);
        }
        let _ = fn_spec.blocks.get_mut(src_idx).map(|src_blk| {
            let _ = src_blk.ops.pop();
            src_blk.ops.append(&mut dst_ops);
        });
        for blk in &mut fn_spec.blocks {
            for op in &mut blk.ops {
                rewrite_op_operands(op, &subst);
            }
        }
        remove_unreachable_blocks(fn_spec);
    }
    fold_single_predecessor_block_args(fn_spec);
}

/// Homogeneous closure layout `(callee, arity, num_caps)` shared across every element of a local array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HomogeneousClosureShape {
    /// Target function symbol bound by every `hloml.make_closure` stored into the array.
    pub(super) callee: String,
    /// Exact saturation arity recorded on every `hloml.make_closure`.
    pub(super) arity: usize,
    /// Exact captured environment word count (`operands.len()`) on every `hloml.make_closure`.
    pub(super) num_caps: usize,
}

/// Pair `(alias_roots, closure_shapes)` scanned across a single [`FunctionSpec`].
pub(super) type FnClosureShapeScan = (BTreeMap<u32, u32>, BTreeMap<u32, HomogeneousClosureShape>);

/// Module-wide `(arg_types, ret_types)` function signature table.
pub(super) type HomogeneousFnSigMap = BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>;

/// Call-site signature and operand bundle `(param_tys, ret_tys, supplied_args, call_res)`.
pub(super) type ClosureArrayCallSite<'a> = (&'a [MlirType], &'a [MlirType], &'a [SsaVal], SsaVal);

/// Scans `f` for `box_val`/`unbox_val` alias chains and single-function `hloml.make_closure` shapes.
///
/// # Arguments
/// * `f` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Pair `(alias_root, closure_shapes)`.
pub(super) fn collect_fn_closure_shapes(f: &FunctionSpec) -> FnClosureShapeScan {
    let mut alias_root: BTreeMap<u32, u32> = BTreeMap::new();
    let mut shapes: BTreeMap<u32, HomogeneousClosureShape> = BTreeMap::new();
    for blk in &f.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res_id = hloml_op_at(results, 0).id;
                match op_name.as_str() {
                    "hloml.box_val" | "hloml.unbox_val" => {
                        let src = hloml_op_at(operands, 0).id;
                        let root = alias_root.get(&src).copied().unwrap_or(src);
                        alias_root.insert(res_id, root);
                    }
                    "hloml.make_closure" => {
                        if let (Some(MlirAttr::SymRef(callee)), Some(MlirAttr::I64(ar))) =
                            (find_attr(attrs, "callee"), find_attr(attrs, "arity"))
                            && let Ok(arity) = usize::try_from(*ar)
                            && arity >= 1
                        {
                            shapes.insert(
                                res_id,
                                HomogeneousClosureShape {
                                    callee: callee.clone(),
                                    arity,
                                    num_caps: operands.len(),
                                },
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (alias_root, shapes)
}

/// Discovers non-escaping local arrays in `f` whose initial and mutated elements all share one
/// [`HomogeneousClosureShape`].
///
/// # Arguments
/// * `f` - Inspected [`FunctionSpec`].
/// * `alias_root` - `box_val`/`unbox_val` canonical root map.
/// * `shapes` - Known `hloml.make_closure` shape table.
///
/// # Returns
/// Map from verified array SSA ID to its shared [`HomogeneousClosureShape`].
pub(super) fn collect_verified_closure_arrays(
    f: &FunctionSpec,
    alias_root: &BTreeMap<u32, u32>,
    shapes: &BTreeMap<u32, HomogeneousClosureShape>,
) -> BTreeMap<u32, HomogeneousClosureShape> {
    let root_of = |id: u32| alias_root.get(&id).copied().unwrap_or(id);
    let mut cands: BTreeMap<u32, HomogeneousClosureShape> = BTreeMap::new();
    for blk in &f.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res_id = hloml_op_at(results, 0).id;
                match op_name.as_str() {
                    "hloml.construct_array" | "hloml.construct_iarray" => {
                        if let Some(first_op) = operands.first()
                            && let Some(first_sh) = shapes.get(&root_of(first_op.id))
                            && operands
                                .iter()
                                .skip(1)
                                .all(|o| shapes.get(&root_of(o.id)) == Some(first_sh))
                        {
                            cands.insert(res_id, first_sh.clone());
                        }
                    }
                    "hloml.external_call" => {
                        if matches!(
                            find_attr(attrs, "callee"),
                            Some(MlirAttr::Str(s)) if s == "caml_make_vect"
                        ) && let Some(init_sh) =
                            shapes.get(&root_of(hloml_op_at(operands, 1).id))
                        {
                            cands.insert(res_id, init_sh.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if cands.is_empty() {
        return cands;
    }
    prune_escaping_closure_arrays(f, alias_root, shapes, &mut cands);
    cands
}

/// Removes candidate closure arrays from `cands` if they escape or receive non-conforming stores in `f`.
///
/// # Arguments
/// * `f` - Inspected [`FunctionSpec`].
/// * `alias_root` - `box_val`/`unbox_val` canonical root map.
/// * `shapes` - Known `hloml.make_closure` shape table.
/// * `cands` - Mutable candidate map pruned in place.
pub(super) fn prune_escaping_closure_arrays(
    f: &FunctionSpec,
    alias_root: &BTreeMap<u32, u32>,
    shapes: &BTreeMap<u32, HomogeneousClosureShape>,
    cands: &mut BTreeMap<u32, HomogeneousClosureShape>,
) {
    let root_of = |id: u32| alias_root.get(&id).copied().unwrap_or(id);
    for blk in &f.blocks {
        for op in &blk.ops {
            match op {
                OpKind::CfBr { args, .. }
                | OpKind::FuncCall { args, .. }
                | OpKind::FuncReturn { operands: args } => {
                    for v in args {
                        cands.remove(&root_of(v.id));
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    cands.remove(&root_of(cond.id));
                    for v in true_args.iter().chain(false_args.iter()) {
                        cands.remove(&root_of(v.id));
                    }
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    cands.remove(&root_of(flag.id));
                    for v in default_args {
                        cands.remove(&root_of(v.id));
                    }
                    for (_, _, c_args) in cases {
                        for v in c_args {
                            cands.remove(&root_of(v.id));
                        }
                    }
                }
                OpKind::Generic {
                    op_name, operands, ..
                } => match op_name.as_str() {
                    "hloml.box_val" | "hloml.unbox_val" => {}
                    "hloml.array_get" | "hloml.array_len" => {
                        for v in operands.iter().skip(1) {
                            cands.remove(&root_of(v.id));
                        }
                    }
                    "hloml.mutate_field" | "hloml.array_set" => {
                        for v in operands.iter().skip(1) {
                            cands.remove(&root_of(v.id));
                        }
                        let arr_r = root_of(hloml_op_at(operands, 0).id);
                        let val_r = root_of(hloml_op_at(operands, 2).id);
                        if cands
                            .get(&arr_r)
                            .is_some_and(|exp| shapes.get(&val_r) != Some(exp))
                        {
                            cands.remove(&arr_r);
                        }
                    }
                    _ => {
                        for v in operands {
                            cands.remove(&root_of(v.id));
                        }
                    }
                },
            }
        }
    }
}

/// Emits payload environment projections (`words 2 .. 2 + num_caps`) and a direct `FuncCall`
/// replacing an exact-arity `hloml.apply` on an element of a homogeneous closure array.
///
/// # Arguments
/// * `cl_op` - Loaded closure [`SsaVal`].
/// * `shape` - Verified [`HomogeneousClosureShape`].
/// * `site` - [`ClosureArrayCallSite`] signature and argument bundle.
/// * `next_ssa` - Monotonic SSA counter.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// Coerced call result [`SsaVal`] matching `res.ty`.
pub(super) fn emit_closure_array_direct_call(
    cl_op: SsaVal,
    shape: &HomogeneousClosureShape,
    site: ClosureArrayCallSite<'_>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) -> SsaVal {
    let (param_tys, ret_tys, supplied, res) = site;
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let cl_val = coerce_hloml_val(cl_op, val_ty, next_ssa, new_ops);
    let mut full_args = Vec::with_capacity(param_tys.len());
    for (cap_idx, &cap_pty) in param_tys.iter().take(shape.num_caps).enumerate() {
        let word_ofs = i64::try_from(cap_idx.saturating_add(2)).unwrap_or(2);
        let raw_c = SsaVal {
            id: *next_ssa,
            ty: MlirType::Builtin(BuiltinScalarType::I64),
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![raw_c],
            attrs: vec![(String::from("value"), MlirAttr::I64(word_ofs))],
        });
        let idx_int = SsaVal {
            id: *next_ssa,
            ty: MlirType::Hloml(HlomlType::Int),
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.const_int"),
            operands: vec![raw_c],
            results: vec![idx_int],
            attrs: Vec::new(),
        });
        let raw_cap = SsaVal {
            id: *next_ssa,
            ty: val_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.project_field"),
            operands: vec![cl_val, idx_int],
            results: vec![raw_cap],
            attrs: Vec::new(),
        });
        full_args.push(coerce_hloml_val(raw_cap, cap_pty, next_ssa, new_ops));
    }
    for (&sup_arg, &arg_pty) in supplied.iter().zip(param_tys.iter().skip(shape.num_caps)) {
        full_args.push(coerce_hloml_val(sup_arg, arg_pty, next_ssa, new_ops));
    }
    let fn_ret_ty = ret_tys.first().copied().unwrap_or(res.ty);
    let call_out = SsaVal {
        id: *next_ssa,
        ty: fn_ret_ty,
    };
    *next_ssa = next_ssa.saturating_add(1);
    new_ops.push(OpKind::FuncCall {
        callee: shape.callee.clone(),
        args: full_args,
        results: vec![call_out],
    });
    coerce_hloml_val(call_out, res.ty, next_ssa, new_ops)
}

/// Rewrites exact-arity `hloml.apply` sites fed by verified homogeneous closure arrays in `f`.
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] to rewrite.
/// * `fn_sigs` - Module signature table.
///
/// # Returns
/// `true` if at least one `hloml.apply` site in `f` was rewritten to a direct `FuncCall`.
pub(super) fn rewrite_closure_array_applies_in_fn(
    f: &mut FunctionSpec,
    fn_sigs: &HomogeneousFnSigMap,
) -> bool {
    let (mut alias_root, shapes) = collect_fn_closure_shapes(f);
    let cands = collect_verified_closure_arrays(f, &alias_root, &shapes);
    if cands.is_empty() {
        return false;
    }
    let mut slot_shapes: BTreeMap<u32, HomogeneousClosureShape> = BTreeMap::new();
    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = f.num_ssa_vals;
    let mut changed = false;

    for blk in &mut f.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());
        for mut op in old_ops {
            rewrite_op_operands(&mut op, &subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = &op
            {
                let res = hloml_op_at(results, 0);
                match op_name.as_str() {
                    "hloml.box_val" | "hloml.unbox_val" => {
                        let src = hloml_op_at(operands, 0).id;
                        let r = alias_root.get(&src).copied().unwrap_or(src);
                        alias_root.insert(res.id, r);
                    }
                    "hloml.array_get" => {
                        let arr_id = hloml_op_at(operands, 0).id;
                        let arr_r = alias_root.get(&arr_id).copied().unwrap_or(arr_id);
                        if let Some(sh) = cands.get(&arr_r) {
                            slot_shapes.insert(res.id, sh.clone());
                        }
                    }
                    "hloml.apply" => {
                        let cl_op = hloml_op_at(operands, 0);
                        let cl_r = alias_root.get(&cl_op.id).copied().unwrap_or(cl_op.id);
                        let supplied = operands.get(1..).unwrap_or_default();
                        if let Some(sh) = slot_shapes.get(&cl_r)
                            && supplied.len() == sh.arity
                            && let Some((param_tys, ret_tys)) = fn_sigs.get(&sh.callee)
                            && param_tys.len() == sh.num_caps.saturating_add(sh.arity)
                        {
                            let direct_val = emit_closure_array_direct_call(
                                cl_op,
                                sh,
                                (param_tys, ret_tys, supplied, res),
                                &mut next_ssa,
                                &mut new_ops,
                            );
                            subst.insert(res.id, direct_val);
                            changed = true;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    f.num_ssa_vals = next_ssa;
    changed
}

/// Devirtualizes exact-arity `hloml.apply` calls on closures loaded from non-escaping local arrays
/// (`Array.init`, `Array.make`, `[| ... |]`) whose elements all share a single `(callee, arity, num_caps)`.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to optimize in place.
///
/// # Returns
/// `true` if at least one closure-table `hloml.apply` in `module_spec` was rewritten to a direct `FuncCall`.
pub fn devirtualize_homogeneous_closure_arrays(module_spec: &mut MlirModuleSpec) -> bool {
    let fn_sigs: HomogeneousFnSigMap = module_spec
        .functions
        .iter()
        .map(|f| {
            (
                f.sym_name.clone(),
                (f.arg_types.clone(), f.ret_types.clone()),
            )
        })
        .collect();
    let mut any_changed = false;
    for f in &mut module_spec.functions {
        if rewrite_closure_array_applies_in_fn(f, &fn_sigs) {
            any_changed = true;
        }
    }
    any_changed
}
