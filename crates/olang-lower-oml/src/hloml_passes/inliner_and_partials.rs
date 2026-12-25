// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Call-graph intra-unit inlining, self-recursive loop peeling, and partial-combinator specialization.

use super::closure_devirt::{
    KnownClosure, coalesce_chained_applies, collapse_trivial_jump_chains, count_ssa_uses,
    devirtualize_closures_round, prune_dead_partial_applies, record_known_closure_def,
};
use super::const_fold_dce::fold_scalars_and_unbox_in_fn;
use super::escape_stack_alloc::{
    collect_backedge_block_edges, collect_packed_modules_in_fn, prune_dead_private_functions,
};
use super::{
    coerce_hloml_val, collect_mutated_ssa_ids, find_attr, fold_pack_unpack_and_box_in_fn,
    hloml_op_at, homogenize_variadic_vals, prescan_immutable_fn_defs,
};
use crate::sroa_refs::remap_block_id;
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
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Counts total operations across all basic blocks of `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to measure.
///
/// # Returns
/// Total operation count.
pub(super) fn total_ops_in_fn(fn_spec: &FunctionSpec) -> usize {
    fn_spec
        .blocks
        .iter()
        .fold(0_usize, |acc, b| acc.saturating_add(b.ops.len()))
}

/// Builds a direct `FuncCall` adjacency map (`caller_sym -> BTreeSet<callee_sym>`) for `functions`.
///
/// # Arguments
/// * `functions` - Slice of [`FunctionSpec`]s in the module.
///
/// # Returns
/// Direct call adjacency map.
pub(super) fn build_module_call_graph(
    functions: &[FunctionSpec],
) -> BTreeMap<String, BTreeSet<String>> {
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for f in functions {
        let entry = graph.entry(f.sym_name.clone()).or_default();
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::FuncCall { callee, .. } = op {
                    entry.insert(callee.clone());
                }
            }
        }
    }
    graph
}

/// Checks whether `start` can reach `goal` via `>= 1` `FuncCall` hops in `graph`.
///
/// # Arguments
/// * `graph` - Direct call graph produced by [`build_module_call_graph`].
/// * `start` - Source symbol name.
/// * `goal` - Target symbol name.
///
/// # Returns
/// `true` if `goal` is transitively reachable from `start`.
pub(super) fn call_graph_reaches(
    graph: &BTreeMap<String, BTreeSet<String>>,
    start: &str,
    goal: &str,
) -> bool {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut worklist: Vec<&str> = graph
        .get(start)
        .into_iter()
        .flat_map(|s| s.iter().map(String::as_str))
        .collect();
    while let Some(cur) = worklist.pop() {
        if cur == goal {
            return true;
        }
        if visited.insert(cur) {
            worklist.extend(
                graph
                    .get(cur)
                    .into_iter()
                    .flat_map(|s| s.iter().map(String::as_str)),
            );
        }
    }
    false
}

/// Allocates fresh SSA IDs for every block parameter and operation result across `src_fn`.
///
/// # Arguments
/// * `src_fn` - Source [`FunctionSpec`] being cloned into a caller.
/// * `next_ssa` - Mutable SSA allocator of the caller.
///
/// # Returns
/// Mapping from `src_fn` SSA ID to freshly minted caller [`SsaVal`].
pub(super) fn preallocate_cloned_ssa_map(
    src_fn: &FunctionSpec,
    next_ssa: &mut u32,
) -> BTreeMap<u32, SsaVal> {
    let mut ssa_map = BTreeMap::new();
    for blk in &src_fn.blocks {
        for arg in &blk.args {
            let fresh = SsaVal {
                id: *next_ssa,
                ty: arg.ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            ssa_map.insert(arg.id, fresh);
        }
        for op in &blk.ops {
            match op {
                OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
                    for r in results {
                        let fresh = SsaVal {
                            id: *next_ssa,
                            ty: r.ty,
                        };
                        *next_ssa = next_ssa.saturating_add(1);
                        ssa_map.insert(r.id, fresh);
                    }
                }
                OpKind::FuncReturn { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. } => {}
            }
        }
    }
    ssa_map
}

/// Splits `caller.blocks[blk_idx]` around `op_idx`, returning `(ops_before, ops_after)`.
///
/// # Arguments
/// * `caller` - Mutable [`FunctionSpec`].
/// * `site` - `(blk_idx, op_idx)` of the split operation.
///
/// # Returns
/// Pair `(pre_ops, post_ops)` excluding the operation at `op_idx`.
pub(super) fn split_block_ops_around_index(
    caller: &mut FunctionSpec,
    site: (usize, usize),
) -> (Vec<OpKind>, Vec<OpKind>) {
    let (blk_idx, op_idx) = site;
    let mut pre = Vec::new();
    let mut post = Vec::new();
    let _ = caller.blocks.get_mut(blk_idx).map(|host_blk| {
        let all_ops = std::mem::take(&mut host_blk.ops);
        for (idx, op) in all_ops.into_iter().enumerate() {
            if idx < op_idx {
                pre.push(op);
            } else if idx > op_idx {
                post.push(op);
            }
        }
    });
    (pre, post)
}

/// Clones any non-`FuncReturn` [`OpKind`], or returns `Err(operands)` when `op` is `FuncReturn`.
///
/// # Arguments
/// * `op` - Source [`OpKind`].
/// * `ssa_map` - SSA remapping table.
/// * `blk_remap` - Block ID remapping table.
///
/// # Returns
/// `Ok(remapped_op)` for non-return ops.
///
/// # Errors
/// Returns `Err(operands)` containing the return operand slice when `op` is `OpKind::FuncReturn`.
pub(super) fn clone_mapped_non_return_op<'a>(
    op: &'a OpKind,
    ssa_map: &BTreeMap<u32, SsaVal>,
    blk_remap: &BTreeMap<u32, BlockId>,
) -> Result<OpKind, &'a [SsaVal]> {
    let mv = |v: SsaVal| ssa_map.get(&v.id).copied().unwrap_or(v);
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => Ok(OpKind::Generic {
            op_name: op_name.clone(),
            operands: operands.iter().map(|&v| mv(v)).collect(),
            results: results.iter().map(|&r| mv(r)).collect(),
            attrs: attrs.clone(),
        }),
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => Ok(OpKind::FuncCall {
            callee: callee.clone(),
            args: args.iter().map(|&v| mv(v)).collect(),
            results: results.iter().map(|&r| mv(r)).collect(),
        }),
        OpKind::CfBr { dest, args } => Ok(OpKind::CfBr {
            dest: remap_block_id(*dest, blk_remap),
            args: args.iter().map(|&v| mv(v)).collect(),
        }),
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => Ok(OpKind::CfCondBr {
            cond: mv(*cond),
            true_dest: remap_block_id(*true_dest, blk_remap),
            true_args: true_args.iter().map(|&v| mv(v)).collect(),
            false_dest: remap_block_id(*false_dest, blk_remap),
            false_args: false_args.iter().map(|&v| mv(v)).collect(),
        }),
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => Ok(OpKind::CfSwitch {
            flag: mv(*flag),
            default_dest: remap_block_id(*default_dest, blk_remap),
            default_args: default_args.iter().map(|&v| mv(v)).collect(),
            cases: cases
                .iter()
                .map(|(cv, c_dest, c_args)| {
                    (
                        *cv,
                        remap_block_id(*c_dest, blk_remap),
                        c_args.iter().map(|&v| mv(v)).collect(),
                    )
                })
                .collect(),
        }),
        OpKind::FuncReturn { operands } => Err(operands.as_slice()),
    }
}

/// Shifts every [`BlockId`] strictly greater than `split_blk` by `+ delta` inside `ops`.
///
/// # Arguments
/// * `ops` - Mutable [`OpKind`] slice.
/// * `split_blk` - Split block index (`BlockId`s `<= split_blk` stay unchanged).
/// * `delta` - Number of newly spliced blocks inserted after `split_blk`.
pub(super) fn shift_block_targets_after(ops: &mut [OpKind], split_blk: u32, delta: u32) {
    let shift = |b: &mut BlockId| {
        if b.raw() > split_blk {
            *b = BlockId::new(b.raw().saturating_add(delta));
        }
    };
    for op in ops {
        match op {
            OpKind::CfBr { dest, .. } => shift(dest),
            OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            } => {
                shift(true_dest);
                shift(false_dest);
            }
            OpKind::CfSwitch {
                default_dest,
                cases,
                ..
            } => {
                shift(default_dest);
                for (_, c_dest, _) in cases {
                    shift(c_dest);
                }
            }
            OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
        }
    }
}

/// Inlines `callee_fn` into `caller` at the `FuncCall` located at `(blk_idx, op_idx)`.
///
/// # Arguments
/// * `caller` - Host [`FunctionSpec`] modified in place.
/// * `site` - `(blk_idx, op_idx)` of the `OpKind::FuncCall` to inline.
/// * `call_io` - `(call_args, call_results)` extracted from the call site.
/// * `callee_fn` - Non-empty [`FunctionSpec`] definition to clone.
pub(super) fn clone_and_inline_call_site(
    caller: &mut FunctionSpec,
    site: (usize, usize),
    call_io: (&[SsaVal], &[SsaVal]),
    callee_fn: &FunctionSpec,
) {
    let (blk_idx, op_idx) = site;
    let (call_args, call_results) = call_io;
    let split_blk_u32 = u32::try_from(blk_idx).unwrap_or(0);
    let site_op_u32 = u32::try_from(op_idx).unwrap_or(0);
    let site_loc = call_results
        .first()
        .and_then(|r| caller.debug.ssa_locs.get(&r.id))
        .or_else(|| caller.debug.op_locs.get(&(split_blk_u32, site_op_u32)))
        .or(caller.debug.fn_loc.as_ref())
        .cloned();
    let (mut pre_ops, mut post_ops) = split_block_ops_around_index(caller, site);
    let mut next_ssa = caller.num_ssa_vals;
    let ssa_map = preallocate_cloned_ssa_map(callee_fn, &mut next_ssa);
    for (&callee_id, &mapped_ssa) in &ssa_map {
        if let Some(c_loc) = callee_fn
            .debug
            .ssa_locs
            .get(&callee_id)
            .or(callee_fn.debug.fn_loc.as_ref())
        {
            let chained = site_loc
                .as_ref()
                .map_or_else(|| c_loc.clone(), |cl| c_loc.with_outer_inlined_at(cl));
            caller.debug.ssa_locs.insert(mapped_ssa.id, chained);
        }
    }
    let base_blk = split_blk_u32.saturating_add(1);
    let callee_blk_count = u32::try_from(callee_fn.blocks.len()).unwrap_or(0);
    let inserted_blk_count = callee_blk_count.saturating_add(1);
    let after_blk_id = BlockId::new(base_blk.saturating_add(callee_blk_count));

    for host_blk in &mut caller.blocks {
        shift_block_targets_after(&mut host_blk.ops, split_blk_u32, inserted_blk_count);
    }
    shift_block_targets_after(&mut pre_ops, split_blk_u32, inserted_blk_count);
    shift_block_targets_after(&mut post_ops, split_blk_u32, inserted_blk_count);

    let blk_remap: BTreeMap<u32, BlockId> = (0..callee_blk_count)
        .map(|i| (i, BlockId::new(base_blk.saturating_add(i))))
        .collect();
    let coerced_entry_args: Vec<SsaVal> = call_args
        .iter()
        .zip(callee_fn.arg_types.iter())
        .map(|(&arg_v, &pty)| coerce_hloml_val(arg_v, pty, &mut next_ssa, &mut pre_ops))
        .collect();
    pre_ops.push(OpKind::CfBr {
        dest: BlockId::new(base_blk),
        args: coerced_entry_args,
    });
    let _ = caller.blocks.get_mut(blk_idx).map(|hb| hb.ops = pre_ops);

    let mut cloned_blocks = Vec::with_capacity(callee_fn.blocks.len().saturating_add(1));
    for c_blk in &callee_fn.blocks {
        let mapped_args: Vec<SsaVal> = c_blk
            .args
            .iter()
            .map(|a| ssa_map.get(&a.id).copied().unwrap_or(*a))
            .collect();
        let mut mapped_ops = Vec::with_capacity(c_blk.ops.len());
        for c_op in &c_blk.ops {
            match clone_mapped_non_return_op(c_op, &ssa_map, &blk_remap) {
                Ok(cloned_op) => mapped_ops.push(cloned_op),
                Err(operands) => {
                    let out_vals: Vec<SsaVal> = operands
                        .iter()
                        .zip(call_results.iter())
                        .map(|(&ret_v, &res_spec)| {
                            let mv = ssa_map.get(&ret_v.id).copied().unwrap_or(ret_v);
                            coerce_hloml_val(mv, res_spec.ty, &mut next_ssa, &mut mapped_ops)
                        })
                        .collect();
                    mapped_ops.push(OpKind::CfBr {
                        dest: after_blk_id,
                        args: out_vals,
                    });
                }
            }
        }
        cloned_blocks.push(BlockSpec {
            args: mapped_args,
            ops: mapped_ops,
        });
    }
    cloned_blocks.push(BlockSpec {
        args: call_results.to_vec(),
        ops: post_ops,
    });
    let insert_at = blk_idx.saturating_add(1).min(caller.blocks.len());
    let _ = caller.blocks.splice(insert_at..insert_at, cloned_blocks);
    caller.num_ssa_vals = next_ssa;
    collapse_trivial_jump_chains(caller);
}

/// Scheduling filter distinguishing pre-specialization call inlining from post-devirtualization cleanup.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InlineSiteFilter<'a> {
    /// Standalone / pre-`specialize_modules` pass: inline all eligible helpers except direct
    /// non-higher-order `!hloml.module` specialization targets.
    PreSpecialize,
    /// Post-devirtualization pass: inline synthesized `__partial_` / `__funcspec_` helpers,
    /// module-unpacking helpers, and 0-capture helpers while preserving `__modspec_` & captured-closure calls.
    PostDevirtualize(&'a BTreeSet<String>),
}

/// Checks whether `callee_fn` satisfies the cost (`<= max_ops`) and acyclic helper shape bounds.
///
/// # Arguments
/// * `callee_fn` - Candidate [`FunctionSpec`] after trivial jump collapsing.
/// * `max_ops` - Maximum allowed total operation count.
///
/// # Returns
/// `true` when `callee_fn` is non-empty, `<= max_ops`, `<= 4` blocks, and acyclic.
pub(super) fn is_inlineable_helper_shape(callee_fn: &FunctionSpec, max_ops: usize) -> bool {
    callee_fn.debug.inline_policy != olang_mlir::builder::FunctionInlinePolicy::Never
        && !callee_fn.blocks.is_empty()
        && callee_fn.blocks.len() <= 4
        && total_ops_in_fn(callee_fn) <= max_ops
        && collect_backedge_block_edges(callee_fn).is_empty()
}

/// Checks whether `callee_fn` contains a higher-order `hloml.apply` or `hloml.unpack_module`.
///
/// # Arguments
/// * `callee_fn` - Candidate [`FunctionSpec`].
/// * `target_op` - Operation name to search for.
///
/// # Returns
/// `true` if any operation in `callee_fn` has `op_name == target_op`.
pub(super) fn fn_contains_generic_op(callee_fn: &FunctionSpec, target_op: &str) -> bool {
    callee_fn.blocks.iter().any(|b| {
        b.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, .. } if op_name == target_op
            )
        })
    })
}

/// Collects symbols referenced in `hloml.make_closure` with `>= 1` captured environment operands.
///
/// # Arguments
/// * `functions` - Module [`FunctionSpec`] slice.
///
/// # Returns
/// Set of closure callee symbol names that capture non-empty environments.
pub(super) fn collect_env_capturing_closure_callees(
    functions: &[FunctionSpec],
) -> BTreeSet<String> {
    let mut syms = BTreeSet::new();
    for f in functions {
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    attrs,
                    ..
                } = op
                    && op_name == "hloml.make_closure"
                    && !operands.is_empty()
                    && let Some(MlirAttr::SymRef(s)) = find_attr(attrs, "callee")
                {
                    syms.insert(s.clone());
                }
            }
        }
    }
    syms
}

/// Selected call site `((blk_idx, op_idx), call_args, call_results, callee_fn)` for inlining.
pub(super) type ChosenInlineSite = ((usize, usize), Vec<SsaVal>, Vec<SsaVal>, FunctionSpec);

/// Runs cost-bounded (`<= 28` ops) non-recursive intra-unit `FuncCall` inlining under `filter`.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to transform in place.
/// * `filter` - [`InlineSiteFilter`] controlling module-specialization and closure-capture preservation.
pub(super) fn inline_intra_unit_calls_filtered(
    module_spec: &mut MlirModuleSpec,
    filter: InlineSiteFilter<'_>,
) {
    for f in &mut module_spec.functions {
        if !f.blocks.is_empty() {
            collapse_trivial_jump_chains(f);
        }
    }

    for _round in 0..3_u8 {
        let call_graph = build_module_call_graph(&module_spec.functions);
        let fn_map: BTreeMap<String, FunctionSpec> = module_spec
            .functions
            .iter()
            .filter(|f| is_inlineable_helper_shape(f, 28))
            .map(|f| (f.sym_name.clone(), f.clone()))
            .collect();

        let mut any_inlined = false;
        for f in &mut module_spec.functions {
            if f.blocks.is_empty() {
                continue;
            }
            let host_sym = f.sym_name.clone();
            let packed_ids: BTreeSet<u32> = collect_packed_modules_in_fn(f).0.into_keys().collect();

            loop {
                let mut chosen: Option<ChosenInlineSite> = None;
                for (b_idx, blk) in f.blocks.iter().enumerate() {
                    for (o_idx, op) in blk.ops.iter().enumerate() {
                        let OpKind::FuncCall {
                            callee,
                            args,
                            results,
                        } = op
                        else {
                            continue;
                        };
                        if callee == &host_sym || callee.contains("__modspec_") {
                            continue;
                        }
                        let Some(callee_fn) = fn_map.get(callee) else {
                            continue;
                        };
                        if call_graph_reaches(&call_graph, callee, callee) {
                            continue;
                        }
                        let passes_filter = match filter {
                            InlineSiteFilter::PreSpecialize => {
                                let direct_mod_pack = args.iter().any(|a| {
                                    a.ty == MlirType::Hloml(HlomlType::Module)
                                        && packed_ids.contains(&a.id)
                                });
                                !direct_mod_pack || fn_contains_generic_op(callee_fn, "hloml.apply")
                            }
                            InlineSiteFilter::PostDevirtualize(env_captured) => {
                                callee.contains("__partial_")
                                    || callee.contains("__funcspec_")
                                    || callee.contains("__eff_retc_")
                                    || host_sym.contains("__partial_")
                                    || fn_contains_generic_op(callee_fn, "hloml.unpack_module")
                                    || !env_captured.contains(callee)
                            }
                        };
                        if passes_filter {
                            chosen = Some((
                                (b_idx, o_idx),
                                args.clone(),
                                results.clone(),
                                callee_fn.clone(),
                            ));
                            break;
                        }
                    }
                    if chosen.is_some() {
                        break;
                    }
                }

                let Some((site, c_args, c_res, callee_fn)) = chosen else {
                    break;
                };
                clone_and_inline_call_site(f, site, (&c_args, &c_res), &callee_fn);
                any_inlined = true;
            }
            if any_inlined {
                fold_pack_unpack_and_box_in_fn(f);
            }
        }
        if !any_inlined {
            break;
        }
    }
}

/// Inlines non-recursive intra-unit helper `FuncCall`s (`<= 28` ops, single-block or acyclic helper).
///
/// Scheduled before `specialize_modules` and `devirtualize_closures` in [`super::optimize_hloml`] so
/// first-class module helpers such as `apply_first_class packed_mod n1 i` expose `pack_module` /
/// `unpack_module` pairs and specialize to pure register arithmetic.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to inline in place.
pub fn inline_small_intra_unit_calls(module_spec: &mut MlirModuleSpec) {
    inline_intra_unit_calls_filtered(module_spec, InlineSiteFilter::PreSpecialize);
}

/// Temporary marker callee symbol used by [`peel_small_self_recursive_functions`].
pub(super) const PEEL_SELF_MARKER: &str = "__olang_peel_self__";

/// Unrolls one level of non-tail self-recursive `FuncCall`s inside small (`<= 28` ops, exactly `2`
/// non-tail self-calls) acyclic divide-and-conquer functions (`build_tree`, `checksum_tree`, etc.).
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to transform in place.
pub(super) fn peel_small_self_recursive_functions(module_spec: &mut MlirModuleSpec) {
    for f in &mut module_spec.functions {
        if !is_inlineable_helper_shape(f, 28) {
            continue;
        }
        let self_sym = f.sym_name.clone();
        let orig_body = f.clone();
        let mut marked_count = 0_usize;
        for blk in &mut f.blocks {
            let tail_ret_id = match blk.ops.last() {
                Some(OpKind::FuncReturn { operands }) => operands.first().map(|r| r.id),
                _ => None,
            };
            let tail_call_idx = blk.ops.len().wrapping_sub(2);
            for (o_idx, op) in blk.ops.iter_mut().enumerate() {
                if let OpKind::FuncCall {
                    callee, results, ..
                } = op
                    && callee == &self_sym
                    && !(o_idx == tail_call_idx && results.first().map(|r| r.id) == tail_ret_id)
                {
                    callee.clear();
                    callee.push_str(PEEL_SELF_MARKER);
                    marked_count = marked_count.saturating_add(1);
                }
            }
        }
        if marked_count != 2 {
            for blk in &mut f.blocks {
                for op in &mut blk.ops {
                    if let OpKind::FuncCall { callee, .. } = op
                        && callee == PEEL_SELF_MARKER
                    {
                        callee.clone_from(&self_sym);
                    }
                }
            }
            continue;
        }
        while let Some((site, c_args, c_res)) =
            f.blocks.iter().enumerate().find_map(|(b_idx, blk)| {
                blk.ops.iter().enumerate().find_map(|(o_idx, op)| match op {
                    OpKind::FuncCall {
                        callee,
                        args,
                        results,
                    } if callee == PEEL_SELF_MARKER => {
                        Some(((b_idx, o_idx), args.clone(), results.clone()))
                    }
                    OpKind::Generic { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncCall { .. }
                    | OpKind::FuncReturn { .. } => None,
                })
            })
        {
            clone_and_inline_call_site(f, site, (&c_args, &c_res), &orig_body);
        }
        fold_pack_unpack_and_box_in_fn(f);
    }
}

/// Plan describing how a bound argument of a specialized partial combinator is reconstructed.
pub(super) enum BoundArgPlan {
    /// Argument is captured as a single flat value at `cap_idx` with original [`MlirType`].
    DirectCap {
        /// Index into the synthesized closure's flat capture parameter slice.
        cap_idx: usize,
        /// Unboxed/original [`MlirType`] before variadic homogenization.
        orig_ty: MlirType,
    },
    /// Argument was a known local closure reconstructed inside the synthesized function body.
    ReconstructClosure {
        /// Target function symbol of the inner closure.
        callee: String,
        /// Explicit arity attribute of the inner closure.
        arity: usize,
        /// Starting offset in the flat capture parameter slice.
        cap_start: usize,
        /// Original [`MlirType`]s of the inner closure's flat captures.
        orig_cap_tys: Vec<MlirType>,
    },
}

/// Materializes a single [`BoundArgPlan`] inside a synthesized partial-combinator helper body.
///
/// # Arguments
/// * `plan` - [`BoundArgPlan`] entry.
/// * `expected_ty` - Target parameter [`MlirType`] on `@F`.
/// * `formal_caps` - Formal capture parameter [`SsaVal`]s of the helper.
/// * `fn_ssa` - Mutable SSA allocator of the helper.
/// * `body_ops` - Output operation list of the helper.
///
/// # Returns
/// Reconstructed argument [`SsaVal`] of type `expected_ty`.
pub(super) fn emit_bound_arg_from_plan(
    plan: &BoundArgPlan,
    expected_ty: MlirType,
    formal_caps: &[SsaVal],
    fn_ssa: &mut u32,
    body_ops: &mut Vec<OpKind>,
) -> SsaVal {
    match plan {
        BoundArgPlan::DirectCap { cap_idx, orig_ty } => {
            let fc = hloml_op_at(formal_caps, *cap_idx);
            let restored = coerce_hloml_val(fc, *orig_ty, fn_ssa, body_ops);
            coerce_hloml_val(restored, expected_ty, fn_ssa, body_ops)
        }
        BoundArgPlan::ReconstructClosure {
            callee,
            arity,
            cap_start,
            orig_cap_tys,
        } => {
            let mut sub_raw = Vec::with_capacity(orig_cap_tys.len());
            for (offset, &oty) in orig_cap_tys.iter().enumerate() {
                let fc = hloml_op_at(formal_caps, cap_start.saturating_add(offset));
                sub_raw.push(coerce_hloml_val(fc, oty, fn_ssa, body_ops));
            }
            let sub_hom = homogenize_variadic_vals(&sub_raw, fn_ssa, body_ops);
            let rebuilt_cl = SsaVal {
                id: *fn_ssa,
                ty: MlirType::Hloml(HlomlType::Closure),
            };
            *fn_ssa = fn_ssa.saturating_add(1);
            let cl_attrs = vec![
                (
                    String::from("arity"),
                    MlirAttr::I64(i64::try_from(*arity).unwrap_or(1)),
                ),
                (String::from("callee"), MlirAttr::SymRef(callee.clone())),
            ];
            body_ops.push(OpKind::Generic {
                op_name: String::from("hloml.make_closure"),
                operands: sub_hom,
                results: vec![rebuilt_cl],
                attrs: cl_attrs,
            });
            coerce_hloml_val(rebuilt_cl, expected_ty, fn_ssa, body_ops)
        }
    }
}

/// Decomposes `bound_args` into flat capture [`SsaVal`]s and reconstruction [`BoundArgPlan`]s.
///
/// # Arguments
/// * `bound_args` - Bound prefix arguments.
/// * `known_closures` - Active [`KnownClosure`] table.
/// * `boxed_origins` - `hloml.box_val` origin map.
///
/// # Returns
/// Pair `(raw_caps, plans)`.
pub(super) fn build_bound_arg_plans(
    bound_args: &[SsaVal],
    known_closures: &BTreeMap<u32, KnownClosure>,
    boxed_origins: &BTreeMap<u32, SsaVal>,
) -> (Vec<SsaVal>, Vec<BoundArgPlan>) {
    let mut raw_caps: Vec<SsaVal> = Vec::new();
    let mut plans: Vec<BoundArgPlan> = Vec::with_capacity(bound_args.len());
    for &b_val in bound_args {
        let unwrapped = boxed_origins.get(&b_val.id).copied().unwrap_or(b_val);
        if let Some((sub_kc, arity)) = known_closures
            .get(&unwrapped.id)
            .and_then(|kc| kc.explicit_arity.map(|ar| (kc, ar)))
        {
            let cap_start = raw_caps.len();
            let mut orig_cap_tys = Vec::with_capacity(sub_kc.prefix_args.len());
            for &sc in &sub_kc.prefix_args {
                let raw_sc = boxed_origins.get(&sc.id).copied().unwrap_or(sc);
                orig_cap_tys.push(raw_sc.ty);
                raw_caps.push(raw_sc);
            }
            plans.push(BoundArgPlan::ReconstructClosure {
                callee: sub_kc.callee.clone(),
                arity,
                cap_start,
                orig_cap_tys,
            });
        } else {
            let cap_idx = raw_caps.len();
            raw_caps.push(unwrapped);
            plans.push(BoundArgPlan::DirectCap {
                cap_idx,
                orig_ty: unwrapped.ty,
            });
        }
    }
    (raw_caps, plans)
}

/// Synthesizes `@<target>__partial_<id>` for a partial application or closure-capturing combinator.
///
/// # Arguments
/// * `target_fn` - Target [`FunctionSpec`] being partially specialized.
/// * `spec_sym` - Freshly minted private helper symbol name.
/// * `bound_args` - Bound prefix arguments (`0 < bound_args.len() < target_fn.arg_types.len()`).
/// * `res` - Result `!hloml.closure` [`SsaVal`] at the call site.
/// * `known_closures` - Active [`KnownClosure`] table in the caller.
/// * `boxed_origins` - Caller `hloml.box_val` origin map.
/// * `caller_ctx` - Mutable `(next_ssa, out_ops)` of the caller block.
///
/// # Returns
/// Pair `(synthesized_fn_spec, new_known_closure)`.
pub(super) fn synthesize_specialized_partial_fn(
    target_fn: &FunctionSpec,
    spec_sym: String,
    bound_args: &[SsaVal],
    res: SsaVal,
    known_closures: &BTreeMap<u32, KnownClosure>,
    boxed_origins: &BTreeMap<u32, SsaVal>,
    caller_ctx: (&mut u32, &mut Vec<OpKind>),
) -> (FunctionSpec, KnownClosure) {
    let (caller_next_ssa, caller_ops) = caller_ctx;
    let (raw_caps, plans) = build_bound_arg_plans(bound_args, known_closures, boxed_origins);

    let caller_caps = homogenize_variadic_vals(&raw_caps, caller_next_ssa, caller_ops);
    let rem_param_tys = target_fn
        .arg_types
        .get(bound_args.len()..)
        .unwrap_or_default();
    let rem_arity = rem_param_tys.len();
    caller_ops.push(OpKind::Generic {
        op_name: String::from("hloml.make_closure"),
        operands: caller_caps.clone(),
        results: vec![res],
        attrs: vec![
            (
                String::from("arity"),
                MlirAttr::I64(i64::try_from(rem_arity).unwrap_or(1)),
            ),
            (String::from("callee"), MlirAttr::SymRef(spec_sym.clone())),
        ],
    });

    let mut fn_ssa: u32 = 0;
    let formal_caps: Vec<SsaVal> = caller_caps
        .iter()
        .map(|c| {
            let p = SsaVal {
                id: fn_ssa,
                ty: c.ty,
            };
            fn_ssa = fn_ssa.saturating_add(1);
            p
        })
        .collect();
    let formal_rems: Vec<SsaVal> = rem_param_tys
        .iter()
        .map(|&rty| {
            let p = SsaVal {
                id: fn_ssa,
                ty: rty,
            };
            fn_ssa = fn_ssa.saturating_add(1);
            p
        })
        .collect();
    let mut entry_args = Vec::with_capacity(formal_caps.len().saturating_add(formal_rems.len()));
    entry_args.extend_from_slice(&formal_caps);
    entry_args.extend_from_slice(&formal_rems);
    let formal_arg_tys: Vec<MlirType> = entry_args.iter().map(|a| a.ty).collect();

    let mut body_ops = Vec::new();
    let mut full_call_args: Vec<SsaVal> = plans
        .iter()
        .enumerate()
        .map(|(idx, plan)| {
            let expected_ty = target_fn
                .arg_types
                .get(idx)
                .copied()
                .unwrap_or(MlirType::Hloml(HlomlType::Val));
            emit_bound_arg_from_plan(plan, expected_ty, &formal_caps, &mut fn_ssa, &mut body_ops)
        })
        .collect();
    full_call_args.extend_from_slice(&formal_rems);

    let ret_ty = target_fn
        .ret_types
        .first()
        .copied()
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    let call_out = SsaVal {
        id: fn_ssa,
        ty: ret_ty,
    };
    fn_ssa = fn_ssa.saturating_add(1);
    body_ops.push(OpKind::FuncCall {
        callee: target_fn.sym_name.clone(),
        args: full_call_args,
        results: vec![call_out],
    });
    body_ops.push(OpKind::FuncReturn {
        operands: vec![call_out],
    });

    let synth_fn = FunctionSpec {
        sym_name: spec_sym.clone(),
        visibility: SymbolVisibility::Private,
        arg_types: formal_arg_tys,
        ret_types: vec![ret_ty],
        blocks: vec![BlockSpec {
            args: entry_args,
            ops: body_ops,
        }],
        num_ssa_vals: fn_ssa,
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
    };
    let new_kc = KnownClosure {
        callee: spec_sym,
        prefix_args: caller_caps,
        explicit_arity: Some(rem_arity),
    };
    (synth_fn, new_kc)
}

/// Optimizes newly synthesized `@...__partial_*` helper functions via intra-unit inlining and scalar unboxing.
///
/// # Arguments
/// * `module` - Mutable [`MlirModuleSpec`] containing newly prepended `__partial_` helpers.
pub(super) fn optimize_synthesized_partial_helpers(module: &mut MlirModuleSpec) {
    let env_captured = collect_env_capturing_closure_callees(&module.functions);
    for _pass in 0..2_u8 {
        inline_intra_unit_calls_filtered(module, InlineSiteFilter::PostDevirtualize(&env_captured));
        let cur_sigs: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)> = module
            .functions
            .iter()
            .map(|f| {
                (
                    f.sym_name.clone(),
                    (f.arg_types.clone(), f.ret_types.clone()),
                )
            })
            .collect();
        for f in &mut module.functions {
            if f.sym_name.contains("__partial_") {
                for _r in 0..3_u8 {
                    if !devirtualize_closures_round(f, &cur_sigs) {
                        break;
                    }
                }
                fold_pack_unpack_and_box_in_fn(f);
                fold_scalars_and_unbox_in_fn(f);
            }
        }
    }
    inline_intra_unit_calls_filtered(module, InlineSiteFilter::PostDevirtualize(&env_captured));
    for f in &mut module.functions {
        if f.sym_name.contains("__partial_") {
            fold_scalars_and_unbox_in_fn(f);
        }
    }
    prune_dead_private_functions(module);
}

/// Borrowed view of an [`OpKind::Generic`] instruction (`(op_name, operands, results, attrs)`).
pub(super) type GenericOpView<'a> = (
    &'a str,
    &'a [SsaVal],
    &'a [SsaVal],
    &'a [(String, MlirAttr)],
);

/// Checks if `op` is a live partial `hloml.apply` or closure-capturing `hloml.make_closure` to specialize.
///
/// # Arguments
/// * `op` - Candidate [`GenericOpView`].
/// * `host_sym` - Enclosing function symbol name.
/// * `use_counts` - SSA use count map of the enclosing function.
/// * `call_graph` - Module direct call graph.
/// * `fn_map` - Defined single-return [`FunctionSpec`] map.
/// * `known_closures` - Active [`KnownClosure`] map.
/// * `boxed_origins` - `hloml.box_val` origin map.
///
/// # Returns
/// Optional `(target_fn, bound_args)` ready for [`synthesize_specialized_partial_fn`].
pub(super) fn match_partial_combinator_site(
    op: GenericOpView<'_>,
    host_sym: &str,
    use_counts: &BTreeMap<u32, usize>,
    call_graph: &BTreeMap<String, BTreeSet<String>>,
    fn_map: &BTreeMap<String, FunctionSpec>,
    known_closures: &BTreeMap<u32, KnownClosure>,
    boxed_origins: &BTreeMap<u32, SsaVal>,
) -> Option<(FunctionSpec, Vec<SsaVal>)> {
    let (op_name, operands, results, attrs) = op;
    let res = hloml_op_at(results, 0);
    if use_counts.get(&res.id).copied().unwrap_or(0) == 0 {
        return None;
    }
    if op_name == "hloml.apply" && res.ty == MlirType::Hloml(HlomlType::Closure) {
        let cl_raw = hloml_op_at(operands, 0);
        let cl_v = boxed_origins.get(&cl_raw.id).copied().unwrap_or(cl_raw);
        let supplied = operands.len().saturating_sub(1);
        let kc = known_closures.get(&cl_v.id)?;
        let target_fn = fn_map.get(&kc.callee)?;
        let bound_len = kc.prefix_args.len().saturating_add(supplied);
        let expected_rem = target_fn
            .arg_types
            .len()
            .saturating_sub(kc.prefix_args.len());
        let arity = kc.explicit_arity.unwrap_or(expected_rem);
        if supplied > 0 && supplied < arity && arity == expected_rem {
            let mut bound_args = Vec::with_capacity(bound_len);
            bound_args.extend_from_slice(&kc.prefix_args);
            bound_args.extend_from_slice(operands.get(1..).unwrap_or_default());
            return Some((target_fn.clone(), bound_args));
        }
    } else if op_name == "hloml.make_closure"
        && !operands.is_empty()
        && let Some(MlirAttr::SymRef(w_sym)) = find_attr(attrs, "callee")
        && w_sym != host_sym
        && !call_graph_reaches(call_graph, w_sym, w_sym)
        && let Some(target_fn) = fn_map.get(w_sym)
        && operands.len() < target_fn.arg_types.len()
        && operands.iter().any(|cap| {
            let raw = boxed_origins.get(&cap.id).copied().unwrap_or(*cap);
            known_closures
                .get(&raw.id)
                .is_some_and(|kc| kc.explicit_arity.is_some() && &kc.callee != w_sym)
        })
    {
        return Some((target_fn.clone(), operands.to_vec()));
    }
    None
}

/// Allocates a collision-free `@<base_sym>__partial_<N>` symbol name not present in `fn_map`.
///
/// # Arguments
/// * `base_sym` - Target function symbol prefix.
/// * `fn_map` - Currently defined module functions keyed by symbol name.
/// * `partial_counter` - Monotonic counter incremented per candidate symbol.
///
/// # Returns
/// Unique specialized helper symbol name.
pub(super) fn alloc_unique_partial_sym(
    base_sym: &str,
    fn_map: &BTreeMap<String, FunctionSpec>,
    partial_counter: &mut usize,
) -> String {
    let mut spec_sym = format!("{base_sym}__partial_{}", *partial_counter);
    *partial_counter = partial_counter.saturating_add(1);
    while fn_map.contains_key(&spec_sym) {
        spec_sym = format!("{base_sym}__partial_{}", *partial_counter);
        *partial_counter = partial_counter.saturating_add(1);
    }
    spec_sym
}

/// Module-wide mutable tables threaded across [`specialize_partial_combinators_in_fn`].
pub(super) struct PartialCombinatorState {
    /// Defined single-result functions keyed by symbol name.
    pub(super) fn_map: BTreeMap<String, FunctionSpec>,
    /// Function `(arg_types, ret_types)` signatures keyed by symbol name.
    pub(super) fn_sigs: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
    /// Newly synthesized `@*__partial_<N>` helper functions.
    pub(super) synthesized: Vec<FunctionSpec>,
    /// Monotonic counter generating unique helper suffixes.
    pub(super) partial_counter: usize,
}

/// Rewrites partial-combinator sites within a single [`FunctionSpec`].
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] being specialized.
/// * `call_graph` - Module-wide function call graph.
/// * `state` - Mutable [`PartialCombinatorState`].
pub(super) fn specialize_partial_combinators_in_fn(
    f: &mut FunctionSpec,
    call_graph: &BTreeMap<String, BTreeSet<String>>,
    state: &mut PartialCombinatorState,
) {
    let host_sym = f.sym_name.clone();
    let use_counts = count_ssa_uses(f);
    let mutated_ids = collect_mutated_ssa_ids(f);
    let (_, _, mut boxed_origins, _) = prescan_immutable_fn_defs(f, &mutated_ids);
    let mut known_closures: BTreeMap<u32, KnownClosure> = BTreeMap::new();
    let mut next_ssa = f.num_ssa_vals;
    let mut changed_fn = false;

    for blk in &mut f.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());
        for op in old_ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                let res = hloml_op_at(results, 0);
                if op_name == "hloml.box_val" {
                    boxed_origins.insert(res.id, hloml_op_at(operands, 0));
                } else if let Some((target_fn, bound_args)) = match_partial_combinator_site(
                    (op_name, operands, results, attrs),
                    &host_sym,
                    &use_counts,
                    call_graph,
                    &state.fn_map,
                    &known_closures,
                    &boxed_origins,
                ) {
                    let spec_sym = alloc_unique_partial_sym(
                        &target_fn.sym_name,
                        &state.fn_map,
                        &mut state.partial_counter,
                    );
                    let (synth_fn, new_kc) = synthesize_specialized_partial_fn(
                        &target_fn,
                        spec_sym.clone(),
                        &bound_args,
                        res,
                        &known_closures,
                        &boxed_origins,
                        (&mut next_ssa, &mut new_ops),
                    );
                    state.fn_sigs.insert(
                        spec_sym.clone(),
                        (synth_fn.arg_types.clone(), synth_fn.ret_types.clone()),
                    );
                    state.fn_map.insert(spec_sym, synth_fn.clone());
                    state.synthesized.push(synth_fn);
                    known_closures.insert(res.id, new_kc);
                    changed_fn = true;
                    continue;
                }
                record_known_closure_def(
                    op_name,
                    operands,
                    results,
                    attrs,
                    &state.fn_sigs,
                    &mut known_closures,
                );
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    f.num_ssa_vals = next_ssa;
    if changed_fn {
        fold_pack_unpack_and_box_in_fn(f);
    }
}

/// Specializes live under-saturated `hloml.apply`s and closure-capturing combinators across `module`.
///
/// # Arguments
/// * `module` - Mutable [`MlirModuleSpec`] to specialize in place.
pub(super) fn specialize_partial_combinators(module: &mut MlirModuleSpec) {
    let call_graph = build_module_call_graph(&module.functions);
    let mut state = PartialCombinatorState {
        fn_map: module
            .functions
            .iter()
            .filter(|f| !f.blocks.is_empty() && f.ret_types.len() == 1)
            .map(|f| (f.sym_name.clone(), f.clone()))
            .collect(),
        fn_sigs: module
            .functions
            .iter()
            .map(|f| {
                (
                    f.sym_name.clone(),
                    (f.arg_types.clone(), f.ret_types.clone()),
                )
            })
            .collect(),
        synthesized: Vec::new(),
        partial_counter: 0,
    };

    for f in &mut module.functions {
        if !f.blocks.is_empty() {
            specialize_partial_combinators_in_fn(f, &call_graph, &mut state);
        }
    }

    if !state.synthesized.is_empty() {
        let mut combined = state.synthesized;
        combined.append(&mut module.functions);
        module.functions = combined;
        optimize_synthesized_partial_helpers(module);
    }
}

/// Runs `hloml-devirtualize-closures`, fusing curried applications, rewriting saturated known calls
/// to `func.call`, and specializing live partial combinators (`compose f1 f2`).
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Devirtualized and combinator-specialized [`MlirModuleSpec`].
#[must_use]
pub fn devirtualize_closures(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    let fn_sigs: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)> = out
        .functions
        .iter()
        .map(|f| {
            (
                f.sym_name.clone(),
                (f.arg_types.clone(), f.ret_types.clone()),
            )
        })
        .collect();

    for f in &mut out.functions {
        coalesce_chained_applies(f);
        for _round in 0..4_u8 {
            if !devirtualize_closures_round(f, &fn_sigs) {
                break;
            }
        }
        prune_dead_partial_applies(f, &fn_sigs);
        fold_pack_unpack_and_box_in_fn(f);
    }
    specialize_partial_combinators(&mut out);
    out
}
