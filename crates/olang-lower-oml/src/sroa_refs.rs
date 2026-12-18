// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Non-escaping mutable 1-field `hloml.construct_record` (`ref`) SROA promotion to SSA (`hloml-sroa-refs`).
//!
//! Eliminates unreachable `Match_failure` blocks, forwards single-predecessor block arguments,
//! proves non-escape of local `let r = ref init` cells, and promotes them directly to typed SSA
//! block parameters so `unbox_scalars_and_fold` lowers `float ref` and `int ref` loops to pure
//! hardware `f64` / `i64` registers with zero heap allocations and zero `@caml_modify` barriers.

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{BlockId, FunctionSpec, MlirAttr, MlirModuleSpec, OpKind, SsaVal};

use crate::hloml_passes::{find_attr, hloml_op_at, resolve_ssa, rewrite_op_operands};

/// Strongly typed SSA identifier for a 1-field mutable `hloml.construct_record` (`ref`) cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RefCellId(u32);

impl RefCellId {
    /// Wraps a raw `hloml.construct_record` result SSA ID into a [`RefCellId`].
    ///
    /// # Arguments
    /// * `id` - Raw 0-based SSA value identifier.
    ///
    /// # Returns
    /// Strongly typed [`RefCellId`].
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the underlying raw `u32` SSA identifier.
    ///
    /// # Returns
    /// Raw `u32` SSA identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Escape classification lattice of a 1-field `hloml.construct_record` (`ref`) allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefEscapeState {
    /// Newly discovered 1-field `hloml.construct_record` allocation awaiting full use scan (`⊤`).
    Candidate,
    /// Verified cell accessed exclusively via field-`0` `project_field` and `mutate_field`.
    NonEscaping,
    /// Cell escapes into an aggregate, call, return, branch argument, or non-zero field (`⊥`).
    Escaped,
}

impl RefEscapeState {
    /// Finalizes a surviving [`RefEscapeState::Candidate`] into [`RefEscapeState::NonEscaping`].
    ///
    /// # Returns
    /// [`RefEscapeState::NonEscaping`] unless [`RefEscapeState::Escaped`].
    #[must_use]
    pub const fn finalize(self) -> Self {
        match self {
            Self::Candidate | Self::NonEscaping => Self::NonEscaping,
            Self::Escaped => Self::Escaped,
        }
    }
}

/// Validated non-escaping 1-field mutable `ref` candidate ready for SSA promotion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefCandidate {
    /// Strongly typed [`RefCellId`] of the `hloml.construct_record` cell result.
    cell_id: RefCellId,
    /// Defining basic block index (`0..blocks.len()`).
    def_block: usize,
    /// Initial stored payload [`SsaVal`].
    init_val: SsaVal,
}

/// Remaps a [`BlockId`] through `remap`, falling back to the original ID.
///
/// # Arguments
/// * `id` - Original [`BlockId`].
/// * `remap` - Old-to-new block index mapping.
///
/// # Returns
/// Remapped [`BlockId`].
pub(crate) fn remap_block_id(id: BlockId, remap: &BTreeMap<u32, BlockId>) -> BlockId {
    remap.get(&id.raw()).copied().unwrap_or(id)
}

/// Converts a [`BlockId`] into a `usize` index (`usize::MAX` if unrepresentable).
///
/// # Arguments
/// * `id` - Target [`BlockId`].
///
/// # Returns
/// 0-based `usize` block index.
#[inline]
pub(crate) fn block_idx_usize(id: BlockId) -> usize {
    usize::try_from(id.raw()).unwrap_or(usize::MAX)
}

/// DFS visit phase for iterative Reverse Post-Order (RPO) block ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RpoVisitPhase {
    /// First arrival at `b_idx`: schedule `Exit` followed by successor `Enter`s.
    Enter,
    /// Post-visit completion of `b_idx` after all descendants have finished.
    Exit,
}

/// Removes unreachable non-entry CFG blocks (`// no predecessors`) and reorders surviving blocks
/// into Reverse Post-Order (RPO) so every dominating block `d` strictly precedes dominated `b`.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to compact and order.
pub(crate) fn remove_unreachable_blocks(fn_spec: &mut FunctionSpec) {
    let total_blocks = fn_spec.blocks.len();
    if total_blocks <= 1 {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut postorder = Vec::with_capacity(total_blocks);
    let mut stack = vec![(0_usize, RpoVisitPhase::Enter)];

    while let Some((b_idx, phase)) = stack.pop() {
        match phase {
            RpoVisitPhase::Enter => {
                if !visited.insert(b_idx) {
                    continue;
                }
                stack.push((b_idx, RpoVisitPhase::Exit));
                let _ = fn_spec.blocks.get(b_idx).map(|blk| {
                    for op in &blk.ops {
                        match op {
                            OpKind::CfBr { dest, .. } => {
                                stack.push((block_idx_usize(*dest), RpoVisitPhase::Enter));
                            }
                            OpKind::CfCondBr {
                                true_dest,
                                false_dest,
                                ..
                            } => {
                                for d in [true_dest, false_dest] {
                                    stack.push((block_idx_usize(*d), RpoVisitPhase::Enter));
                                }
                            }
                            OpKind::CfSwitch {
                                default_dest,
                                cases,
                                ..
                            } => {
                                stack.push((block_idx_usize(*default_dest), RpoVisitPhase::Enter));
                                for (_, c_dest, _) in cases {
                                    stack.push((block_idx_usize(*c_dest), RpoVisitPhase::Enter));
                                }
                            }
                            OpKind::Generic { .. }
                            | OpKind::FuncCall { .. }
                            | OpKind::FuncReturn { .. } => {}
                        }
                    }
                });
            }
            RpoVisitPhase::Exit => postorder.push(b_idx),
        }
    }

    postorder.reverse();
    let rpo_order = postorder;
    if rpo_order.len() == total_blocks
        && rpo_order
            .iter()
            .enumerate()
            .all(|(new_idx, &old_idx)| new_idx == old_idx)
    {
        return;
    }

    let mut old_blocks: BTreeMap<usize, _> = std::mem::take(&mut fn_spec.blocks)
        .into_iter()
        .enumerate()
        .collect();
    let mut remap = BTreeMap::new();
    let mut kept = Vec::with_capacity(rpo_order.len());
    for &old_idx in &rpo_order {
        let old_u32 = u32::try_from(old_idx).unwrap_or(u32::MAX);
        let new_u32 = u32::try_from(kept.len()).unwrap_or(u32::MAX);
        remap.insert(old_u32, BlockId::new(new_u32));
        kept.extend(old_blocks.remove(&old_idx));
    }
    for blk in &mut kept {
        for op in &mut blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => {
                    *dest = remap_block_id(*dest, &remap);
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    *true_dest = remap_block_id(*true_dest, &remap);
                    *false_dest = remap_block_id(*false_dest, &remap);
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    *default_dest = remap_block_id(*default_dest, &remap);
                    for (_, c_dest, _) in cases {
                        *c_dest = remap_block_id(*c_dest, &remap);
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    fn_spec.blocks = kept;
}

/// Transitively closes an SSA substitution map (`a -> b`, `b -> c` becomes `a -> c`, `b -> c`).
///
/// # Arguments
/// * `subst` - Mutable SSA substitution map to close in place.
fn close_subst_transitively(subst: &mut BTreeMap<u32, SsaVal>) {
    let resolved_pairs: Vec<(u32, SsaVal)> = subst
        .iter()
        .map(|(&k, &v)| (k, resolve_ssa(subst, v)))
        .collect();
    for (k, v) in resolved_pairs {
        subst.insert(k, v);
    }
}

/// Forwards block parameters on non-entry blocks that have a single non-self predecessor edge.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to simplify.
pub(crate) fn fold_single_predecessor_block_args(fn_spec: &mut FunctionSpec) {
    loop {
        let num_blocks = fn_spec.blocks.len();
        let mut incoming: Vec<Vec<(usize, Vec<SsaVal>)>> = vec![Vec::new(); num_blocks];
        for (p_idx, blk) in fn_spec.blocks.iter().enumerate() {
            for op in &blk.ops {
                match op {
                    OpKind::CfBr { dest, args } => {
                        let _ = incoming
                            .get_mut(block_idx_usize(*dest))
                            .map(|slot| slot.push((p_idx, args.clone())));
                    }
                    OpKind::CfCondBr {
                        true_dest,
                        true_args,
                        false_dest,
                        false_args,
                        ..
                    } => {
                        let _ = incoming
                            .get_mut(block_idx_usize(*true_dest))
                            .map(|slot| slot.push((p_idx, true_args.clone())));
                        let _ = incoming
                            .get_mut(block_idx_usize(*false_dest))
                            .map(|slot| slot.push((p_idx, false_args.clone())));
                    }
                    OpKind::CfSwitch {
                        default_dest,
                        default_args,
                        cases,
                        ..
                    } => {
                        let _ = incoming
                            .get_mut(block_idx_usize(*default_dest))
                            .map(|slot| slot.push((p_idx, default_args.clone())));
                        for (_, c_dest, c_args) in cases {
                            let _ = incoming
                                .get_mut(block_idx_usize(*c_dest))
                                .map(|slot| slot.push((p_idx, c_args.clone())));
                        }
                    }
                    OpKind::Generic { .. }
                    | OpKind::FuncCall { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
        }

        let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
        let mut cleared_targets: BTreeSet<usize> = BTreeSet::new();
        for (b_idx, blk) in fn_spec.blocks.iter().enumerate().skip(1) {
            if blk.args.is_empty() {
                continue;
            }
            if let Some([(_, passed)]) = incoming.get(b_idx).map(Vec::as_slice) {
                for (&param, &val) in blk.args.iter().zip(passed.iter()) {
                    subst.insert(param.id, val);
                }
                cleared_targets.insert(b_idx);
            }
        }

        if cleared_targets.is_empty() {
            break;
        }
        close_subst_transitively(&mut subst);

        for &b_idx in &cleared_targets {
            let _ = fn_spec.blocks.get_mut(b_idx).map(|blk| blk.args.clear());
        }
        for blk in &mut fn_spec.blocks {
            for op in &mut blk.ops {
                clear_forwarded_terminator_args(op, &cleared_targets);
                rewrite_op_operands(op, &subst);
            }
        }
    }
}

/// Clears outgoing branch arguments on `op` targeting blocks whose parameters were folded into `cleared_targets`.
///
/// # Arguments
/// * `op` - Mutable [`OpKind`] terminator.
/// * `cleared_targets` - Set of destination block indices whose parameters were eliminated.
fn clear_forwarded_terminator_args(op: &mut OpKind, cleared_targets: &BTreeSet<usize>) {
    match op {
        OpKind::CfBr { dest, args } => {
            if cleared_targets.contains(&block_idx_usize(*dest)) {
                args.clear();
            }
        }
        OpKind::CfCondBr {
            true_dest,
            true_args,
            false_dest,
            false_args,
            ..
        } => {
            if cleared_targets.contains(&block_idx_usize(*true_dest)) {
                true_args.clear();
            }
            if cleared_targets.contains(&block_idx_usize(*false_dest)) {
                false_args.clear();
            }
        }
        OpKind::CfSwitch {
            default_dest,
            default_args,
            cases,
            ..
        } => {
            if cleared_targets.contains(&block_idx_usize(*default_dest)) {
                default_args.clear();
            }
            for (_, c_dest, c_args) in cases {
                if cleared_targets.contains(&block_idx_usize(*c_dest)) {
                    c_args.clear();
                }
            }
        }
        OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
    }
}

/// Computes the dominator set `dom[b]` for every basic block `0..fn_spec.blocks.len()`.
///
/// # Arguments
/// * `fn_spec` - Reachability-pruned [`FunctionSpec`].
///
/// # Returns
/// Per-block [`BTreeSet`] of dominating block indices.
fn compute_dominators(fn_spec: &FunctionSpec) -> Vec<BTreeSet<usize>> {
    let n = fn_spec.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (p_idx, blk) in fn_spec.blocks.iter().enumerate() {
        for op in &blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => {
                    let _ = preds
                        .get_mut(block_idx_usize(*dest))
                        .map(|ps| ps.push(p_idx));
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    for d in [true_dest, false_dest] {
                        let _ = preds.get_mut(block_idx_usize(*d)).map(|ps| ps.push(p_idx));
                    }
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    let _ = preds
                        .get_mut(block_idx_usize(*default_dest))
                        .map(|ps| ps.push(p_idx));
                    for (_, c_dest, _) in cases {
                        let _ = preds
                            .get_mut(block_idx_usize(*c_dest))
                            .map(|ps| ps.push(p_idx));
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }

    let all_blocks: BTreeSet<usize> = (0..n).collect();
    let mut dom: Vec<BTreeSet<usize>> = vec![all_blocks; n];
    let _ = dom.get_mut(0).map(|entry_dom| {
        entry_dom.clear();
        entry_dom.insert(0);
    });

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new_dom: Option<BTreeSet<usize>> = None;
            for &p in preds.get(b).map_or(&[][..], Vec::as_slice) {
                let _ = dom.get(p).map(|p_dom| {
                    new_dom = Some(new_dom.take().map_or_else(
                        || p_dom.clone(),
                        |acc| acc.intersection(p_dom).copied().collect(),
                    ));
                });
            }
            let mut settled = new_dom.unwrap_or_default();
            settled.insert(b);
            if dom.get(b) != Some(&settled) {
                let _ = dom.get_mut(b).map(|slot| *slot = settled);
                changed = true;
            }
        }
    }
    dom
}

/// Collects `!hloml.int` SSA IDs proven equal to constant `0` (field index `0` of a `ref` cell).
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Set of constant-`0` `!hloml.int` SSA IDs.
fn collect_zero_int_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut raw_zeros = BTreeSet::new();
    let mut zero_ints = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res = hloml_op_at(results, 0);
                if op_name == "arith.constant"
                    && matches!(find_attr(attrs, "value"), Some(MlirAttr::I64(0)))
                {
                    raw_zeros.insert(res.id);
                } else if op_name == "hloml.const_int"
                    && raw_zeros.contains(&hloml_op_at(operands, 0).id)
                {
                    zero_ints.insert(res.id);
                }
            }
        }
    }
    zero_ints
}

/// Marks every candidate cell ID appearing in `vals` as [`RefEscapeState::Escaped`].
///
/// # Arguments
/// * `vals` - Operand slice to inspect.
/// * `states` - Candidate map from [`RefCellId`] to `(def_block, init_val, RefEscapeState)`.
fn mark_slice_escaped(
    vals: &[SsaVal],
    states: &mut BTreeMap<RefCellId, (usize, SsaVal, RefEscapeState)>,
) {
    for v in vals {
        let _ = states
            .get_mut(&RefCellId::new(v.id))
            .map(|entry| entry.2 = RefEscapeState::Escaped);
    }
}

/// Collects initial 1-field `hloml.construct_record` candidates if `fn_spec` contains no inline `try` traps.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Initial candidate map (`RefCellId -> (def_block, init_val, RefEscapeState)`).
fn collect_initial_ref_candidates(
    fn_spec: &FunctionSpec,
) -> BTreeMap<RefCellId, (usize, SsaVal, RefEscapeState)> {
    let has_inline_try_trap = fn_spec.blocks.iter().any(|b| {
        b.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, .. } if op_name == "hloml.push_try_trap"
            )
        })
    });
    let mut states = BTreeMap::new();
    if has_inline_try_trap {
        return states;
    }
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "hloml.construct_record"
                && operands.len() == 1
            {
                let init_v = hloml_op_at(operands, 0);
                let cell_v = hloml_op_at(results, 0);
                states.insert(
                    RefCellId::new(cell_v.id),
                    (b_idx, init_v, RefEscapeState::Candidate),
                );
            }
        }
    }
    states
}

/// Identifies all non-escaping 1-field `hloml.construct_record` (`ref`) cells in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Ordered list of verified [`RefCandidate`]s.
fn find_promotable_refs(fn_spec: &FunctionSpec) -> Vec<RefCandidate> {
    let mut states = collect_initial_ref_candidates(fn_spec);
    if states.is_empty() {
        return Vec::new();
    }

    let zero_ints = collect_zero_int_ids(fn_spec);
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    let base = hloml_op_at(operands, 0);
                    let res0 = hloml_op_at(results, 0);
                    let base_cid = RefCellId::new(base.id);
                    let res_cid = RefCellId::new(res0.id);
                    if op_name == "hloml.construct_record" && states.contains_key(&res_cid) {
                        mark_slice_escaped(operands, &mut states);
                        continue;
                    }
                    if op_name == "hloml.project_field"
                        && states.contains_key(&base_cid)
                        && zero_ints.contains(&hloml_op_at(operands, 1).id)
                    {
                        continue;
                    }
                    if op_name == "hloml.mutate_field" && states.contains_key(&base_cid) {
                        let stored = hloml_op_at(operands, 2);
                        if zero_ints.contains(&hloml_op_at(operands, 1).id) && stored.id != base.id
                        {
                            mark_slice_escaped(std::slice::from_ref(&stored), &mut states);
                            continue;
                        }
                    }
                    mark_slice_escaped(operands, &mut states);
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    mark_slice_escaped(args, &mut states);
                }
                OpKind::FuncReturn { operands } => {
                    mark_slice_escaped(operands, &mut states);
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    mark_slice_escaped(std::slice::from_ref(cond), &mut states);
                    mark_slice_escaped(true_args, &mut states);
                    mark_slice_escaped(false_args, &mut states);
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    mark_slice_escaped(std::slice::from_ref(flag), &mut states);
                    mark_slice_escaped(default_args, &mut states);
                    for (_, _, c_args) in cases {
                        mark_slice_escaped(c_args, &mut states);
                    }
                }
            }
        }
    }

    states
        .into_iter()
        .filter_map(|(cell_id, (def_block, init_val, st))| match st.finalize() {
            RefEscapeState::Candidate | RefEscapeState::NonEscaping => Some(RefCandidate {
                cell_id,
                def_block,
                init_val,
            }),
            RefEscapeState::Escaped => None,
        })
        .collect()
}

/// Promotes a single verified [`RefCandidate`] into SSA block parameters across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to transform.
/// * `cand` - Verified [`RefCandidate`].
/// * `dom` - Dominator sets from [`compute_dominators`].
fn promote_single_ref(fn_spec: &mut FunctionSpec, cand: RefCandidate, dom: &[BTreeSet<usize>]) {
    let mut next_ssa = fn_spec.num_ssa_vals;
    let mut phi_map: BTreeMap<usize, SsaVal> = BTreeMap::new();

    for (b_idx, blk) in fn_spec.blocks.iter_mut().enumerate() {
        if b_idx != cand.def_block && dom.get(b_idx).is_some_and(|d| d.contains(&cand.def_block)) {
            let phi = SsaVal {
                id: next_ssa,
                ty: cand.init_val.ty,
            };
            next_ssa = next_ssa.saturating_add(1);
            blk.args.push(phi);
            phi_map.insert(b_idx, phi);
        }
    }

    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for (b_idx, blk) in fn_spec.blocks.iter_mut().enumerate() {
        if b_idx != cand.def_block && !phi_map.contains_key(&b_idx) {
            continue;
        }
        let mut cur_val = phi_map.get(&b_idx).copied().unwrap_or(cand.init_val);
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());

        for mut op in old_ops {
            rewrite_op_operands(&mut op, &subst);
            match &mut op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    let base = hloml_op_at(operands, 0);
                    let res0 = hloml_op_at(results, 0);
                    if op_name == "hloml.construct_record" && res0.id == cand.cell_id.raw() {
                        cur_val = resolve_ssa(&subst, base);
                        continue;
                    }
                    if op_name == "hloml.project_field" && base.id == cand.cell_id.raw() {
                        subst.insert(res0.id, cur_val);
                        continue;
                    }
                    if op_name == "hloml.mutate_field" && base.id == cand.cell_id.raw() {
                        cur_val = resolve_ssa(&subst, hloml_op_at(operands, 2));
                        new_ops.push(OpKind::Generic {
                            op_name: String::from("hloml.const_unit"),
                            operands: Vec::new(),
                            results: vec![res0],
                            attrs: Vec::new(),
                        });
                        continue;
                    }
                }
                OpKind::CfBr { dest, args } => {
                    if phi_map.contains_key(&block_idx_usize(*dest)) {
                        args.push(cur_val);
                    }
                }
                OpKind::CfCondBr {
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                    ..
                } => {
                    if phi_map.contains_key(&block_idx_usize(*true_dest)) {
                        true_args.push(cur_val);
                    }
                    if phi_map.contains_key(&block_idx_usize(*false_dest)) {
                        false_args.push(cur_val);
                    }
                }
                OpKind::CfSwitch {
                    default_dest,
                    default_args,
                    cases,
                    ..
                } => {
                    if phi_map.contains_key(&block_idx_usize(*default_dest)) {
                        default_args.push(cur_val);
                    }
                    for (_, c_dest, c_args) in cases {
                        if phi_map.contains_key(&block_idx_usize(*c_dest)) {
                            c_args.push(cur_val);
                        }
                    }
                }
                OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }

    close_subst_transitively(&mut subst);
    for blk in &mut fn_spec.blocks {
        for op in &mut blk.ops {
            rewrite_op_operands(op, &subst);
        }
    }
    fn_spec.num_ssa_vals = next_ssa;
}

/// Runs `hloml-sroa-refs`: prunes dead `Match_failure` blocks, forwards single-predecessor block
/// arguments, and promotes non-escaping 1-field mutable `ref` cells directly to SSA registers.
///
/// # Arguments
/// * `module` - Input `hloml` [`MlirModuleSpec`].
///
/// # Returns
/// SROA-promoted [`MlirModuleSpec`].
#[must_use]
pub fn sroa_local_refs(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        remove_unreachable_blocks(f);
        fold_single_predecessor_block_args(f);
        let cands = find_promotable_refs(f);
        if !cands.is_empty() {
            let dom = compute_dominators(f);
            for cand in cands {
                promote_single_ref(f, cand, &dom);
            }
            fold_single_predecessor_block_args(f);
        }
    }
    out
}
