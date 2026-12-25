// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Tail-return boxing sinking and induction-variable array bounds-check elision (`FloatBoundsFacts`).

use super::oml_op_at;
use super::tail_and_safepoints::{fold_trailing_call_int_retag, is_poll_safepoint_op};
use crate::hloml_passes::find_attr;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::BoundsCheckMode;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Removes trailing `oml.poll_safepoint` ops immediately preceding a `cf.br` into `ret_blocks`.
///
/// # Arguments
/// * `ops` - Mutable block operation list.
/// * `ret_blocks` - Set of trivial return-forwarding block IDs.
pub(super) fn strip_poll_safepoints_before_ret_br(
    ops: &mut Vec<OpKind>,
    ret_blocks: &BTreeSet<u32>,
) {
    let jumps_to_ret = matches!(
        ops.last(),
        Some(OpKind::CfBr { dest, .. }) if ret_blocks.contains(&dest.raw())
    );
    if !jumps_to_ret {
        return;
    }
    while ops.len() >= 2
        && ops
            .get(ops.len().saturating_sub(2))
            .is_some_and(is_poll_safepoint_op)
    {
        let _ = ops.remove(ops.len().saturating_sub(2));
    }
}

/// Advances `cur_id` across no-op immediate tag-witness operations (`cast`, `arith.constant 1`, `llvm.or _, 1`).
///
/// # Arguments
/// * `cur_id` - Active SSA ID known to equal the block's single formal parameter.
/// * `const_ones` - SSA IDs bound to `arith.constant 1 : i64` inside the block.
/// * `op_name` - Generic operation name.
/// * `operands` - Generic operation operands.
/// * `results` - Generic operation results.
/// * `attrs` - Generic operation attributes.
///
/// # Returns
/// `true` if the operation is side-effect-free and preserves `cur_id` identity.
pub(super) fn step_identity_alias(
    cur_id: &mut u32,
    const_ones: &mut BTreeSet<u32>,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> bool {
    match op_name {
        "arith.constant" => {
            let is_one = matches!(find_attr(attrs, "value"), Some(MlirAttr::I64(1)));
            if is_one {
                const_ones.insert(oml_op_at(results, 0).id);
            }
            is_one
        }
        "builtin.unrealized_conversion_cast" => {
            let matches_cur = oml_op_at(operands, 0).id == *cur_id;
            if matches_cur {
                *cur_id = oml_op_at(results, 0).id;
            }
            matches_cur
        }
        "llvm.or" => {
            let is_tag_or = oml_op_at(operands, 0).id == *cur_id
                && const_ones.contains(&oml_op_at(operands, 1).id);
            if is_tag_or {
                *cur_id = oml_op_at(results, 0).id;
            }
            is_tag_or
        }
        _ => false,
    }
}

/// Checks whether `ops` (ignoring `oml.poll_safepoint`) trivially forwards `param_id` to `return` or `ret_blocks`.
///
/// # Arguments
/// * `param_id` - Single block argument SSA ID.
/// * `ops` - Block operation slice.
/// * `ret_blocks` - Already-discovered return-forwarding block IDs.
///
/// # Returns
/// `true` iff `ops` has no side effects and forwards `param_id` unchanged.
pub(super) fn block_forwards_param_to_ret(
    param_id: u32,
    ops: &[OpKind],
    ret_blocks: &BTreeSet<u32>,
) -> bool {
    let mut cur_id = param_id;
    let mut const_ones = BTreeSet::new();
    let mut non_poll = ops.iter().filter(|op| !is_poll_safepoint_op(op)).peekable();
    while let Some(op) = non_poll.next() {
        if non_poll.peek().is_some() {
            let ok = match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => step_identity_alias(
                    &mut cur_id,
                    &mut const_ones,
                    op_name,
                    operands,
                    results,
                    attrs,
                ),
                OpKind::FuncCall { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => false,
            };
            if !ok {
                return false;
            }
        } else {
            return match op {
                OpKind::FuncReturn { operands } => oml_op_at(operands, 0).id == cur_id,
                OpKind::CfBr { dest, args } => {
                    ret_blocks.contains(&dest.raw()) && oml_op_at(args, 0).id == cur_id
                }
                OpKind::Generic { .. }
                | OpKind::FuncCall { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. } => false,
            };
        }
    }
    false
}

/// Collects all non-entry single-parameter block IDs in `f` that trivially forward their argument to `return`.
///
/// # Arguments
/// * `f` - Inspected `oml` [`FunctionSpec`].
///
/// # Returns
/// Set of return-forwarding block IDs.
pub(super) fn collect_trivial_ret_blocks(f: &FunctionSpec) -> BTreeSet<u32> {
    let mut ret_blocks: BTreeSet<u32> = BTreeSet::new();
    loop {
        let prev = ret_blocks.len();
        for (b_idx, blk) in f.blocks.iter().enumerate().skip(1) {
            let b_u32 = u32::try_from(b_idx).unwrap_or(u32::MAX);
            if let [param] = blk.args.as_slice()
                && block_forwards_param_to_ret(param.id, &blk.ops, &ret_blocks)
            {
                ret_blocks.insert(b_u32);
            }
        }
        if ret_blocks.len() == prev {
            return ret_blocks;
        }
    }
}

/// Sinks trivial (including multi-hop) `cf.br ^ret_merge(%res)` return blocks into predecessor call
/// blocks so `oml.direct_call` / `oml.apply_closure` across `if`/`match`/`let` arms qualify for `musttail`.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Tail-return-sunk `oml` [`MlirModuleSpec`].
#[must_use]
pub fn sink_tail_returns(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        let ret_blocks = collect_trivial_ret_blocks(f);
        for blk in &mut f.blocks {
            strip_poll_safepoints_before_ret_br(&mut blk.ops, &ret_blocks);
            fold_trailing_call_int_retag(&mut blk.ops);
        }
        if ret_blocks.is_empty() {
            continue;
        }
        for blk in &mut f.blocks {
            let n = blk.ops.len();
            if n < 2 {
                continue;
            }
            let sunk_val = match (
                blk.ops.get(n.saturating_sub(2)),
                blk.ops.get(n.saturating_sub(1)),
            ) {
                (Some(prev_op), Some(OpKind::CfBr { dest, args }))
                    if ret_blocks.contains(&dest.raw()) =>
                {
                    let passed = oml_op_at(args, 0);
                    let call_res_id = match prev_op {
                        OpKind::Generic {
                            op_name, results, ..
                        } if matches!(
                            op_name.as_str(),
                            "oml.direct_call" | "oml.apply_closure"
                        ) =>
                        {
                            results.first().map(|r| r.id)
                        }
                        OpKind::FuncCall { results, .. } => results.first().map(|r| r.id),
                        OpKind::Generic { .. }
                        | OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::CfSwitch { .. }
                        | OpKind::FuncReturn { .. } => None,
                    };
                    (call_res_id == Some(passed.id)).then_some(passed)
                }
                _ => None,
            };
            if let Some(v) = sunk_val {
                let _ = blk
                    .ops
                    .last_mut()
                    .map(|last_slot| *last_slot = OpKind::FuncReturn { operands: vec![v] });
            }
        }
    }
    out
}

/// Symbolic affine length expression relative to a float array's word size `len(arr_root)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SymLenRel {
    /// Untagged 64-bit integer `len(arr_root) + delta`.
    Untagged {
        /// Canonical root SSA ID of the base float array.
        arr_root: u32,
        /// Signed constant element offset added to `len(arr_root)`.
        delta: i64,
    },
    /// Tagged 63-bit OCaml integer arithmetic `2 * len(arr_root) + addend`.
    Scaled2 {
        /// Canonical root SSA ID of the base float array.
        arr_root: u32,
        /// Signed constant offset added to `2 * len(arr_root)`.
        addend: i64,
    },
}

/// Inclusive upper bound `idx <= upper` proven for a non-negative `0 <= idx` loop induction index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IdxUpper {
    /// Inclusive constant upper bound `0 <= idx <= val`.
    Const(i64),
    /// Inclusive symbolic upper bound `0 <= idx <= len(arr_root) + delta`.
    ArrLenPlus {
        /// Canonical root SSA ID of the referenced float array.
        arr_root: u32,
        /// Signed constant offset (`delta < 0` proves `idx < len(arr_root)`).
        delta: i64,
    },
}

/// Active loop-body induction bound guarding a set of CFG block indices.
pub(super) struct LoopInductionGuard {
    /// CFG block indices dominated by the loop's in-bounds branch.
    pub(super) body_blocks: BTreeSet<u32>,
    /// Canonical root SSA ID of the untagged `i64` induction variable (or `0` when tagged).
    pub(super) untagged_iv: Option<u32>,
    /// Canonical root SSA ID of the tagged `int63` induction variable (when `oml.untag_int` is used in body).
    pub(super) tagged_iv: Option<u32>,
    /// Proven inclusive upper bound on the untagged index.
    pub(super) upper: IdxUpper,
}

/// Static value, length, and induction facts gathered by [`elide_provable_float_array_bounds`].
#[derive(Default)]
pub(super) struct FloatBoundsFacts {
    /// Identity alias chain (`cast_or_invariant_param -> source_id`).
    pub(super) aliases: BTreeMap<u32, u32>,
    /// Known `i64` constants (`ssa_id -> i64`).
    pub(super) const_i64: BTreeMap<u32, i64>,
    /// Known non-negative constant lengths of `oml.alloc_double_array` (`arr_root -> len`).
    pub(super) arr_const_len: BTreeMap<u32, i64>,
    /// Symbolic element-count SSA ID passed to `oml.alloc_double_array` (`arr_root -> count_root`).
    pub(super) arr_count_ssa: BTreeMap<u32, u32>,
    /// Symbolic length affine map (`ssa_id -> SymLenRel`).
    pub(super) sym_len: BTreeMap<u32, SymLenRel>,
    /// Affine block-parameter offsets (`ssa_id -> (param_root, offset)`).
    pub(super) param_affine: BTreeMap<u32, (u32, i64)>,
    /// `oml.untag_int` operand map (`res_id -> src_root`).
    pub(super) untag_src: BTreeMap<u32, u32>,
    /// `llvm.icmp` definitions (`res_id -> (pred_code, lhs_root, rhs_root)`).
    pub(super) icmps: BTreeMap<u32, (i64, u32, u32)>,
}

impl FloatBoundsFacts {
    /// Resolves `id` through acyclic cast and single-source block-argument aliases.
    ///
    /// # Arguments
    /// * `id` - Candidate SSA ID.
    ///
    /// # Returns
    /// Canonical root SSA ID.
    pub(super) fn root(&self, mut id: u32) -> u32 {
        while let Some(&next) = self.aliases.get(&id) {
            id = next;
        }
        id
    }

    /// Checks whether `idx_id` is provably `0 <= idx < len(arr_id)` inside `block_id`.
    ///
    /// # Arguments
    /// * `block_id` - Enclosing 0-based CFG block index.
    /// * `arr_id` - Array operand SSA ID.
    /// * `idx_id` - Untagged `i64` index operand SSA ID.
    /// * `guards` - Discovered [`LoopInductionGuard`] slice.
    ///
    /// # Returns
    /// `true` when `0 <= idx < len(arr)` holds statically.
    pub(super) fn is_in_bounds(
        &self,
        block_id: u32,
        arr_id: u32,
        idx_id: u32,
        guards: &[LoopInductionGuard],
    ) -> bool {
        let arr_root = self.root(arr_id);
        let idx_root = self.root(idx_id);
        if let Some(&c) = self.const_i64.get(&idx_root)
            && c >= 0
            && self
                .arr_const_len
                .get(&arr_root)
                .is_some_and(|&len| c < len)
        {
            return true;
        }
        for g in guards {
            if !g.body_blocks.contains(&block_id) {
                continue;
            }
            let matches_iv = g.untagged_iv == Some(idx_root)
                || (self.untag_src.get(&idx_root).copied() == g.tagged_iv && g.tagged_iv.is_some());
            if !matches_iv {
                continue;
            }
            match g.upper {
                IdxUpper::Const(upper) => {
                    if upper >= 0
                        && self
                            .arr_const_len
                            .get(&arr_root)
                            .is_some_and(|&len| upper < len)
                    {
                        return true;
                    }
                }
                IdxUpper::ArrLenPlus {
                    arr_root: bound_arr,
                    delta,
                } => {
                    let same_len = bound_arr == arr_root
                        || (self.arr_count_ssa.contains_key(&bound_arr)
                            && self.arr_count_ssa.get(&bound_arr)
                                == self.arr_count_ssa.get(&arr_root));
                    if delta < 0 && same_len {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Records the canonical root of `args[a_idx]` into `non_self` when distinct from `param_id`.
///
/// # Arguments
/// * `non_self` - Set of distinct incoming non-self SSA roots.
/// * `facts` - Current [`FloatBoundsFacts`].
/// * `param_id` - Formal block-parameter SSA ID.
/// * `args` - Branch operand slice.
/// * `a_idx` - 0-based argument slot index.
pub(super) fn push_incoming_root(
    non_self: &mut BTreeSet<u32>,
    facts: &FloatBoundsFacts,
    param_id: u32,
    args: &[SsaVal],
    a_idx: usize,
) {
    let r = facts.root(oml_op_at(args, a_idx).id);
    if r != param_id {
        non_self.insert(r);
    }
}

/// Collects constant, alias, symbolic array-length, and `llvm.icmp` facts from `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Populated [`FloatBoundsFacts`].
pub(super) fn collect_float_bounds_facts(fn_spec: &FunctionSpec) -> FloatBoundsFacts {
    let mut facts = FloatBoundsFacts::default();
    for blk in &fn_spec.blocks {
        for &arg in &blk.args {
            facts.param_affine.insert(arg.id, (arg.id, 0));
        }
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "builtin.unrealized_conversion_cast"
            {
                let src_r = facts.root(oml_op_at(operands, 0).id);
                let res_id = oml_op_at(results, 0).id;
                if src_r != res_id {
                    facts.aliases.insert(res_id, src_r);
                }
            }
        }
    }
    for (b_idx, target_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
        let target_id = u32::try_from(b_idx).unwrap_or(0);
        for (a_idx, &param) in target_blk.args.iter().enumerate() {
            let mut non_self = BTreeSet::new();
            for pred in &fn_spec.blocks {
                for op in &pred.ops {
                    record_incoming_bounds_roots_from_op(
                        op,
                        target_id,
                        param.id,
                        a_idx,
                        &facts,
                        &mut non_self,
                    );
                }
            }
            if non_self.len() == 1 {
                facts.aliases.insert(
                    param.id,
                    non_self.iter().next().copied().unwrap_or(param.id),
                );
            }
        }
    }
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                record_generic_bounds_fact(&mut facts, op_name, operands, results, attrs);
            }
        }
    }
    facts
}

/// Records non-self incoming SSA roots forwarded to `(target_id, a_idx)` by terminator `op`.
///
/// # Arguments
/// * `op` - Inspected predecessor [`OpKind`].
/// * `target_id` - Destination block raw ID.
/// * `param_id` - Destination block parameter SSA ID.
/// * `a_idx` - Parameter slot index within `target_id`.
/// * `facts` - Current [`FloatBoundsFacts`].
/// * `non_self` - Output set accumulating non-self root SSA IDs.
pub(super) fn record_incoming_bounds_roots_from_op(
    op: &OpKind,
    target_id: u32,
    param_id: u32,
    a_idx: usize,
    facts: &FloatBoundsFacts,
    non_self: &mut BTreeSet<u32>,
) {
    match op {
        OpKind::CfBr { dest, args } if dest.raw() == target_id => {
            push_incoming_root(non_self, facts, param_id, args, a_idx);
        }
        OpKind::CfCondBr {
            true_dest,
            true_args,
            false_dest,
            false_args,
            ..
        } => {
            if true_dest.raw() == target_id {
                push_incoming_root(non_self, facts, param_id, true_args, a_idx);
            }
            if false_dest.raw() == target_id {
                push_incoming_root(non_self, facts, param_id, false_args, a_idx);
            }
        }
        OpKind::CfSwitch {
            default_dest,
            default_args,
            cases,
            ..
        } => {
            if default_dest.raw() == target_id {
                push_incoming_root(non_self, facts, param_id, default_args, a_idx);
            }
            for (_, c_dest, c_args) in cases {
                if c_dest.raw() == target_id {
                    push_incoming_root(non_self, facts, param_id, c_args, a_idx);
                }
            }
        }
        OpKind::CfBr { .. }
        | OpKind::Generic { .. }
        | OpKind::FuncCall { .. }
        | OpKind::FuncReturn { .. } => {}
    }
}

/// Updates [`FloatBoundsFacts`] for a single `OpKind::Generic` instruction.
///
/// # Arguments
/// * `facts` - Mutable [`FloatBoundsFacts`].
/// * `op_name` - Operation name.
/// * `operands` - Operand slice.
/// * `results` - Result slice.
/// * `attrs` - Attribute slice.
pub(super) fn record_generic_bounds_fact(
    facts: &mut FloatBoundsFacts,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let Some(res) = results.first() else {
        return;
    };
    let res_id = res.id;
    match op_name {
        "arith.constant" => {
            if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                facts.const_i64.insert(res_id, *v);
            }
        }
        "oml.alloc_double_array" => {
            let cnt_r = facts.root(oml_op_at(operands, 1).id);
            facts.arr_count_ssa.insert(res_id, cnt_r);
            facts.sym_len.entry(cnt_r).or_insert(SymLenRel::Untagged {
                arr_root: res_id,
                delta: 0,
            });
            if let Some(&c) = facts.const_i64.get(&cnt_r)
                && c >= 0
            {
                facts.arr_const_len.insert(res_id, c);
            }
        }
        "oml.header_wosize" => {
            let arr_root = facts.root(oml_op_at(operands, 0).id);
            facts
                .sym_len
                .insert(res_id, SymLenRel::Untagged { arr_root, delta: 0 });
        }
        "oml.tag_int" => {
            let src_r = facts.root(oml_op_at(operands, 0).id);
            if let Some(&c) = facts.const_i64.get(&src_r) {
                facts.const_i64.insert(res_id, (c.wrapping_shl(1)) | 1);
            }
            if let Some(&SymLenRel::Untagged { arr_root, delta }) = facts.sym_len.get(&src_r) {
                facts.sym_len.insert(
                    res_id,
                    SymLenRel::Scaled2 {
                        arr_root,
                        addend: delta.saturating_mul(2).saturating_add(1),
                    },
                );
            }
        }
        "oml.untag_int" => {
            let src_r = facts.root(oml_op_at(operands, 0).id);
            let base_src = facts
                .param_affine
                .get(&src_r)
                .filter(|&&(_, off)| off == 0)
                .map_or(src_r, |&(p, _)| p);
            facts.untag_src.insert(res_id, base_src);
            if let Some(&c) = facts.const_i64.get(&src_r) {
                facts.const_i64.insert(res_id, c >> 1);
            }
            if let Some(&rel) = facts.sym_len.get(&src_r)
                && let SymLenRel::Scaled2 { arr_root, addend } = rel
                && (addend & 1) != 0
            {
                facts.sym_len.insert(
                    res_id,
                    SymLenRel::Untagged {
                        arr_root,
                        delta: (addend.saturating_sub(1)) >> 1,
                    },
                );
            }
        }
        _ => record_llvm_arith_bounds_fact(facts, op_name, operands, res_id, attrs),
    }
}

/// Updates [`FloatBoundsFacts`] for `llvm.add`/`sub`/`or`/`and`/`shl`/`ashr`/`icmp` operations.
///
/// # Arguments
/// * `facts` - Mutable [`FloatBoundsFacts`].
/// * `op_name` - `llvm.*` operation name.
/// * `operands` - Operand slice.
/// * `res_id` - Result SSA ID.
/// * `attrs` - Attribute slice.
pub(super) fn record_llvm_arith_bounds_fact(
    facts: &mut FloatBoundsFacts,
    op_name: &str,
    operands: &[SsaVal],
    res_id: u32,
    attrs: &[(String, MlirAttr)],
) {
    match op_name {
        "llvm.add" | "llvm.sub" => {
            let a_r = facts.root(oml_op_at(operands, 0).id);
            let b_r = facts.root(oml_op_at(operands, 1).id);
            let is_sub = op_name == "llvm.sub";
            if let Some(&bc) = facts.const_i64.get(&b_r) {
                let signed_b = if is_sub { bc.wrapping_neg() } else { bc };
                if let Some(&ac) = facts.const_i64.get(&a_r) {
                    facts.const_i64.insert(res_id, ac.wrapping_add(signed_b));
                }
                if let Some(&(p_root, off)) = facts.param_affine.get(&a_r) {
                    facts
                        .param_affine
                        .insert(res_id, (p_root, off.saturating_add(signed_b)));
                }
                if let Some(&rel) = facts.sym_len.get(&a_r) {
                    let next_rel = match rel {
                        SymLenRel::Untagged { arr_root, delta } => SymLenRel::Untagged {
                            arr_root,
                            delta: delta.saturating_add(signed_b),
                        },
                        SymLenRel::Scaled2 { arr_root, addend } => SymLenRel::Scaled2 {
                            arr_root,
                            addend: addend.saturating_add(signed_b),
                        },
                    };
                    facts.sym_len.insert(res_id, next_rel);
                }
            }
        }
        "llvm.or" => {
            let a_r = facts.root(oml_op_at(operands, 0).id);
            let b_r = facts.root(oml_op_at(operands, 1).id);
            if let (Some(&ac), Some(&bc)) = (facts.const_i64.get(&a_r), facts.const_i64.get(&b_r)) {
                facts.const_i64.insert(res_id, ac | bc);
            }
            if facts.const_i64.get(&b_r) == Some(&1) {
                if let Some(&(p_root, off)) = facts.param_affine.get(&a_r) {
                    facts.param_affine.insert(res_id, (p_root, off));
                }
                if let Some(&rel) = facts.sym_len.get(&a_r)
                    && matches!(rel, SymLenRel::Scaled2 { addend, .. } if (addend & 1) != 0)
                {
                    facts.sym_len.insert(res_id, rel);
                }
            }
        }
        "llvm.and" | "llvm.shl" | "llvm.ashr" => {
            let a_r = facts.root(oml_op_at(operands, 0).id);
            let b_r = facts.root(oml_op_at(operands, 1).id);
            if let (Some(&ac), Some(&bc)) = (facts.const_i64.get(&a_r), facts.const_i64.get(&b_r)) {
                let folded = match op_name {
                    "llvm.and" => ac & bc,
                    "llvm.shl" => ac.wrapping_shl(u32::try_from(bc & 63).unwrap_or(0)),
                    _ => ac.wrapping_shr(u32::try_from(bc & 63).unwrap_or(0)),
                };
                facts.const_i64.insert(res_id, folded);
            }
        }
        "llvm.icmp" => {
            if let Some(MlirAttr::I64(code)) = find_attr(attrs, "predicate") {
                let lhs_r = facts.root(oml_op_at(operands, 0).id);
                let rhs_r = facts.root(oml_op_at(operands, 1).id);
                facts.icmps.insert(res_id, (*code, lhs_r, rhs_r));
            }
        }
        _ => {}
    }
}

/// Collects CFG block IDs reachable from `true_dest` prior to `hdr_id`, returning `None` if
/// `false_dest` or pre-header blocks (`< hdr_id`) are reachable without re-entering `hdr_id`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] CFG.
/// * `hdr_id` - Loop header block ID.
/// * `true_dest` - In-bounds loop body entry block ID.
/// * `false_dest` - Out-of-loop exit block ID.
///
/// # Returns
/// Guarded loop-body block ID set when `true_dest` strictly dominates the loop body.
pub(super) fn collect_guarded_loop_body_blocks(
    fn_spec: &FunctionSpec,
    hdr_id: u32,
    true_dest: u32,
    false_dest: u32,
) -> Option<BTreeSet<u32>> {
    if true_dest == hdr_id || true_dest == false_dest {
        return None;
    }
    let mut visited = BTreeSet::new();
    let mut queue = vec![true_dest];
    while let Some(cur) = queue.pop() {
        if cur == hdr_id {
            continue;
        }
        if cur < hdr_id || cur == false_dest {
            return None;
        }
        if !visited.insert(cur) {
            continue;
        }
        let blk = fn_spec.blocks.get(usize::try_from(cur).unwrap_or(0))?;
        for op in &blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => queue.push(dest.raw()),
                OpKind::CfCondBr {
                    true_dest: td,
                    false_dest: fd,
                    ..
                } => {
                    queue.push(td.raw());
                    queue.push(fd.raw());
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    queue.push(default_dest.raw());
                    for (_, c_dest, _) in cases {
                        queue.push(c_dest.raw());
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    Some(visited)
}

/// Discovers canonical `for idx = start to limit` loop headers (`0 <= idx <= upper`) in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
/// * `facts` - Precomputed [`FloatBoundsFacts`].
///
/// # Returns
/// Discovered [`LoopInductionGuard`] list.
pub(super) fn discover_loop_induction_guards(
    fn_spec: &FunctionSpec,
    facts: &FloatBoundsFacts,
) -> Vec<LoopInductionGuard> {
    let mut guards = Vec::new();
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
        let Some((min_init, all_odd_init)) =
            verify_monotonic_loop_iv(fn_spec, facts, hdr_id, param_pos, iv_id)
        else {
            continue;
        };
        if min_init < 0 {
            continue;
        }
        let Some(body_blocks) =
            collect_guarded_loop_body_blocks(fn_spec, hdr_id, true_dest.raw(), false_dest.raw())
        else {
            continue;
        };
        let is_slt = pred_code == 2;
        if let Some(upper_u) = derive_untagged_upper(facts, rhs_r, is_slt) {
            guards.push(LoopInductionGuard {
                body_blocks: body_blocks.clone(),
                untagged_iv: Some(iv_id),
                tagged_iv: None,
                upper: upper_u,
            });
        }
        if all_odd_init && let Some(upper_t) = derive_tagged_upper(facts, rhs_r, is_slt) {
            guards.push(LoopInductionGuard {
                body_blocks,
                untagged_iv: None,
                tagged_iv: Some(iv_id),
                upper: upper_t,
            });
        }
    }
    guards
}

/// Verifies that block parameter `(hdr_id, param_pos)` (`iv_id`) receives constants on all
/// forward preheader edges and `iv_id + step` (`step >= 0`) on at least one backedge.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`].
/// * `facts` - [`FloatBoundsFacts`].
/// * `hdr_id` - Header block index.
/// * `param_pos` - Parameter slot in `hdr_id`.
/// * `iv_id` - Induction parameter SSA ID.
///
/// # Returns
/// `Some((min_init_const, all_odd_init))` when valid.
pub(super) fn verify_monotonic_loop_iv(
    fn_spec: &FunctionSpec,
    facts: &FloatBoundsFacts,
    hdr_id: u32,
    param_pos: usize,
    iv_id: u32,
) -> Option<(i64, bool)> {
    let mut min_init: Option<i64> = None;
    let mut all_odd = true;
    let mut has_backedge = false;

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let src_b = u32::try_from(b_idx).unwrap_or(0);
        for op in &blk.ops {
            let mut incoming: Vec<u32> = Vec::new();
            match op {
                OpKind::CfBr { dest, args } if dest.raw() == hdr_id => {
                    incoming.push(facts.root(oml_op_at(args, param_pos).id));
                }
                OpKind::CfCondBr {
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                    ..
                } => {
                    if true_dest.raw() == hdr_id {
                        incoming.push(facts.root(oml_op_at(true_args, param_pos).id));
                    }
                    if false_dest.raw() == hdr_id {
                        incoming.push(facts.root(oml_op_at(false_args, param_pos).id));
                    }
                }
                OpKind::CfSwitch {
                    default_dest,
                    default_args,
                    cases,
                    ..
                } => {
                    if default_dest.raw() == hdr_id {
                        incoming.push(facts.root(oml_op_at(default_args, param_pos).id));
                    }
                    for (_, c_dest, c_args) in cases {
                        if c_dest.raw() == hdr_id {
                            incoming.push(facts.root(oml_op_at(c_args, param_pos).id));
                        }
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::Generic { .. }
                | OpKind::FuncCall { .. }
                | OpKind::FuncReturn { .. } => {}
            }
            for arg_r in incoming {
                if src_b < hdr_id {
                    let init_c = *facts.const_i64.get(&arg_r)?;
                    all_odd &= (init_c & 1) != 0;
                    min_init = Some(min_init.map_or(init_c, |m| m.min(init_c)));
                } else {
                    let &(base_p, step) = facts.param_affine.get(&arg_r)?;
                    if base_p != iv_id || step < 0 {
                        return None;
                    }
                    has_backedge = true;
                }
            }
        }
    }
    has_backedge.then_some((min_init?, all_odd))
}

/// Derives an [`IdxUpper`] from an untagged `i64` loop bound operand `rhs_r`.
///
/// # Arguments
/// * `facts` - [`FloatBoundsFacts`].
/// * `rhs_r` - Canonical RHS SSA ID of `slt`/`sle`.
/// * `is_slt` - `true` for strict `<` (`slt`), `false` for `<=` (`sle`).
///
/// # Returns
/// Proven [`IdxUpper`] if `rhs_r` is a constant or untagged symbolic array length.
pub(super) fn derive_untagged_upper(
    facts: &FloatBoundsFacts,
    rhs_r: u32,
    is_slt: bool,
) -> Option<IdxUpper> {
    let adj = if is_slt { -1_i64 } else { 0_i64 };
    if let Some(&c) = facts.const_i64.get(&rhs_r) {
        return Some(IdxUpper::Const(c.saturating_add(adj)));
    }
    if let Some(&SymLenRel::Untagged { arr_root, delta }) = facts.sym_len.get(&rhs_r) {
        return Some(IdxUpper::ArrLenPlus {
            arr_root,
            delta: delta.saturating_add(adj),
        });
    }
    None
}

/// Derives an [`IdxUpper`] from a 63-bit tagged OCaml `int` loop bound operand `rhs_r`.
///
/// # Arguments
/// * `facts` - [`FloatBoundsFacts`].
/// * `rhs_r` - Canonical RHS SSA ID of `slt`/`sle`.
/// * `is_slt` - `true` for strict `<` (`slt`), `false` for `<=` (`sle`).
///
/// # Returns
/// Proven [`IdxUpper`] on `untag_int(iv)` if `rhs_r` is an odd tagged constant or `Scaled2` length.
pub(super) fn derive_tagged_upper(
    facts: &FloatBoundsFacts,
    rhs_r: u32,
    is_slt: bool,
) -> Option<IdxUpper> {
    let adj = if is_slt { -1_i64 } else { 0_i64 };
    if let Some(&c) = facts.const_i64.get(&rhs_r)
        && (c & 1) != 0
    {
        return Some(IdxUpper::Const((c >> 1).saturating_add(adj)));
    }
    if let Some(&SymLenRel::Scaled2 { arr_root, addend }) = facts.sym_len.get(&rhs_r)
        && (addend & 1) != 0
    {
        let untagged_delta = (addend.saturating_sub(1)) >> 1;
        return Some(IdxUpper::ArrLenPlus {
            arr_root,
            delta: untagged_delta.saturating_add(adj),
        });
    }
    None
}

/// Elides provably redundant bounds checks on `oml.float_array_get` and `oml.float_array_set`.
///
/// Rewrites [`BoundsCheckMode::Checked`] to [`BoundsCheckMode::ProvablyInBounds`] whenever
/// `0 <= idx` and `upper < array_len` holds statically.
///
/// # Arguments
/// * `fn_spec` - Mutable `oml` [`FunctionSpec`] to optimize in place.
pub fn elide_provable_float_array_bounds(fn_spec: &mut FunctionSpec) {
    let facts = collect_float_bounds_facts(fn_spec);
    let guards = discover_loop_induction_guards(fn_spec, &facts);

    for (b_idx, blk) in fn_spec.blocks.iter_mut().enumerate() {
        let block_id = u32::try_from(b_idx).unwrap_or(0);
        for op in &mut blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                attrs,
                ..
            } = op
                && (op_name == "oml.float_array_get" || op_name == "oml.float_array_set")
            {
                let cur_mode = match find_attr(attrs, "bounds_mode") {
                    Some(MlirAttr::Str(s)) => {
                        BoundsCheckMode::from_attr_str(s).unwrap_or(BoundsCheckMode::Checked)
                    }
                    _ => BoundsCheckMode::Checked,
                };
                if cur_mode != BoundsCheckMode::Checked {
                    continue;
                }
                let arr_id = oml_op_at(operands, 0).id;
                let idx_id = oml_op_at(operands, 1).id;
                if facts.is_in_bounds(block_id, arr_id, idx_id, &guards) {
                    let inb_str = BoundsCheckMode::ProvablyInBounds.as_attr_str().to_owned();
                    if let Some((_, val)) = attrs.iter_mut().find(|(k, _)| k == "bounds_mode") {
                        *val = MlirAttr::Str(inb_str);
                    } else {
                        attrs.push((String::from("bounds_mode"), MlirAttr::Str(inb_str)));
                    }
                }
            }
        }
    }
}
