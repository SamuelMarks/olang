// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Low-level `oml` GC write-barrier, young-alloc, and leaf-safepoint optimization passes.

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{
    AttrFlag, BuiltinScalarType, FunctionSpec, MlirAttr, MlirModuleSpec, MlirType, OmlType, OpKind,
    SsaVal,
};
use olang_types::{BoundsCheckMode, GcLeafStatus};

use crate::hloml_passes::{find_attr, rewrite_op_operands};

/// Maximum combined payload word count (`Max_young_wosize = 256`) for coalesced minor-heap blocks.
const MAX_COALESCED_WOSIZE: i64 = 256;

/// Checks whether an `oml` / `func` operation may trigger a minor GC or cross a safepoint.
///
/// # Arguments
/// * `op` - Candidate [`OpKind`].
///
/// # Returns
/// `true` if `op` can run the garbage collector, switch fibers, or invoke arbitrary OCaml/GC code.
fn may_trigger_gc_or_safepoint(op: &OpKind) -> bool {
    match op {
        OpKind::FuncCall { .. } => true,
        OpKind::Generic { op_name, attrs, .. } => match op_name.as_str() {
            "oml.c_call_noalloc" => matches!(
                find_attr(attrs, "wasm_may_gc"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            ),
            "oml.poll_safepoint"
            | "oml.alloc_small"
            | "oml.alloc_shr"
            | "oml.alloc_double_array"
            | "oml.box_float"
            | "oml.alloc_closure"
            | "oml.alloc_fiber"
            | "oml.apply_closure"
            | "oml.direct_call"
            | "oml.c_call_gc"
            | "oml.caml_modify"
            | "oml.runstack"
            | "oml.perform_switch"
            | "oml.resume_fiber"
            | "oml.discontinue_fiber"
            | "oml.reperform_unhandled"
            | "oml.raise_value" => true,
            _ => false,
        },
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    }
}

/// Fallback sentinel [`SsaVal`] returned when indexing past an empty operand/result slice.
const SENTINEL_OML_VAL: SsaVal = SsaVal {
    id: u32::MAX,
    ty: MlirType::Oml(OmlType::Value),
};

/// Safe panic-free operand/result lookup returning [`SENTINEL_OML_VAL`] if out of bounds.
///
/// # Arguments
/// * `vals` - Operand or result [`SsaVal`] slice.
/// * `idx` - 0-based slot index.
///
/// # Returns
/// [`SsaVal`] at `idx`, or [`SENTINEL_OML_VAL`].
#[inline]
pub(crate) fn oml_op_at(vals: &[SsaVal], idx: usize) -> SsaVal {
    vals.get(idx).copied().unwrap_or(SENTINEL_OML_VAL)
}

/// Static runtime representation lattice for `!oml.value` SSA definitions and CFG joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueRepKind {
    /// Representation may be either a tagged immediate or a heap block pointer (`⊥`).
    Unknown,
    /// Provably `LSB == 1` 63-bit tagged immediate (`int`, `bool`, `char`, `unit`, constant ADT).
    ImmediateInt63,
    /// Provably `LSB == 0` non-null aligned heap block pointer.
    BoxedPtr,
}

impl ValueRepKind {
    /// Computes the greatest-lower-bound meet of two [`ValueRepKind`] lattice elements.
    ///
    /// # Arguments
    /// * `other` - Second [`ValueRepKind`] element.
    ///
    /// # Returns
    /// `self` when `self == other`, otherwise [`ValueRepKind::Unknown`].
    #[must_use]
    pub fn meet(self, other: Self) -> Self {
        if self == other { self } else { Self::Unknown }
    }
}

/// Fixed-point monotone parity and [`ValueRepKind`] dataflow state for [`analyze_value_reps`].
#[derive(Default)]
struct ValueRepState {
    /// Known odd `i64` SSA IDs (`LSB == 1`).
    odd_i64: BTreeSet<u32>,
    /// Known even `i64` SSA IDs (`LSB == 0`).
    even_i64: BTreeSet<u32>,
    /// Known strictly positive `i64` constant SSA IDs (`> 0`).
    pos_i64: BTreeSet<u32>,
    /// Known tagged-immediate `!oml.value` SSA IDs (`LSB == 1`).
    imm_vals: BTreeSet<u32>,
    /// Known heap-pointer `!oml.value` SSA IDs (`LSB == 0`).
    boxed_vals: BTreeSet<u32>,
    /// Block parameters downgraded to [`ValueRepKind::Unknown`] due to mixed inputs.
    mixed_joins: BTreeSet<u32>,
}

impl ValueRepState {
    /// Propagates proven [`ValueRepKind`] and `i64` parity invariants across non-entry CFG block parameters.
    ///
    /// # Arguments
    /// * `fn_spec` - [`FunctionSpec`] being analyzed.
    fn propagate_across_block_args(&mut self, fn_spec: &FunctionSpec) {
        for (b_idx, target_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
            for (a_idx, &param) in target_blk.args.iter().enumerate() {
                let mut incoming: Vec<u32> = Vec::new();
                for pred in &fn_spec.blocks {
                    for op in &pred.ops {
                        match op {
                            OpKind::CfBr { dest, args }
                                if usize::try_from(dest.raw()) == Ok(b_idx) =>
                            {
                                let _ = args.get(a_idx).map(|arg| incoming.push(arg.id));
                            }
                            OpKind::CfCondBr {
                                true_dest,
                                true_args,
                                false_dest,
                                false_args,
                                ..
                            } => {
                                if usize::try_from(true_dest.raw()) == Ok(b_idx) {
                                    let _ = true_args.get(a_idx).map(|arg| incoming.push(arg.id));
                                }
                                if usize::try_from(false_dest.raw()) == Ok(b_idx) {
                                    let _ = false_args.get(a_idx).map(|arg| incoming.push(arg.id));
                                }
                            }
                            OpKind::CfSwitch {
                                default_dest,
                                default_args,
                                cases,
                                ..
                            } => {
                                if usize::try_from(default_dest.raw()) == Ok(b_idx) {
                                    let _ =
                                        default_args.get(a_idx).map(|arg| incoming.push(arg.id));
                                }
                                for (_, c_dest, c_args) in cases {
                                    if usize::try_from(c_dest.raw()) == Ok(b_idx) {
                                        let _ = c_args.get(a_idx).map(|arg| incoming.push(arg.id));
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
                let non_self: Vec<u32> =
                    incoming.into_iter().filter(|&id| id != param.id).collect();
                let Some(&first_id) = non_self.first() else {
                    continue;
                };
                if param.ty == MlirType::Oml(OmlType::Value) {
                    let rep_of = |id: u32| {
                        if self.imm_vals.contains(&id) {
                            ValueRepKind::ImmediateInt63
                        } else if self.boxed_vals.contains(&id) {
                            ValueRepKind::BoxedPtr
                        } else {
                            ValueRepKind::Unknown
                        }
                    };
                    let joined = non_self
                        .iter()
                        .skip(1)
                        .fold(rep_of(first_id), |acc, &id| acc.meet(rep_of(id)));
                    match joined {
                        ValueRepKind::ImmediateInt63 => {
                            self.imm_vals.insert(param.id);
                        }
                        ValueRepKind::BoxedPtr => {
                            self.boxed_vals.insert(param.id);
                        }
                        ValueRepKind::Unknown => {
                            self.mixed_joins.insert(param.id);
                        }
                    }
                } else if param.ty == MlirType::Builtin(BuiltinScalarType::I64) {
                    if non_self.iter().all(|id| self.odd_i64.contains(id)) {
                        self.odd_i64.insert(param.id);
                    } else if non_self.iter().all(|id| self.even_i64.contains(id)) {
                        self.even_i64.insert(param.id);
                    }
                }
            }
        }
    }

    /// Updates parity and [`ValueRepKind`] facts from a single generic operation result.
    ///
    /// # Arguments
    /// * `op_name` - Generic operation name.
    /// * `operands` - Operation operand slice.
    /// * `res` - First operation result [`SsaVal`].
    /// * `attrs` - Operation attribute slice.
    fn observe_generic_op(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        res: SsaVal,
        attrs: &[(String, MlirAttr)],
    ) {
        let a = oml_op_at(operands, 0);
        let b = oml_op_at(operands, 1);
        match op_name {
            "arith.constant" => {
                if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                    if *v > 0 {
                        self.pos_i64.insert(res.id);
                    }
                    if (v & 1) != 0 {
                        self.odd_i64.insert(res.id);
                    } else {
                        self.even_i64.insert(res.id);
                    }
                }
            }
            "oml.tag_int" => {
                self.imm_vals.insert(res.id);
            }
            "oml.alloc_small"
            | "oml.alloc_shr"
            | "oml.alloc_closure"
            | "oml.alloc_double_array"
            | "oml.box_float"
            | "oml.const_block_global" => {
                self.boxed_vals.insert(res.id);
            }
            "builtin.unrealized_conversion_cast" => {
                if res.ty == MlirType::Builtin(BuiltinScalarType::I64)
                    && self.imm_vals.contains(&a.id)
                {
                    self.odd_i64.insert(res.id);
                } else if res.ty == MlirType::Oml(OmlType::Value) && self.odd_i64.contains(&a.id) {
                    self.imm_vals.insert(res.id);
                }
            }
            "llvm.add" | "llvm.sub" | "llvm.xor" => {
                let a_odd = self.odd_i64.contains(&a.id);
                let a_even = self.even_i64.contains(&a.id);
                let b_odd = self.odd_i64.contains(&b.id);
                let b_even = self.even_i64.contains(&b.id);
                if (a_odd && b_odd) || (a_even && b_even) {
                    self.even_i64.insert(res.id);
                } else if (a_odd && b_even) || (a_even && b_odd) {
                    self.odd_i64.insert(res.id);
                }
            }
            "llvm.mul" => {
                if self.even_i64.contains(&a.id) || self.even_i64.contains(&b.id) {
                    self.even_i64.insert(res.id);
                } else if self.odd_i64.contains(&a.id) && self.odd_i64.contains(&b.id) {
                    self.odd_i64.insert(res.id);
                }
            }
            "llvm.shl" if self.pos_i64.contains(&b.id) => {
                self.even_i64.insert(res.id);
            }
            "llvm.or" if self.odd_i64.contains(&a.id) || self.odd_i64.contains(&b.id) => {
                self.odd_i64.insert(res.id);
            }
            "llvm.and" if self.odd_i64.contains(&a.id) && self.odd_i64.contains(&b.id) => {
                self.odd_i64.insert(res.id);
            }
            _ => {}
        }
    }
}

/// Checks whether formal entry `!oml.value` parameter `param_id` is proven `ImmediateInt63`
/// because it is unconditionally used as a tagged integer (`untag_int` or `cast -> i64` arithmetic)
/// in the function body and never passed to any heap-block or unknown external operation.
///
/// # Arguments
/// * `fn_spec` - Enclosing `oml` [`FunctionSpec`].
/// * `param_id` - Candidate entry parameter SSA ID.
///
/// # Returns
/// `true` when `param_id` is guaranteed to be a 63-bit immediate integer (`LSB == 1`).
fn is_entry_param_unconditionally_int(fn_spec: &FunctionSpec, param_id: u32) -> bool {
    let mut cast_i64_ids = BTreeSet::new();
    let mut has_int_witness = false;
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if non_generic_op_rejects_int_param(op, param_id, &cast_i64_ids) {
                return false;
            }
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
            {
                let uses_param = operands.iter().any(|v| v.id == param_id);
                let uses_cast = operands.iter().any(|v| cast_i64_ids.contains(&v.id));
                if uses_param {
                    match op_name.as_str() {
                        "oml.untag_int" => {
                            has_int_witness = true;
                        }
                        "builtin.unrealized_conversion_cast" => {
                            if let Some(&r) = results.first()
                                && r.ty == MlirType::Builtin(BuiltinScalarType::I64)
                            {
                                cast_i64_ids.insert(r.id);
                            } else {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                } else if uses_cast {
                    if matches!(op_name.as_str(), "llvm.add" | "llvm.mul") {
                        has_int_witness = true;
                    } else if matches!(
                        op_name.as_str(),
                        "llvm.or"
                            | "llvm.sub"
                            | "llvm.xor"
                            | "llvm.and"
                            | "llvm.shl"
                            | "llvm.lshr"
                            | "llvm.ashr"
                    ) {
                        // Allowed integer bit/comparison op, not sufficient alone without untag/add/mul/odd-or.
                        if op_name == "llvm.or"
                            && operands.iter().all(|v| {
                                cast_i64_ids.contains(&v.id)
                                    || fn_spec.blocks.iter().flat_map(|b| &b.ops).any(|def| {
                                        matches!(
                                            def,
                                            OpKind::Generic { op_name: dn, results: dr, attrs: da, .. }
                                            if dn == "arith.constant"
                                                && dr.first().is_some_and(|r| r.id == v.id)
                                                && matches!(find_attr(da, "value"), Some(MlirAttr::I64(c)) if (c & 1) != 0)
                                        )
                                    })
                            })
                        {
                            has_int_witness = true;
                        }
                    } else {
                        return false;
                    }
                }
            }
        }
    }
    has_int_witness
}

/// Checks whether a non-generic CFG/call operation invalidates `param_id`'s unconditional-int proof.
///
/// # Arguments
/// * `op` - Non-generic [`OpKind`].
/// * `param_id` - Candidate entry parameter SSA ID.
/// * `cast_i64_ids` - Set of `i64` cast aliases derived from `param_id`.
///
/// # Returns
/// `true` if `op` leaks `param_id` or one of its `i64` casts in a non-witness position.
fn non_generic_op_rejects_int_param(
    op: &OpKind,
    param_id: u32,
    cast_i64_ids: &BTreeSet<u32>,
) -> bool {
    match op {
        OpKind::FuncCall { args, .. } => args
            .iter()
            .any(|v| v.id == param_id || cast_i64_ids.contains(&v.id)),
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            cond.id == param_id
                || true_args.iter().any(|v| cast_i64_ids.contains(&v.id))
                || false_args.iter().any(|v| cast_i64_ids.contains(&v.id))
        }
        OpKind::CfSwitch {
            flag,
            default_args,
            cases,
            ..
        } => {
            flag.id == param_id
                || default_args.iter().any(|v| cast_i64_ids.contains(&v.id))
                || cases
                    .iter()
                    .any(|(_, _, c_args)| c_args.iter().any(|v| cast_i64_ids.contains(&v.id)))
        }
        OpKind::CfBr { args, .. } | OpKind::FuncReturn { operands: args } => {
            args.iter().any(|v| cast_i64_ids.contains(&v.id))
        }
        OpKind::Generic { .. } => false,
    }
}

/// Computes the monotone fixed-point [`ValueRepKind`] map across all `!oml.value` SSA definitions in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Map from SSA value ID to its proven [`ValueRepKind`].
#[must_use]
pub fn analyze_value_reps(fn_spec: &FunctionSpec) -> BTreeMap<u32, ValueRepKind> {
    let mut state = ValueRepState::default();
    for b0 in fn_spec.blocks.iter().take(1) {
        for &arg in &b0.args {
            if arg.ty == MlirType::Oml(OmlType::Value)
                && is_entry_param_unconditionally_int(fn_spec, arg.id)
            {
                state.imm_vals.insert(arg.id);
            }
        }
    }
    loop {
        let prev = (
            state.odd_i64.len(),
            state.even_i64.len(),
            state.imm_vals.len(),
            state.boxed_vals.len(),
        );
        state.mixed_joins.clear();
        state.propagate_across_block_args(fn_spec);
        for blk in &fn_spec.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = op
                    && let Some(&res) = results.first()
                {
                    state.observe_generic_op(op_name, operands, res, attrs);
                }
            }
        }
        let cur = (
            state.odd_i64.len(),
            state.even_i64.len(),
            state.imm_vals.len(),
            state.boxed_vals.len(),
        );
        if cur == prev {
            break;
        }
    }

    let mut out = BTreeMap::new();
    for id in state.mixed_joins {
        out.insert(id, ValueRepKind::Unknown);
    }
    for id in state.boxed_vals {
        out.insert(id, ValueRepKind::BoxedPtr);
    }
    for id in state.imm_vals {
        out.insert(id, ValueRepKind::ImmediateInt63);
    }
    out
}

/// Collects SSA value IDs across `fn_spec` that are provably `LSB == 1` tagged immediates via fixed-point dataflow.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Set of SSA IDs guaranteed to have bit `0 == 1` (never heap pointers).
pub(crate) fn collect_provable_immediates(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    analyze_value_reps(fn_spec)
        .into_iter()
        .filter_map(|(id, rep)| (rep == ValueRepKind::ImmediateInt63).then_some(id))
        .collect()
}

/// Collects non-entry blocks whose sole CFG predecessor is a strictly earlier block (`pred < blk`).
///
/// Forward single-predecessor edges in `oml` carry no safepoint poll, so `fresh_young` nursery provenance
/// at the end of `pred` remains valid at the entry of `blk`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Map `target_block_idx -> sole_forward_pred_idx`.
fn collect_single_forward_preds(fn_spec: &FunctionSpec) -> BTreeMap<usize, usize> {
    let mut preds: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); fn_spec.blocks.len()];
    let mut record = |p_idx: usize, dest: olang_mlir::builder::BlockId| {
        let d_idx = usize::try_from(dest.raw()).unwrap_or(usize::MAX);
        let _ = preds.get_mut(d_idx).map(|set| set.insert(p_idx));
    };
    for (p_idx, blk) in fn_spec.blocks.iter().enumerate() {
        for op in &blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => record(p_idx, *dest),
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    record(p_idx, *true_dest);
                    record(p_idx, *false_dest);
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    record(p_idx, *default_dest);
                    for (_, c_dest, _) in cases {
                        record(p_idx, *c_dest);
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    let mut out = BTreeMap::new();
    for (b_idx, pset) in preds.into_iter().enumerate().skip(1) {
        if pset.len() == 1 {
            for p_idx in pset {
                if p_idx < b_idx {
                    out.insert(b_idx, p_idx);
                }
            }
        }
    }
    out
}

/// Runs `oml-elim-write-barriers`, replacing `oml.caml_modify` with `oml.store_init`.
///
/// Rewrites stores into stack blocks, uncrossed fresh-young blocks (including coalesced nursery
/// slices and forward single-predecessor arms), and `tmc_init` write-once `Val_unit` holes
/// receiving provably immediate values, while retaining `oml.caml_modify` on mutable heap blocks
/// so concurrent Yuasa SATB deletion shading is preserved.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Write-barrier-optimized [`MlirModuleSpec`].
#[must_use]
pub fn elim_write_barriers(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        let imm_vals = collect_provable_immediates(f);
        let single_fwd_preds = collect_single_forward_preds(f);
        let stack_blocks = collect_stack_block_ids(f);
        let mut exit_young: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); f.blocks.len()];
        for (b_idx, blk) in f.blocks.iter_mut().enumerate() {
            let mut fresh_young = single_fwd_preds
                .get(&b_idx)
                .and_then(|&p_idx| exit_young.get(p_idx))
                .cloned()
                .unwrap_or_default();
            elim_block_write_barriers(&mut blk.ops, &imm_vals, &stack_blocks, &mut fresh_young);
            let _ = exit_young.get_mut(b_idx).map(|slot| *slot = fresh_young);
        }
    }
    out
}

/// Collects SSA IDs produced by `oml.alloc_stack_block` across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Set of stack-allocated block SSA IDs.
fn collect_stack_block_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut stack_blocks = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name, results, ..
            } = op
                && op_name == "oml.alloc_stack_block"
            {
                stack_blocks.insert(oml_op_at(results, 0).id);
            }
        }
    }
    stack_blocks
}

/// Rewrites eligible `oml.caml_modify` operations to `oml.store_init` inside one basic block, updating `fresh_young`.
///
/// # Arguments
/// * `ops` - Mutable block operation vector.
/// * `imm_vals` - Provably immediate (`LSB == 1`) SSA IDs in the enclosing function.
/// * `stack_blocks` - Stack-allocated block SSA IDs in the enclosing function.
/// * `fresh_young` - Mutable set of block SSA IDs guaranteed to reside in the current nursery epoch.
fn elim_block_write_barriers(
    ops: &mut [OpKind],
    imm_vals: &BTreeSet<u32>,
    stack_blocks: &BTreeSet<u32>,
    fresh_young: &mut BTreeSet<u32>,
) {
    for op in ops {
        let rewrite_args = if let OpKind::Generic {
            op_name,
            operands,
            attrs,
            ..
        } = op
            && op_name == "oml.caml_modify"
        {
            let blk_v = oml_op_at(operands, 1);
            let idx_v = oml_op_at(operands, 2);
            let stored_v = oml_op_at(operands, 3);
            let is_tmc_imm =
                find_attr(attrs, "tmc_init").is_some() && imm_vals.contains(&stored_v.id);
            if fresh_young.contains(&blk_v.id) || stack_blocks.contains(&blk_v.id) || is_tmc_imm {
                Some((blk_v, idx_v, stored_v))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((blk_v, idx_v, stored_v)) = rewrite_args {
            *op = OpKind::Generic {
                op_name: String::from("oml.store_init"),
                operands: vec![blk_v, idx_v, stored_v],
                results: Vec::new(),
                attrs: Vec::new(),
            };
            continue;
        }

        let is_imm_modify = matches!(
            op,
            OpKind::Generic { op_name, operands, .. }
                if op_name == "oml.caml_modify"
                    && imm_vals.contains(&oml_op_at(operands, 3).id)
        );
        if !is_imm_modify && may_trigger_gc_or_safepoint(op) {
            fresh_young.clear();
        }

        if let OpKind::Generic {
            op_name,
            operands,
            results,
            ..
        } = op
            && (matches!(
                op_name.as_str(),
                "oml.alloc_small" | "oml.alloc_closure" | "oml.box_float"
            ) || (matches!(
                op_name.as_str(),
                "oml.infix_offset" | "builtin.unrealized_conversion_cast"
            ) && fresh_young.contains(&oml_op_at(operands, 0).id)))
        {
            fresh_young.insert(oml_op_at(results, 0).id);
        }
    }
}

/// Candidate `oml.alloc_small` site inside a basic block for young-allocation coalescing.
#[derive(Clone, Copy)]
struct YoungAllocSite {
    /// Operation index inside `blk.ops`.
    op_idx: usize,
    /// `!oml.domain_state` operand.
    domain: SsaVal,
    /// Allocated `!oml.value` result SSA value.
    result: SsaVal,
    /// Static payload word count (`wosize`).
    wosize: i64,
    /// Static 8-bit block tag (`0..=255`).
    tag: i64,
}

/// Checks whether an operation between two `oml.alloc_small` sites breaks coalescing safety.
///
/// # Arguments
/// * `op` - Operation inside the basic block.
///
/// # Returns
/// `true` if `op` may observe heap state via GC, switch stacks, call functions, or unwind.
fn breaks_young_coalesce_window(op: &OpKind) -> bool {
    match op {
        OpKind::FuncCall { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => true,
        OpKind::Generic { op_name, .. } => matches!(
            op_name.as_str(),
            "oml.poll_safepoint"
                | "oml.alloc_shr"
                | "oml.alloc_double_array"
                | "oml.box_float"
                | "oml.alloc_closure"
                | "oml.alloc_fiber"
                | "oml.apply_closure"
                | "oml.direct_call"
                | "oml.c_call_gc"
                | "oml.caml_modify"
                | "oml.atomic_store_rel"
                | "oml.atomic_cas_seqcst"
                | "oml.atomic_field_store_rel"
                | "oml.atomic_field_xchg_seqcst"
                | "oml.atomic_field_cas_seqcst"
                | "oml.runstack"
                | "oml.perform_switch"
                | "oml.resume_fiber"
                | "oml.discontinue_fiber"
                | "oml.reperform_unhandled"
                | "oml.raise_value"
                | "oml.push_exn_trap"
                | "oml.pop_exn_trap"
                | "oml.caught_exn"
        ),
    }
}

/// Appends an `arith.constant` `i64` operation to `ops` and returns the minted [`SsaVal`].
///
/// # Arguments
/// * `val` - `i64` constant value.
/// * `next_ssa` - Mutable SSA allocator.
/// * `ops` - Output operation vector.
///
/// # Returns
/// Minted `i64` [`SsaVal`].
fn push_i64_const(val: i64, next_ssa: &mut u32, ops: &mut Vec<OpKind>) -> SsaVal {
    let out = SsaVal {
        id: *next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    *next_ssa = next_ssa.saturating_add(1);
    ops.push(OpKind::Generic {
        op_name: String::from("arith.constant"),
        operands: Vec::new(),
        results: vec![out],
        attrs: vec![(String::from("value"), MlirAttr::I64(val))],
    });
    out
}

/// Coalesces a validated window of `>= 2` adjacent `oml.alloc_small` sites in a basic block.
///
/// # Arguments
/// * `window` - Slice of [`YoungAllocSite`]s (`len >= 2`).
/// * `replacements` - Output map `op_idx -> Vec<OpKind>` replacing coalesced sites.
/// * `next_ssa` - Mutable SSA allocator of the enclosing function.
fn emit_coalesced_window(
    window: &[YoungAllocSite],
    replacements: &mut BTreeMap<usize, Vec<OpKind>>,
    next_ssa: &mut u32,
) {
    let first = window.first().copied().unwrap_or(YoungAllocSite {
        op_idx: 0,
        domain: SENTINEL_OML_VAL,
        result: SENTINEL_OML_VAL,
        wosize: 0,
        tag: 0,
    });
    let mut combined_wosize = first.wosize;
    let mut dense_meta = Vec::with_capacity(window.len().saturating_mul(2));
    dense_meta.extend([first.wosize, first.tag]);
    for sub in window.iter().skip(1) {
        combined_wosize = combined_wosize.saturating_add(1).saturating_add(sub.wosize);
        dense_meta.extend([sub.wosize, sub.tag]);
    }

    let mut head_ops = Vec::new();
    let comb_wo_v = push_i64_const(combined_wosize, next_ssa, &mut head_ops);
    let tag0_v = push_i64_const(first.tag, next_ssa, &mut head_ops);
    let master_hdr = SsaVal {
        id: *next_ssa,
        ty: MlirType::Oml(OmlType::Header),
    };
    *next_ssa = next_ssa.saturating_add(1);
    head_ops.push(OpKind::Generic {
        op_name: String::from("oml.make_header"),
        operands: vec![comb_wo_v, tag0_v],
        results: vec![master_hdr],
        attrs: Vec::new(),
    });
    head_ops.push(OpKind::Generic {
        op_name: String::from("oml.alloc_small"),
        operands: vec![first.domain, master_hdr],
        results: vec![first.result],
        attrs: vec![(
            String::from("coalesced_headers"),
            MlirAttr::DenseI64Array(dense_meta),
        )],
    });

    let mut running_word_off = first.wosize.saturating_add(1);
    for sub in window.iter().skip(1) {
        let mut sub_ops = Vec::new();
        let slot_v = push_i64_const(running_word_off.saturating_sub(1), next_ssa, &mut sub_ops);
        let raw_hdr_v = push_i64_const(
            (sub.wosize << 10) | (sub.tag & 0xFF),
            next_ssa,
            &mut sub_ops,
        );
        let hdr_as_val = SsaVal {
            id: *next_ssa,
            ty: MlirType::Oml(OmlType::Value),
        };
        *next_ssa = next_ssa.saturating_add(1);
        sub_ops.push(OpKind::Generic {
            op_name: String::from("builtin.unrealized_conversion_cast"),
            operands: vec![raw_hdr_v],
            results: vec![hdr_as_val],
            attrs: Vec::new(),
        });
        sub_ops.push(OpKind::Generic {
            op_name: String::from("oml.store_init"),
            operands: vec![first.result, slot_v, hdr_as_val],
            results: Vec::new(),
            attrs: Vec::new(),
        });
        let off_v = push_i64_const(running_word_off, next_ssa, &mut sub_ops);
        sub_ops.push(OpKind::Generic {
            op_name: String::from("oml.infix_offset"),
            operands: vec![first.result, off_v],
            results: vec![sub.result],
            attrs: Vec::new(),
        });
        replacements.insert(sub.op_idx, sub_ops);
        running_word_off = running_word_off
            .saturating_add(sub.wosize)
            .saturating_add(1);
    }
    replacements.insert(first.op_idx, head_ops);
}

/// Collects statically known `(wosize, tag)` pairs for `oml.make_header` results in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Map from `!oml.header` SSA ID to `(wosize, tag)`.
fn collect_static_headers(fn_spec: &FunctionSpec) -> BTreeMap<u32, (i64, i64)> {
    let mut const_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut static_headers: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
                && let Some(res) = results.first()
            {
                if op_name == "arith.constant"
                    && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                {
                    const_i64.insert(res.id, *v);
                } else if op_name == "oml.make_header" {
                    let wo_s = oml_op_at(operands, 0);
                    let tag_s = oml_op_at(operands, 1);
                    if let (Some(&wo), Some(&tag)) =
                        (const_i64.get(&wo_s.id), const_i64.get(&tag_s.id))
                        && (0..=MAX_COALESCED_WOSIZE).contains(&wo)
                        && (0..=250).contains(&tag)
                    {
                        static_headers.insert(res.id, (wo, tag));
                    }
                }
            }
        }
    }
    static_headers
}

/// Runs `oml-coalesce-young-allocs` combining adjacent basic-block `oml.alloc_small` bump checks.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Young-allocation-coalesced [`MlirModuleSpec`].
#[must_use]
pub fn coalesce_young_allocs(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        let static_headers = collect_static_headers(f);
        let mut next_ssa = f.num_ssa_vals;
        for blk in &mut f.blocks {
            let mut windows: Vec<Vec<YoungAllocSite>> = Vec::new();
            let mut cur_win: Vec<YoungAllocSite> = Vec::new();
            let mut cur_words: i64 = 0;

            for (op_idx, op) in blk.ops.iter().enumerate() {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } = op
                    && op_name == "oml.alloc_small"
                    && find_attr(attrs, "coalesced_headers").is_none()
                {
                    let ds = oml_op_at(operands, 0);
                    let hdr_s = oml_op_at(operands, 1);
                    let res = oml_op_at(results, 0);
                    if let Some(&(wo, tag)) = static_headers.get(&hdr_s.id) {
                        let same_domain = cur_win.first().is_none_or(|w0| w0.domain.id == ds.id);
                        let add_words = if cur_win.is_empty() {
                            wo
                        } else {
                            wo.saturating_add(1)
                        };
                        if same_domain
                            && cur_words.saturating_add(add_words) <= MAX_COALESCED_WOSIZE
                        {
                            cur_words = cur_words.saturating_add(add_words);
                            cur_win.push(YoungAllocSite {
                                op_idx,
                                domain: ds,
                                result: res,
                                wosize: wo,
                                tag,
                            });
                            continue;
                        }
                    }
                    if cur_win.len() >= 2 {
                        windows.push(std::mem::take(&mut cur_win));
                    } else {
                        cur_win.clear();
                    }
                    cur_words = 0;
                    continue;
                }
                if breaks_young_coalesce_window(op) {
                    if cur_win.len() >= 2 {
                        windows.push(std::mem::take(&mut cur_win));
                    } else {
                        cur_win.clear();
                    }
                    cur_words = 0;
                }
            }
            if windows.is_empty() {
                continue;
            }
            let mut replacements: BTreeMap<usize, Vec<OpKind>> = BTreeMap::new();
            for win in &windows {
                emit_coalesced_window(win, &mut replacements, &mut next_ssa);
            }
            let old_ops = std::mem::take(&mut blk.ops);
            let mut new_ops = Vec::with_capacity(old_ops.len());
            for (idx, op) in old_ops.into_iter().enumerate() {
                if let Some(rep) = replacements.remove(&idx) {
                    new_ops.extend(rep);
                } else {
                    new_ops.push(op);
                }
            }
            blk.ops = new_ops;
        }
        f.num_ssa_vals = next_ssa;
        prune_dead_oml_headers(f);
    }
    out
}

/// Removes dead `oml.make_header` operations whose `!oml.header` result is no longer referenced.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to clean up in place.
fn prune_dead_oml_headers(fn_spec: &mut FunctionSpec) {
    let mut used = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic { operands, .. } = op {
                for v in operands {
                    used.insert(v.id);
                }
            }
        }
    }
    for blk in &mut fn_spec.blocks {
        blk.ops.retain(|op| match op {
            OpKind::Generic {
                op_name, results, ..
            } if op_name == "oml.make_header" => {
                results.first().is_some_and(|r| used.contains(&r.id))
            }
            OpKind::Generic { .. }
            | OpKind::CfBr { .. }
            | OpKind::CfCondBr { .. }
            | OpKind::CfSwitch { .. }
            | OpKind::FuncCall { .. }
            | OpKind::FuncReturn { .. } => true,
        });
    }
}

/// Collects SSA IDs produced by `oml.alloc_closure` that lower to static read-only globals
/// (zero captured environment values, static `llvm.mlir.addressof` code pointer, and constant arity).
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Set of static `oml.alloc_closure` result SSA IDs.
pub(crate) fn collect_static_closure_result_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut c_syms = BTreeSet::new();
    let mut const_i64 = BTreeSet::new();
    let mut static_cls = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res_id = oml_op_at(results, 0).id;
                match op_name.as_str() {
                    "arith.constant"
                        if matches!(find_attr(attrs, "value"), Some(MlirAttr::I64(_))) =>
                    {
                        const_i64.insert(res_id);
                    }
                    "builtin.unrealized_conversion_cast"
                        if matches!(find_attr(attrs, "sym_name"), Some(MlirAttr::Str(_))) =>
                    {
                        c_syms.insert(res_id);
                    }
                    "oml.alloc_closure" if operands.len() == 4 => {
                        let code_id = oml_op_at(operands, 2).id;
                        let ar_id = oml_op_at(operands, 3).id;
                        if c_syms.contains(&code_id) && const_i64.contains(&ar_id) {
                            static_cls.insert(res_id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    static_cls
}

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
fn generic_op_prevents_gc_leaf(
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
fn collect_direct_callees(fn_spec: &FunctionSpec) -> BTreeSet<String> {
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
fn collect_bounded_leaf_loop_headers(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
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
fn verify_strict_positive_loop_iv(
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
fn is_acyclic_non_tail_safepoint_candidate(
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
fn every_acyclic_path_hits_alloc_safepoint(fn_spec: &FunctionSpec) -> bool {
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
fn is_pure_fast_return_block(blk: &olang_mlir::builder::BlockSpec) -> bool {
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
fn count_incoming_cfg_edges(fn_spec: &FunctionSpec, target_b: u32) -> usize {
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
fn sink_entry_safepoint_past_fast_return(fn_spec: &mut FunctionSpec) {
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
fn collect_value_param_incoming(fn_spec: &FunctionSpec) -> BTreeMap<u32, Vec<u32>> {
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
fn promote_f64_block_params(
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
fn rewrite_promoted_f64_edge_args(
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
fn collect_live_ssa_uses_in_fn(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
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
fn fold_trailing_call_int_retag(ops: &mut Vec<OpKind>) {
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
fn is_poll_safepoint_op(op: &OpKind) -> bool {
    matches!(op, OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint")
}

/// Removes trailing `oml.poll_safepoint` ops immediately preceding a `cf.br` into `ret_blocks`.
///
/// # Arguments
/// * `ops` - Mutable block operation list.
/// * `ret_blocks` - Set of trivial return-forwarding block IDs.
fn strip_poll_safepoints_before_ret_br(ops: &mut Vec<OpKind>, ret_blocks: &BTreeSet<u32>) {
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
fn step_identity_alias(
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
fn block_forwards_param_to_ret(param_id: u32, ops: &[OpKind], ret_blocks: &BTreeSet<u32>) -> bool {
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
fn collect_trivial_ret_blocks(f: &FunctionSpec) -> BTreeSet<u32> {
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
enum SymLenRel {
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
enum IdxUpper {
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
struct LoopInductionGuard {
    /// CFG block indices dominated by the loop's in-bounds branch.
    body_blocks: BTreeSet<u32>,
    /// Canonical root SSA ID of the untagged `i64` induction variable (or `0` when tagged).
    untagged_iv: Option<u32>,
    /// Canonical root SSA ID of the tagged `int63` induction variable (when `oml.untag_int` is used in body).
    tagged_iv: Option<u32>,
    /// Proven inclusive upper bound on the untagged index.
    upper: IdxUpper,
}

/// Static value, length, and induction facts gathered by [`elide_provable_float_array_bounds`].
#[derive(Default)]
struct FloatBoundsFacts {
    /// Identity alias chain (`cast_or_invariant_param -> source_id`).
    aliases: BTreeMap<u32, u32>,
    /// Known `i64` constants (`ssa_id -> i64`).
    const_i64: BTreeMap<u32, i64>,
    /// Known non-negative constant lengths of `oml.alloc_double_array` (`arr_root -> len`).
    arr_const_len: BTreeMap<u32, i64>,
    /// Symbolic element-count SSA ID passed to `oml.alloc_double_array` (`arr_root -> count_root`).
    arr_count_ssa: BTreeMap<u32, u32>,
    /// Symbolic length affine map (`ssa_id -> SymLenRel`).
    sym_len: BTreeMap<u32, SymLenRel>,
    /// Affine block-parameter offsets (`ssa_id -> (param_root, offset)`).
    param_affine: BTreeMap<u32, (u32, i64)>,
    /// `oml.untag_int` operand map (`res_id -> src_root`).
    untag_src: BTreeMap<u32, u32>,
    /// `llvm.icmp` definitions (`res_id -> (pred_code, lhs_root, rhs_root)`).
    icmps: BTreeMap<u32, (i64, u32, u32)>,
}

impl FloatBoundsFacts {
    /// Resolves `id` through acyclic cast and single-source block-argument aliases.
    ///
    /// # Arguments
    /// * `id` - Candidate SSA ID.
    ///
    /// # Returns
    /// Canonical root SSA ID.
    fn root(&self, mut id: u32) -> u32 {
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
    fn is_in_bounds(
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
fn push_incoming_root(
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
fn collect_float_bounds_facts(fn_spec: &FunctionSpec) -> FloatBoundsFacts {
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
fn record_incoming_bounds_roots_from_op(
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
fn record_generic_bounds_fact(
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
fn record_llvm_arith_bounds_fact(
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
fn collect_guarded_loop_body_blocks(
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
fn discover_loop_induction_guards(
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
fn verify_monotonic_loop_iv(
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
fn derive_untagged_upper(facts: &FloatBoundsFacts, rhs_r: u32, is_slt: bool) -> Option<IdxUpper> {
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
fn derive_tagged_upper(facts: &FloatBoundsFacts, rhs_r: u32, is_slt: bool) -> Option<IdxUpper> {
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

/// Runs the complete `--oml-opt` pipeline (`unbox_oml_floats` -> `elim_write_barriers` ->
/// `coalesce_young_allocs` -> `elide_provable_float_array_bounds` -> `prune_leaf_safepoints` ->
/// `sink_tail_returns`).
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Optimized `oml` [`MlirModuleSpec`].
#[must_use]
pub fn optimize_oml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let s0 = unbox_oml_floats(module);
    let s1 = elim_write_barriers(&s0);
    let s1_coal = coalesce_young_allocs(&s1);
    let mut s2 = elim_write_barriers(&s1_coal);
    for f in &mut s2.functions {
        elide_provable_float_array_bounds(f);
    }
    let s3 = prune_leaf_safepoints(&s2);
    sink_tail_returns(&s3)
}

/// Compact showcase `oml` pass pipeline for freestanding `wasm32-unknown-unknown` builds.
///
/// Sinks tail-call return blocks for direct `return_call`/`musttail`/`jmp`/`b` emission.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Optimized `oml` [`MlirModuleSpec`].
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[must_use]
pub(crate) fn optimize_oml_showcase_wasm(module: &MlirModuleSpec) -> MlirModuleSpec {
    sink_tail_returns(module)
}
