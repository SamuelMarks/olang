// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Low-level `oml` GC write-barrier, young-alloc, and leaf-safepoint optimization passes.

/// Tail-return boxing sinking and induction-variable array bounds-check elision (`FloatBoundsFacts`).
mod bounds_elision;
/// GC-leaf call-graph analysis, bounded-loop & fast-return safepoint pruning, and `f64` block-param unboxing.
mod tail_and_safepoints;

use crate::hloml_passes::find_attr;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub use self::bounds_elision::{elide_provable_float_array_bounds, sink_tail_returns};
pub use self::tail_and_safepoints::{compute_gc_leaf_set, prune_leaf_safepoints, unbox_oml_floats};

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
