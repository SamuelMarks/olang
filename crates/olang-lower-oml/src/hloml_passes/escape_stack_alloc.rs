// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! CFG aggregate escape analysis, minor-heap to stack promotion, and first-class module specialization.

use super::{
    coerce_hloml_val, collect_mutated_ssa_ids, find_attr, fold_pack_unpack_and_box_in_fn,
    forward_local_aggregates, hloml_op_at,
};
use crate::sroa_refs::block_idx_usize;
use crate::sroa_refs::remove_unreachable_blocks;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::AllocPlacement;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Escape classification lattice of a `hloml.construct_tuple` or `hloml.construct_adt` allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggregateEscapeState {
    /// Newly discovered tuple or payload-carrying ADT allocation awaiting escape verification.
    Candidate,
    /// Allocation is strictly non-escaping and non-loop-carried (`AllocPlacement::StackFrame`).
    NonEscaping,
    /// Allocation escapes the frame or crosses a loop backedge (`AllocPlacement::MinorHeap`).
    Escaped,
}

impl AggregateEscapeState {
    /// Converts this [`AggregateEscapeState`] into a concrete [`AllocPlacement`] decision.
    ///
    /// # Returns
    /// [`AllocPlacement::StackFrame`] for [`Self::NonEscaping`], or [`AllocPlacement::MinorHeap`] otherwise.
    #[must_use]
    pub const fn to_placement(self) -> AllocPlacement {
        match self {
            Self::NonEscaping => AllocPlacement::StackFrame,
            Self::Candidate | Self::Escaped => AllocPlacement::MinorHeap,
        }
    }
}

/// Three-color DFS visitation marker for CFG cycle and loop-backedge detection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CfgDfsColor {
    /// Block has not yet been visited.
    Unvisited,
    /// Block is currently active on the recursion stack (ancestor).
    OnStack,
    /// Block and all its descendants have finished exploration.
    Finished,
}

/// Collects outgoing successor block indices for a single CFG block.
///
/// # Arguments
/// * `blk` - [`BlockSpec`] whose branch terminators are inspected.
///
/// # Returns
/// Ordered successor block indices.
pub(super) fn block_successors(blk: &BlockSpec) -> Vec<usize> {
    let mut succs = Vec::new();
    for op in &blk.ops {
        match op {
            OpKind::CfBr { dest, .. } => succs.push(block_idx_usize(*dest)),
            OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            } => {
                succs.push(block_idx_usize(*true_dest));
                succs.push(block_idx_usize(*false_dest));
            }
            OpKind::CfSwitch {
                default_dest,
                cases,
                ..
            } => {
                succs.push(block_idx_usize(*default_dest));
                for (_, c_dest, _) in cases {
                    succs.push(block_idx_usize(*c_dest));
                }
            }
            OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
        }
    }
    succs
}

/// Computes all loop backedges `(src_blk_idx, header_blk_idx)` reachable from entry block `0`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Set of `(src_idx, dst_idx)` CFG edges whose target is an active DFS ancestor.
pub(super) fn collect_backedge_block_edges(fn_spec: &FunctionSpec) -> BTreeSet<(usize, usize)> {
    let n = fn_spec.blocks.len();
    let mut backedges = BTreeSet::new();
    if n == 0 {
        return backedges;
    }
    let succ_table: Vec<Vec<usize>> = fn_spec.blocks.iter().map(block_successors).collect();
    let mut colors = vec![CfgDfsColor::Unvisited; n];
    let _ = colors.get_mut(0).map(|c| *c = CfgDfsColor::OnStack);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];

    while let Some((u, cursor)) = stack.pop() {
        let succs = succ_table.get(u).map_or(&[][..], Vec::as_slice);
        if let Some(&v) = succs.get(cursor) {
            stack.push((u, cursor.saturating_add(1)));
            match colors.get(v).copied().unwrap_or(CfgDfsColor::Finished) {
                CfgDfsColor::OnStack => {
                    backedges.insert((u, v));
                }
                CfgDfsColor::Unvisited => {
                    let _ = colors.get_mut(v).map(|c| *c = CfgDfsColor::OnStack);
                    stack.push((v, 0));
                }
                CfgDfsColor::Finished => {}
            }
        } else {
            let _ = colors.get_mut(u).map(|c| *c = CfgDfsColor::Finished);
        }
    }
    backedges
}

/// Checks whether an [`MlirType`] is an unboxed/tagged scalar that cannot carry a block pointer.
///
/// # Arguments
/// * `ty` - Candidate [`MlirType`].
///
/// # Returns
/// `true` when values of type `ty` cannot alias heap or stack aggregate pointers.
pub(super) const fn is_non_pointer_scalar_type(ty: MlirType) -> bool {
    matches!(
        ty,
        MlirType::Hloml(
            HlomlType::Unit | HlomlType::Bool | HlomlType::Char | HlomlType::Int | HlomlType::Float
        ) | MlirType::Builtin(
            BuiltinScalarType::I1
                | BuiltinScalarType::I8
                | BuiltinScalarType::I32
                | BuiltinScalarType::I64
                | BuiltinScalarType::F64
        )
    )
}

/// Records control-flow argument flow or loop-backedge escape edges for a single branch target.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `edge` - `(src_blk_idx, dst_blk_id)` pair.
/// * `args` - Branch operand [`SsaVal`] slice.
/// * `backedges` - Precomputed loop backedge set.
/// * `rev_flow` - Reverse escape propagation graph (`dst_id -> Vec<src_id>`).
/// * `escaped` - Directly escaped SSA ID set.
pub(super) fn record_branch_escape_edges(
    fn_spec: &FunctionSpec,
    edge: (usize, BlockId),
    args: &[SsaVal],
    backedges: &BTreeSet<(usize, usize)>,
    rev_flow: &mut BTreeMap<u32, Vec<u32>>,
    escaped: &mut BTreeSet<u32>,
) {
    let (src_idx, dest_id) = edge;
    let dst_idx = block_idx_usize(dest_id);
    let dst_params: &[SsaVal] = fn_spec
        .blocks
        .get(dst_idx)
        .map_or(&[], |b| b.args.as_slice());
    if backedges.contains(&(src_idx, dst_idx)) {
        for a in args {
            escaped.insert(a.id);
        }
        for p in dst_params {
            escaped.insert(p.id);
        }
    } else {
        for (a, p) in args.iter().zip(dst_params.iter()) {
            rev_flow.entry(p.id).or_default().push(a.id);
        }
    }
}

/// Records escape candidates, flow edges, and direct escape sinks for one `OpKind::Generic` op.
///
/// # Arguments
/// * `op_name` - Generic operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `states` - Candidate aggregate state table.
/// * `rev_flow` - Reverse escape propagation graph.
/// * `escaped` - Directly escaped SSA ID set.
pub(super) fn record_generic_op_escape(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    states: &mut BTreeMap<u32, AggregateEscapeState>,
    rev_flow: &mut BTreeMap<u32, Vec<u32>>,
    escaped: &mut BTreeSet<u32>,
) {
    let res = hloml_op_at(results, 0);
    let is_cand = (op_name == "hloml.construct_tuple" && !operands.is_empty())
        || (op_name == "hloml.construct_adt" && operands.len() >= 2);
    if is_cand {
        states.insert(res.id, AggregateEscapeState::Candidate);
    }
    match op_name {
        "hloml.read_tag" | "hloml.read_exn_tag" | "arith.constant" | "hloml.const_int"
        | "hloml.const_float" | "hloml.const_bool" | "hloml.const_char" | "hloml.const_unit"
        | "hloml.const_string" => {}
        "hloml.project_field" => {
            if !is_non_pointer_scalar_type(res.ty) {
                rev_flow
                    .entry(res.id)
                    .or_default()
                    .push(hloml_op_at(operands, 0).id);
            }
        }
        "hloml.box_val" | "hloml.unbox_val" => {
            rev_flow
                .entry(res.id)
                .or_default()
                .push(hloml_op_at(operands, 0).id);
        }
        "hloml.construct_tuple" | "hloml.stack_construct_tuple" => {
            let entry = rev_flow.entry(res.id).or_default();
            for elem in operands {
                entry.push(elem.id);
            }
        }
        "hloml.construct_adt" | "hloml.stack_construct_adt" => {
            let entry = rev_flow.entry(res.id).or_default();
            for field in operands.iter().skip(1) {
                entry.push(field.id);
            }
        }
        _ => {
            for v in operands {
                escaped.insert(v.id);
            }
        }
    }
}

/// Analyzes `construct_tuple` and `construct_adt` escape behavior across `fn_spec`.
///
/// Marks values flowing into `FuncReturn`, `hloml.mutate_field`, `hloml.raise`, `hloml.perform`,
/// `FuncCall`, `hloml.apply`, `hloml.make_closure`, escaped parent aggregates, or loop backedges
/// as [`AllocPlacement::MinorHeap`], and promotes remaining non-escaping candidates to
/// [`AllocPlacement::StackFrame`].
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Mapping from candidate aggregate result SSA ID to [`AllocPlacement`].
#[must_use]
pub fn analyze_aggregate_escapes(fn_spec: &FunctionSpec) -> BTreeMap<u32, AllocPlacement> {
    let backedges = collect_backedge_block_edges(fn_spec);
    let mut states: BTreeMap<u32, AggregateEscapeState> = BTreeMap::new();
    let mut rev_flow: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut escaped: BTreeSet<u32> = BTreeSet::new();

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        for op in &blk.ops {
            match op {
                OpKind::FuncReturn { operands } | OpKind::FuncCall { args: operands, .. } => {
                    for v in operands {
                        escaped.insert(v.id);
                    }
                }
                OpKind::CfBr { dest, args } => {
                    record_branch_escape_edges(
                        fn_spec,
                        (b_idx, *dest),
                        args,
                        &backedges,
                        &mut rev_flow,
                        &mut escaped,
                    );
                }
                OpKind::CfCondBr {
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                    ..
                } => {
                    record_branch_escape_edges(
                        fn_spec,
                        (b_idx, *true_dest),
                        true_args,
                        &backedges,
                        &mut rev_flow,
                        &mut escaped,
                    );
                    record_branch_escape_edges(
                        fn_spec,
                        (b_idx, *false_dest),
                        false_args,
                        &backedges,
                        &mut rev_flow,
                        &mut escaped,
                    );
                }
                OpKind::CfSwitch {
                    default_dest,
                    default_args,
                    cases,
                    ..
                } => {
                    record_branch_escape_edges(
                        fn_spec,
                        (b_idx, *default_dest),
                        default_args,
                        &backedges,
                        &mut rev_flow,
                        &mut escaped,
                    );
                    for (_, c_dest, c_args) in cases {
                        record_branch_escape_edges(
                            fn_spec,
                            (b_idx, *c_dest),
                            c_args,
                            &backedges,
                            &mut rev_flow,
                            &mut escaped,
                        );
                    }
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    record_generic_op_escape(
                        op_name,
                        operands,
                        results,
                        &mut states,
                        &mut rev_flow,
                        &mut escaped,
                    );
                }
            }
        }
    }

    let mut worklist: Vec<u32> = escaped.iter().copied().collect();
    propagate_escaped_ssa_closure(&rev_flow, &mut worklist, &mut escaped);
    finalize_aggregate_placements(states, &escaped)
}

/// Maps candidate aggregate SSA IDs in `states` to [`AllocPlacement`] using the closed `escaped` set.
///
/// # Arguments
/// * `states` - Candidate aggregate map collected from `fn_spec`.
/// * `escaped` - Closed set of escaped SSA IDs.
///
/// # Returns
/// Final [`AllocPlacement`] map keyed by candidate SSA ID.
pub(super) fn finalize_aggregate_placements(
    states: BTreeMap<u32, AggregateEscapeState>,
    escaped: &BTreeSet<u32>,
) -> BTreeMap<u32, AllocPlacement> {
    states
        .into_keys()
        .map(|cand_id| {
            let st = if escaped.contains(&cand_id) {
                AggregateEscapeState::Escaped
            } else {
                AggregateEscapeState::NonEscaping
            };
            (cand_id, st.to_placement())
        })
        .collect()
}

/// Closes `escaped` backward across `rev_flow` edges so aggregate roots feeding escaped uses mark as escaped.
///
/// # Arguments
/// * `rev_flow` - Reverse SSA dependency adjacency map (`dst -> [srcs]`).
/// * `worklist` - Initialized escape worklist buffer.
/// * `escaped` - Mutable set of escaped SSA IDs.
pub(super) fn propagate_escaped_ssa_closure(
    rev_flow: &BTreeMap<u32, Vec<u32>>,
    worklist: &mut Vec<u32>,
    escaped: &mut BTreeSet<u32>,
) {
    while let Some(cur) = worklist.pop() {
        if let Some(preds) = rev_flow.get(&cur) {
            for &pred in preds {
                if escaped.insert(pred) {
                    worklist.push(pred);
                }
            }
        }
    }
}

/// Runs `--hloml-stack-alloc`: forwards local aggregates and rewrites non-escaping tuples/ADTs
/// to `hloml.stack_construct_tuple` and `hloml.stack_construct_adt`.
///
/// # Arguments
/// * `module_spec` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Stack-promoted [`MlirModuleSpec`].
#[must_use]
pub fn stack_alloc_locals(module_spec: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module_spec.clone();
    for f in &mut out.functions {
        if f.blocks.is_empty() {
            continue;
        }
        remove_unreachable_blocks(f);
        forward_local_aggregates(f);
        let placements = analyze_aggregate_escapes(f);
        for blk in &mut f.blocks {
            for op in &mut blk.ops {
                if let OpKind::Generic {
                    op_name, results, ..
                } = op
                {
                    let res = hloml_op_at(results, 0);
                    if placements.get(&res.id) == Some(&AllocPlacement::StackFrame) {
                        if op_name == "hloml.construct_tuple" {
                            *op_name = String::from("hloml.stack_construct_tuple");
                        } else {
                            *op_name = String::from("hloml.stack_construct_adt");
                        }
                    }
                }
            }
        }
    }
    out
}

/// Clones `callee_spec` into a module-specialized function replacing parameter `mod_param_idx` with `comp_tys`.
///
/// # Arguments
/// * `callee_spec` - Original [`FunctionSpec`] accepting a `!hloml.module` parameter.
/// * `spec_name` - Newly minted specialized symbol name.
/// * `mod_param_idx` - 0-based parameter index of the `!hloml.module` argument.
/// * `comp_tys` - Concrete [`MlirType`]s of the unpacked module components.
///
/// # Returns
/// Specialized and folded [`FunctionSpec`].
pub(super) fn clone_specialized_module_fn(
    callee_spec: &FunctionSpec,
    spec_name: String,
    mod_param_idx: usize,
    comp_tys: &[MlirType],
) -> FunctionSpec {
    let mut spec = callee_spec.clone();
    spec.sym_name = spec_name;
    spec.visibility = SymbolVisibility::Private;

    let mut next_ssa = spec.num_ssa_vals;
    let mut new_arg_types = Vec::new();
    let mut new_entry_args = Vec::new();
    let mut comp_ssas = Vec::with_capacity(comp_tys.len());

    let old_entry_args = spec
        .blocks
        .first()
        .map_or_else(Vec::new, |b| b.args.clone());
    let mut old_mod_ssa: Option<SsaVal> = None;

    for (idx, (&arg_ty, &old_ssa)) in callee_spec
        .arg_types
        .iter()
        .zip(old_entry_args.iter())
        .enumerate()
    {
        if idx == mod_param_idx {
            old_mod_ssa = Some(old_ssa);
            for &cty in comp_tys {
                let c_ssa = SsaVal {
                    id: next_ssa,
                    ty: cty,
                };
                next_ssa = next_ssa.saturating_add(1);
                new_arg_types.push(cty);
                new_entry_args.push(c_ssa);
                comp_ssas.push(c_ssa);
            }
        } else {
            new_arg_types.push(arg_ty);
            new_entry_args.push(old_ssa);
        }
    }

    spec.arg_types = new_arg_types;
    let _ = spec.blocks.first_mut().map(|entry_blk| {
        entry_blk.args = new_entry_args;
        let _ = old_mod_ssa.map(|mod_target| {
            let mut prefix_ops = Vec::new();
            let val_ty = MlirType::Hloml(HlomlType::Val);
            let mut boxed_comps = Vec::with_capacity(comp_ssas.len());
            for c_ssa in comp_ssas {
                boxed_comps.push(coerce_hloml_val(
                    c_ssa,
                    val_ty,
                    &mut next_ssa,
                    &mut prefix_ops,
                ));
            }
            prefix_ops.push(OpKind::Generic {
                op_name: String::from("hloml.pack_module"),
                operands: boxed_comps,
                results: vec![mod_target],
                attrs: Vec::new(),
            });
            prefix_ops.append(&mut entry_blk.ops);
            entry_blk.ops = prefix_ops;
        });
    });
    spec.num_ssa_vals = next_ssa;
    fold_pack_unpack_and_box_in_fn(&mut spec);
    spec
}

/// Collects static `pack_module` component lists and 1-slot functor callees inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// Pair `(packed_module_defs, functor_module_callees)`.
pub(super) fn collect_packed_modules_in_fn(
    fn_spec: &FunctionSpec,
) -> (BTreeMap<u32, Vec<SsaVal>>, BTreeMap<u32, String>) {
    let mutated_ids = collect_mutated_ssa_ids(fn_spec);
    let mut packed_defs: BTreeMap<u32, Vec<SsaVal>> = BTreeMap::new();
    let mut closure_callees: BTreeMap<u32, String> = BTreeMap::new();
    let mut functor_callees: BTreeMap<u32, String> = BTreeMap::new();

    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let op0 = hloml_op_at(operands, 0);
                let res = hloml_op_at(results, 0);
                if op_name == "hloml.pack_module" && !mutated_ids.contains(&res.id) {
                    packed_defs.insert(res.id, operands.clone());
                    if operands.len() == 1
                        && let Some(sym) = closure_callees.get(&op0.id)
                    {
                        functor_callees.insert(res.id, sym.clone());
                    }
                } else if op_name == "hloml.make_closure"
                    && let Some(MlirAttr::SymRef(sym)) = find_attr(attrs, "callee")
                {
                    closure_callees.insert(res.id, sym.clone());
                } else if op_name == "hloml.box_val"
                    && let Some(sym) = closure_callees.get(&op0.id)
                {
                    closure_callees.insert(res.id, sym.clone());
                }
            }
        }
    }
    (packed_defs, functor_callees)
}

/// Rewrites a single `func.call` or `hloml.apply_functor` with a static module argument into a specialized call.
///
/// # Arguments
/// * `op` - Mutable [`OpKind`] statement.
/// * `host_sym` - Enclosing caller function symbol name.
/// * `fn_snapshot` - Module function definition table.
/// * `packed_info` - Pair `(packed_defs, functor_callees)` in `host_sym`.
/// * `specialized_defs` - Output list of newly specialized [`FunctionSpec`]s.
/// * `spec_counter` - Monotonic specialization suffix counter.
pub(super) fn rewrite_module_call_site(
    op: &mut OpKind,
    host_sym: &str,
    fn_snapshot: &BTreeMap<String, FunctionSpec>,
    packed_info: &(BTreeMap<u32, Vec<SsaVal>>, BTreeMap<u32, String>),
    specialized_defs: &mut Vec<FunctionSpec>,
    spec_counter: &mut u32,
) {
    let (packed_defs, functor_callees) = packed_info;
    match op {
        OpKind::FuncCall { callee, args, .. } => {
            let maybe_mod_pos = args.iter().enumerate().find_map(|(idx, a)| {
                (a.ty == MlirType::Hloml(HlomlType::Module) && packed_defs.contains_key(&a.id))
                    .then_some(idx)
            });
            if let Some(mod_idx) = maybe_mod_pos
                && let Some(target_fn) = fn_snapshot.get(callee.as_str())
                && target_fn.sym_name != host_sym
            {
                let mod_arg = hloml_op_at(args, mod_idx);
                let comps = packed_defs.get(&mod_arg.id).cloned().unwrap_or_default();
                let spec_sym = format!("{callee}__modspec_{spec_counter}");
                *spec_counter = spec_counter.saturating_add(1);
                let comp_tys: Vec<MlirType> = comps.iter().map(|c| c.ty).collect();
                specialized_defs.push(clone_specialized_module_fn(
                    target_fn,
                    spec_sym.clone(),
                    mod_idx,
                    &comp_tys,
                ));
                let mut new_args = Vec::new();
                for (i, &a) in args.iter().enumerate() {
                    if i == mod_idx {
                        new_args.extend_from_slice(&comps);
                    } else {
                        new_args.push(a);
                    }
                }
                *callee = spec_sym;
                *args = new_args;
            }
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } if op_name == "hloml.apply_functor" => {
            let fn_m = hloml_op_at(operands, 0);
            let arg_m = hloml_op_at(operands, 1);
            let explicit_callee = find_attr(attrs, "callee").and_then(|a| {
                if let MlirAttr::SymRef(s) = a {
                    Some(s.clone())
                } else {
                    None
                }
            });
            let resolved_callee =
                explicit_callee.or_else(|| functor_callees.get(&fn_m.id).cloned());
            if let Some(fn_sym) = resolved_callee
                && let Some(target_fn) = fn_snapshot.get(&fn_sym)
                && target_fn.arg_types.len() == 1
                && let Some(comps) = packed_defs.get(&arg_m.id)
            {
                let spec_sym = format!("{fn_sym}__funcspec_{spec_counter}");
                *spec_counter = spec_counter.saturating_add(1);
                let comp_tys: Vec<MlirType> = comps.iter().map(|c| c.ty).collect();
                specialized_defs.push(clone_specialized_module_fn(
                    target_fn,
                    spec_sym.clone(),
                    0,
                    &comp_tys,
                ));
                *op = OpKind::FuncCall {
                    callee: spec_sym,
                    args: comps.clone(),
                    results: results.clone(),
                };
            }
        }
        OpKind::Generic { .. }
        | OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => {}
    }
}

/// Iteratively eliminates unreferenced `private` functions when at least one `public` root exists.
///
/// # Arguments
/// * `module` - [`MlirModuleSpec`] to prune in place.
pub(super) fn prune_dead_private_functions(module: &mut MlirModuleSpec) {
    if !module
        .functions
        .iter()
        .any(|f| f.visibility == SymbolVisibility::Public)
    {
        return;
    }
    loop {
        let mut referenced: BTreeSet<String> = BTreeSet::new();
        for f in &module.functions {
            for blk in &f.blocks {
                for op in &blk.ops {
                    match op {
                        OpKind::FuncCall { callee, .. } => {
                            referenced.insert(callee.clone());
                        }
                        OpKind::Generic { attrs, .. } => {
                            for (k, attr) in attrs {
                                if let MlirAttr::SymRef(s) = attr {
                                    referenced.insert(s.clone());
                                } else if let MlirAttr::Str(joined) = attr
                                    && k == "callees"
                                {
                                    for sym in joined.split(',').filter(|s| !s.is_empty()) {
                                        referenced.insert(sym.to_owned());
                                    }
                                }
                            }
                        }
                        OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::CfSwitch { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }
        }
        let before = module.functions.len();
        module.functions.retain(|f| {
            f.visibility == SymbolVisibility::Public || referenced.contains(&f.sym_name)
        });
        if module.functions.len() == before {
            break;
        }
    }
}

/// Runs `hloml-specialize-modules`, folding `pack_module`/`unpack_module` and specializing module calls.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Specialized [`MlirModuleSpec`].
#[must_use]
pub fn specialize_modules(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_pack_unpack_and_box_in_fn(f);
    }

    let fn_snapshot: BTreeMap<String, FunctionSpec> = out
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();

    let mut specialized_defs: Vec<FunctionSpec> = Vec::new();
    let mut spec_counter: u32 = 0;

    for f in &mut out.functions {
        let packed_info = collect_packed_modules_in_fn(f);
        let host_sym = f.sym_name.clone();
        for blk in &mut f.blocks {
            for op in &mut blk.ops {
                rewrite_module_call_site(
                    op,
                    &host_sym,
                    &fn_snapshot,
                    &packed_info,
                    &mut specialized_defs,
                    &mut spec_counter,
                );
            }
        }
        fold_pack_unpack_and_box_in_fn(f);
    }

    let mut combined = specialized_defs;
    combined.append(&mut out.functions);
    out.functions = combined;
    prune_dead_private_functions(&mut out);
    out
}
