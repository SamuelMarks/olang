// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! High-level `hloml` optimization passes (`specialize`, `devirtualize`, `unbox`, `fuse-effects`).

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{
    AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionSpec, HlomlType, MlirAttr,
    MlirModuleSpec, MlirType, OpKind, SsaVal, SymbolVisibility,
};
use olang_types::{AllocPlacement, EffectFusionKind, ocaml_abi::OcamlInt63};

pub use crate::sroa_refs::{RefCellId, RefEscapeState, sroa_local_refs};
use crate::sroa_refs::{
    block_idx_usize, fold_single_predecessor_block_args, remap_block_id, remove_unreachable_blocks,
};

/// Looks up a named [`MlirAttr`] in an operation attribute slice.
///
/// # Arguments
/// * `attrs` - Operation `(name, MlirAttr)` attribute slice.
/// * `key` - Attribute name to search for.
///
/// # Returns
/// Borrowed [`MlirAttr`] if present.
pub(crate) fn find_attr<'a>(attrs: &'a [(String, MlirAttr)], key: &str) -> Option<&'a MlirAttr> {
    attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Fallback sentinel [`SsaVal`] returned when indexing past an empty operand/result slice.
const SENTINEL_HLOML_VAL: SsaVal = SsaVal {
    id: u32::MAX,
    ty: MlirType::Hloml(HlomlType::Val),
};

/// Safe panic-free operand/result lookup returning [`SENTINEL_HLOML_VAL`] if out of bounds.
///
/// # Arguments
/// * `vals` - Operand or result [`SsaVal`] slice.
/// * `idx` - 0-based slot index.
///
/// # Returns
/// [`SsaVal`] at `idx`, or [`SENTINEL_HLOML_VAL`].
#[inline]
pub(crate) fn hloml_op_at(vals: &[SsaVal], idx: usize) -> SsaVal {
    vals.get(idx).copied().unwrap_or(SENTINEL_HLOML_VAL)
}

/// Applies an SSA substitution map (`old_id -> SsaVal`) to a single [`SsaVal`].
///
/// # Arguments
/// * `subst` - Mapping from replaced SSA slot ID to replacement [`SsaVal`].
/// * `val` - Input [`SsaVal`].
///
/// # Returns
/// Transitively resolved [`SsaVal`].
pub(crate) fn resolve_ssa(subst: &BTreeMap<u32, SsaVal>, val: SsaVal) -> SsaVal {
    let mut cur = val;
    while let Some(&next) = subst.get(&cur.id) {
        cur = next;
    }
    cur
}

/// Rewrites all operand references in `op` through `subst`.
///
/// # Arguments
/// * `op` - [`OpKind`] to rewrite in place.
/// * `subst` - Active SSA substitution map.
pub(crate) fn rewrite_op_operands(op: &mut OpKind, subst: &BTreeMap<u32, SsaVal>) {
    match op {
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
            for item in operands {
                *item = resolve_ssa(subst, *item);
            }
        }
        OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
            for item in args {
                *item = resolve_ssa(subst, *item);
            }
        }
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            *cond = resolve_ssa(subst, *cond);
            for item in true_args {
                *item = resolve_ssa(subst, *item);
            }
            for item in false_args {
                *item = resolve_ssa(subst, *item);
            }
        }
        OpKind::CfSwitch {
            flag,
            default_args,
            cases,
            ..
        } => {
            *flag = resolve_ssa(subst, *flag);
            for item in default_args {
                *item = resolve_ssa(subst, *item);
            }
            for (_, _, c_args) in cases {
                for item in c_args {
                    *item = resolve_ssa(subst, *item);
                }
            }
        }
    }
}

/// Emits a type-preserving coercion from `src` to `target_ty` into `out_ops` when types differ.
///
/// # Arguments
/// * `src` - Source [`SsaVal`].
/// * `target_ty` - Desired [`MlirType`].
/// * `next_ssa` - Mutable SSA counter for minting intermediate values.
/// * `out_ops` - Output operation buffer.
///
/// # Returns
/// [`SsaVal`] guaranteed to have type `target_ty`.
fn coerce_hloml_val(
    src: SsaVal,
    target_ty: MlirType,
    next_ssa: &mut u32,
    out_ops: &mut Vec<OpKind>,
) -> SsaVal {
    if src.ty == target_ty {
        return src;
    }
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let boxed = if src.ty == val_ty {
        src
    } else {
        let b = SsaVal {
            id: *next_ssa,
            ty: val_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        out_ops.push(OpKind::Generic {
            op_name: String::from("hloml.box_val"),
            operands: vec![src],
            results: vec![b],
            attrs: Vec::new(),
        });
        b
    };
    if target_ty == val_ty {
        return boxed;
    }
    let unboxed = SsaVal {
        id: *next_ssa,
        ty: target_ty,
    };
    *next_ssa = next_ssa.saturating_add(1);
    out_ops.push(OpKind::Generic {
        op_name: String::from("hloml.unbox_val"),
        operands: vec![boxed],
        results: vec![unboxed],
        attrs: Vec::new(),
    });
    unboxed
}

/// Checks whether a generic `hloml` / `arith` / `llvm` operation is side-effect-free and safe to DCE.
///
/// # Arguments
/// * `op_name` - Full MLIR operation name.
///
/// # Returns
/// `true` if the operation has no observable side effects when all results are unused.
fn is_pure_hloml_op(op_name: &str) -> bool {
    matches!(
        op_name,
        "arith.constant"
            | "hloml.const_unit"
            | "hloml.const_bool"
            | "hloml.const_char"
            | "hloml.const_int"
            | "hloml.const_float"
            | "hloml.const_string"
            | "hloml.box_int32"
            | "hloml.box_int64"
            | "hloml.box_nativeint"
            | "hloml.int_add"
            | "hloml.int_sub"
            | "hloml.int_mul"
            | "hloml.int_neg"
            | "hloml.int_and"
            | "hloml.int_or"
            | "hloml.int_xor"
            | "hloml.int_shl"
            | "hloml.int_lshr"
            | "hloml.int_ashr"
            | "hloml.float_add"
            | "hloml.float_sub"
            | "hloml.float_mul"
            | "hloml.float_div"
            | "hloml.float_neg"
            | "hloml.cmp"
            | "hloml.construct_tuple"
            | "hloml.construct_adt"
            | "hloml.pack_module"
            | "hloml.unpack_module"
            | "hloml.make_closure"
            | "hloml.make_rec_closures"
            | "hloml.box_val"
            | "hloml.unbox_val"
            | "hloml.read_tag"
            | "hloml.read_exn_tag"
            | "hloml.poly_var_hash"
            | "hloml.switch_int"
            | "hloml.effect_new"
            | "llvm.fadd"
            | "llvm.fsub"
            | "llvm.fmul"
            | "llvm.fdiv"
            | "llvm.fneg"
            | "llvm.add"
            | "llvm.sub"
            | "llvm.mul"
    )
}

/// Collects the set of all SSA value IDs referenced as operands across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// [`BTreeSet`] of referenced [`SsaVal::id`] values.
fn collect_used_ssa_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut used_ids = BTreeSet::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
                    for v in operands {
                        used_ids.insert(v.id);
                    }
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    for v in args {
                        used_ids.insert(v.id);
                    }
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    used_ids.insert(cond.id);
                    for v in true_args {
                        used_ids.insert(v.id);
                    }
                    for v in false_args {
                        used_ids.insert(v.id);
                    }
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    used_ids.insert(flag.id);
                    for v in default_args {
                        used_ids.insert(v.id);
                    }
                    for (_, _, c_args) in cases {
                        for v in c_args {
                            used_ids.insert(v.id);
                        }
                    }
                }
            }
        }
    }
    used_ids
}

/// Removes unused side-effect-free operations from `fn_spec` iteratively to a fixed point.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to prune in place.
pub(crate) fn eliminate_dead_pure_ops(fn_spec: &mut FunctionSpec) {
    loop {
        let used_ids = collect_used_ssa_ids(fn_spec);

        let mut removed_any = false;
        for blk in &mut fn_spec.blocks {
            let before = blk.ops.len();
            blk.ops.retain(|op| match op {
                OpKind::Generic {
                    op_name, results, ..
                } if is_pure_hloml_op(op_name) => results.iter().any(|r| used_ids.contains(&r.id)),
                OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncCall { .. }
                | OpKind::FuncReturn { .. } => true,
            });
            if blk.ops.len() != before {
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
}

/// Records reverse dataflow edges from block parameters of `dest` back to incoming `args`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `dest` - Target [`BlockId`].
/// * `args` - Incoming branch operand slice.
/// * `rev_flow` - Reverse alias/containment map (`derived_ssa -> [origin_ssa]`).
fn push_branch_param_flow(
    fn_spec: &FunctionSpec,
    dest: BlockId,
    args: &[SsaVal],
    rev_flow: &mut BTreeMap<u32, Vec<u32>>,
) {
    let empty_args: &[SsaVal] = &[];
    let target_args = fn_spec
        .blocks
        .get(block_idx_usize(dest))
        .map_or(empty_args, |b| b.args.as_slice());
    for (param, arg) in target_args.iter().zip(args) {
        rev_flow.entry(param.id).or_default().push(arg.id);
    }
}

/// Checks whether an SSA value of `ty` can alias a mutable OCaml record or inline-record ADT.
///
/// # Arguments
/// * `ty` - Candidate [`MlirType`].
///
/// # Returns
/// `true` for `!hloml.adt`, `!hloml.record`, and dynamically typed `!hloml.val`.
const fn may_carry_mutable_adt(ty: MlirType) -> bool {
    matches!(
        ty,
        MlirType::Hloml(HlomlType::Adt | HlomlType::Record | HlomlType::Val)
    )
}

/// Records direct mutation/call seeds and reverse alias/containment edges for one generic `hloml` op.
///
/// # Arguments
/// * `op_name` - Operation name string.
/// * `operands` - Operand slice.
/// * `results` - Result slice.
/// * `rev_flow` - Reverse alias/containment map (`derived_ssa -> [origin_ssa]`).
/// * `mutated` - Seed set of directly mutated or call-escaped SSA IDs.
fn record_mutation_op_flow(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    rev_flow: &mut BTreeMap<u32, Vec<u32>>,
    mutated: &mut BTreeSet<u32>,
) {
    let res_id = hloml_op_at(results, 0).id;
    match op_name {
        "hloml.mutate_field" | "hloml.atomic_loc_make" => {
            mutated.insert(hloml_op_at(operands, 0).id);
        }
        "hloml.apply" | "hloml.direct_call" | "hloml.external_call" | "hloml.make_closure" => {
            for v in operands {
                if may_carry_mutable_adt(v.ty) {
                    mutated.insert(v.id);
                }
            }
        }
        "hloml.box_val" | "hloml.unbox_val" | "hloml.project_field" => {
            rev_flow
                .entry(res_id)
                .or_default()
                .push(hloml_op_at(operands, 0).id);
        }
        "hloml.construct_adt"
        | "hloml.stack_construct_adt"
        | "hloml.construct_tuple"
        | "hloml.stack_construct_tuple"
        | "hloml.construct_record" => {
            let entry = rev_flow.entry(res_id).or_default();
            for v in operands {
                entry.push(v.id);
            }
        }
        _ => {}
    }
}

/// Collects SSA value IDs whose fields may be mutated in-place (directly, via `box_val`/`unbox_val`
/// casts, projected sub-aggregates, CFG block parameters, or opaque calls) inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// [`BTreeSet`] of potentially mutated aggregate SSA IDs.
fn collect_mutated_ssa_ids(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut mutated = BTreeSet::new();
    let mut rev_flow: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { args, .. } => {
                    for v in args {
                        if may_carry_mutable_adt(v.ty) {
                            mutated.insert(v.id);
                        }
                    }
                }
                OpKind::CfBr { dest, args } => {
                    push_branch_param_flow(fn_spec, *dest, args, &mut rev_flow);
                }
                OpKind::CfCondBr {
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                    ..
                } => {
                    push_branch_param_flow(fn_spec, *true_dest, true_args, &mut rev_flow);
                    push_branch_param_flow(fn_spec, *false_dest, false_args, &mut rev_flow);
                }
                OpKind::CfSwitch {
                    default_dest,
                    default_args,
                    cases,
                    ..
                } => {
                    push_branch_param_flow(fn_spec, *default_dest, default_args, &mut rev_flow);
                    for (_, c_dest, c_args) in cases {
                        push_branch_param_flow(fn_spec, *c_dest, c_args, &mut rev_flow);
                    }
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    record_mutation_op_flow(
                        op_name,
                        operands,
                        results,
                        &mut rev_flow,
                        &mut mutated,
                    );
                }
                OpKind::FuncReturn { .. } => {}
            }
        }
    }
    let mut worklist: Vec<u32> = mutated.iter().copied().collect();
    while let Some(cur) = worklist.pop() {
        if let Some(preds) = rev_flow.get(&cur) {
            for &pred in preds {
                if mutated.insert(pred) {
                    worklist.push(pred);
                }
            }
        }
    }
    mutated
}

/// Homogenizes a variadic operand slice to `!hloml.val` when operand types are mixed.
///
/// # Arguments
/// * `vals` - Candidate variadic operand slice.
/// * `next_ssa` - Mutable SSA counter for minting `hloml.box_val` results.
/// * `out_ops` - Output operation buffer receiving any needed `hloml.box_val` ops.
///
/// # Returns
/// `Vec<SsaVal>` whose elements all share an identical [`MlirType`].
fn homogenize_variadic_vals(
    vals: &[SsaVal],
    next_ssa: &mut u32,
    out_ops: &mut Vec<OpKind>,
) -> Vec<SsaVal> {
    let first_ty = hloml_op_at(vals, 0).ty;
    if vals.len() <= 1 || vals.iter().all(|v| v.ty == first_ty) {
        return vals.to_vec();
    }
    vals.iter()
        .map(|&v| coerce_hloml_val(v, MlirType::Hloml(HlomlType::Val), next_ssa, out_ops))
        .collect()
}

/// Pre-scans immutable `arith.constant`, `hloml.const_int`, `hloml.box_val`, and `hloml.pack_module` defs.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
/// * `mutated_ids` - Set of SSA IDs mutated via `hloml.mutate_field`.
///
/// # Returns
/// Tuple `(raw_i64_consts, hloml_int_consts, boxed_origins, packed_modules)`.
type ImmutableFnDefs = (
    BTreeMap<u32, i64>,
    BTreeMap<u32, i64>,
    BTreeMap<u32, SsaVal>,
    BTreeMap<u32, Vec<SsaVal>>,
);

/// Collects block-order-independent constant, box, and module definitions across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
/// * `mutated_ids` - Mutated SSA IDs to exclude.
///
/// # Returns
/// Populated [`ImmutableFnDefs`] maps.
fn prescan_immutable_fn_defs(
    fn_spec: &FunctionSpec,
    mutated_ids: &BTreeSet<u32>,
) -> ImmutableFnDefs {
    let mut raw_i64_consts = BTreeMap::new();
    let mut hloml_int_consts = BTreeMap::new();
    let mut boxed_origins = BTreeMap::new();
    let mut packed_modules = BTreeMap::new();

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
                if op_name == "arith.constant"
                    && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                {
                    raw_i64_consts.insert(res.id, *v);
                } else if op_name == "hloml.box_val" && op0.ty != res.ty {
                    boxed_origins.insert(res.id, op0);
                } else if op_name == "hloml.pack_module" && !mutated_ids.contains(&res.id) {
                    packed_modules.insert(res.id, operands.clone());
                }
            }
        }
    }
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "hloml.const_int"
                && let Some(&v) = raw_i64_consts.get(&hloml_op_at(operands, 0).id)
            {
                hloml_int_consts.insert(hloml_op_at(results, 0).id, v);
            }
        }
    }
    (
        raw_i64_consts,
        hloml_int_consts,
        boxed_origins,
        packed_modules,
    )
}

/// Folds `hloml.box_val` -> `hloml.unbox_val` and `hloml.pack_module` -> `hloml.unpack_module` inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to fold in place.
fn fold_pack_unpack_and_box_in_fn(fn_spec: &mut FunctionSpec) {
    let mutated_ids = collect_mutated_ssa_ids(fn_spec);
    let (mut raw_i64_consts, mut hloml_int_consts, mut boxed_origins, mut packed_modules) =
        prescan_immutable_fn_defs(fn_spec, &mutated_ids);
    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = fn_spec.num_ssa_vals;

    for blk in &mut fn_spec.blocks {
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
                let op0 = hloml_op_at(operands, 0);
                let op1 = hloml_op_at(operands, 1);
                let res = hloml_op_at(results, 0);
                if op_name == "arith.constant"
                    && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                {
                    raw_i64_consts.insert(res.id, *v);
                } else if op_name == "hloml.const_int"
                    && let Some(&v) = raw_i64_consts.get(&op0.id)
                {
                    hloml_int_consts.insert(res.id, v);
                } else if op_name == "hloml.box_val" {
                    if op0.ty == res.ty {
                        subst.insert(res.id, op0);
                        continue;
                    }
                    boxed_origins.insert(res.id, op0);
                } else if op_name == "hloml.unbox_val" {
                    if op0.ty == res.ty {
                        subst.insert(res.id, op0);
                        continue;
                    }
                    if let Some(&orig) = boxed_origins.get(&op0.id)
                        && orig.ty == res.ty
                    {
                        subst.insert(res.id, orig);
                        continue;
                    }
                } else if op_name == "hloml.pack_module" && !mutated_ids.contains(&res.id) {
                    packed_modules.insert(res.id, operands.clone());
                } else if op_name == "hloml.unpack_module"
                    && let Some(comps) = packed_modules.get(&op0.id)
                    && let Some(&slot_idx) = hloml_int_consts.get(&op1.id)
                    && let Ok(u_idx) = usize::try_from(slot_idx)
                    && let Some(&comp) = comps.get(u_idx)
                {
                    let resolved_comp = boxed_origins.get(&comp.id).copied().unwrap_or(comp);
                    let coerced =
                        coerce_hloml_val(resolved_comp, res.ty, &mut next_ssa, &mut new_ops);
                    subst.insert(res.id, coerced);
                    continue;
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    fn_spec.num_ssa_vals = next_ssa;
    eliminate_dead_pure_ops(fn_spec);
}

/// Immutable tuple and ADT construction tables (`(tuple_defs, adt_defs)`).
type LocalAggregateDefs = (
    BTreeMap<u32, Vec<SsaVal>>,
    BTreeMap<u32, (SsaVal, Vec<SsaVal>)>,
);

/// Collects immutable local tuple and ADT construction definitions across `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
/// * `mutated_ids` - Set of SSA IDs mutated via `hloml.mutate_field`.
///
/// # Returns
/// Pair `(tuple_defs, adt_defs)`.
fn collect_local_aggregate_defs(
    fn_spec: &FunctionSpec,
    mutated_ids: &BTreeSet<u32>,
) -> LocalAggregateDefs {
    let mut tuple_defs = BTreeMap::new();
    let mut adt_defs = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
            {
                let res = hloml_op_at(results, 0);
                if op_name == "hloml.construct_tuple" || op_name == "hloml.stack_construct_tuple" {
                    tuple_defs.insert(res.id, operands.clone());
                } else if (op_name == "hloml.construct_adt"
                    || op_name == "hloml.stack_construct_adt")
                    && !mutated_ids.contains(&res.id)
                {
                    let tag_v = hloml_op_at(operands, 0);
                    let payload = operands.get(1..).map_or_else(Vec::new, <[SsaVal]>::to_vec);
                    adt_defs.insert(res.id, (tag_v, payload));
                }
            }
        }
    }
    (tuple_defs, adt_defs)
}

/// Forwards constant-indexed `hloml.project_field` and `hloml.read_tag` across local tuples and ADTs.
///
/// Folds `project_field(construct_tuple(v0, ...), const_i)` -> `v_i`,
/// `project_field(construct_adt(tag, v0, ...), const_i)` -> `v_i`, and
/// `read_tag(construct_adt(const_tag, ...))` -> `const_tag` across basic blocks,
/// followed by `box_val`/`unbox_val` cleanup and dead-aggregate elimination.
///
/// # Arguments
/// * `fn_spec` - Mutable [`FunctionSpec`] to optimize in place.
pub fn forward_local_aggregates(fn_spec: &mut FunctionSpec) {
    fold_pack_unpack_and_box_in_fn(fn_spec);
    let mutated_ids = collect_mutated_ssa_ids(fn_spec);
    let (_, hloml_int_consts, boxed_origins, _) = prescan_immutable_fn_defs(fn_spec, &mutated_ids);
    let (tuple_defs, adt_defs) = collect_local_aggregate_defs(fn_spec, &mutated_ids);

    let mut subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    let mut next_ssa = fn_spec.num_ssa_vals;
    for blk in &mut fn_spec.blocks {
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
                let agg_raw = hloml_op_at(operands, 0);
                let agg = boxed_origins.get(&agg_raw.id).copied().unwrap_or(agg_raw);
                let res = hloml_op_at(results, 0);
                if op_name == "hloml.project_field"
                    && let Some(&idx_i64) = hloml_int_consts.get(&hloml_op_at(operands, 1).id)
                    && let Ok(u_idx) = usize::try_from(idx_i64)
                {
                    let forwarded_elem = tuple_defs
                        .get(&agg.id)
                        .and_then(|elems| elems.get(u_idx).copied())
                        .or_else(|| {
                            adt_defs
                                .get(&agg.id)
                                .and_then(|(_, fields)| fields.get(u_idx).copied())
                        });
                    if let Some(elem) = forwarded_elem {
                        let unwrapped = boxed_origins.get(&elem.id).copied().unwrap_or(elem);
                        let coerced =
                            coerce_hloml_val(unwrapped, res.ty, &mut next_ssa, &mut new_ops);
                        subst.insert(res.id, coerced);
                        continue;
                    }
                } else if op_name == "hloml.read_tag"
                    && let Some((tag_ssa, fields)) = adt_defs.get(&agg.id)
                    && let Some(&const_tag) = hloml_int_consts.get(&tag_ssa.id)
                {
                    let disc_tag = if fields.is_empty() {
                        const_tag
                    } else {
                        const_tag.saturating_add(4096)
                    };
                    let raw_c = SsaVal {
                        id: next_ssa,
                        ty: MlirType::Builtin(BuiltinScalarType::I64),
                    };
                    next_ssa = next_ssa.saturating_add(1);
                    new_ops.push(OpKind::Generic {
                        op_name: String::from("arith.constant"),
                        operands: Vec::new(),
                        results: vec![raw_c],
                        attrs: vec![(String::from("value"), MlirAttr::I64(disc_tag))],
                    });
                    let tag_int = SsaVal {
                        id: next_ssa,
                        ty: MlirType::Hloml(HlomlType::Int),
                    };
                    next_ssa = next_ssa.saturating_add(1);
                    new_ops.push(OpKind::Generic {
                        op_name: String::from("hloml.const_int"),
                        operands: vec![raw_c],
                        results: vec![tag_int],
                        attrs: Vec::new(),
                    });
                    let coerced = coerce_hloml_val(tag_int, res.ty, &mut next_ssa, &mut new_ops);
                    subst.insert(res.id, coerced);
                    continue;
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    fn_spec.num_ssa_vals = next_ssa;
    fold_pack_unpack_and_box_in_fn(fn_spec);
}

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
enum CfgDfsColor {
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
fn block_successors(blk: &BlockSpec) -> Vec<usize> {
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
fn collect_backedge_block_edges(fn_spec: &FunctionSpec) -> BTreeSet<(usize, usize)> {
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
const fn is_non_pointer_scalar_type(ty: MlirType) -> bool {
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
fn record_branch_escape_edges(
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
fn record_generic_op_escape(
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
fn finalize_aggregate_placements(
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
fn propagate_escaped_ssa_closure(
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
fn clone_specialized_module_fn(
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
fn collect_packed_modules_in_fn(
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
fn rewrite_module_call_site(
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
fn prune_dead_private_functions(module: &mut MlirModuleSpec) {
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

/// Static descriptor of a known `hloml.make_closure` or `hloml.make_rec_closures` value.
#[derive(Clone)]
struct KnownClosure {
    /// Target `func.func` symbol name.
    callee: String,
    /// Captured environment operands prepended before call arguments.
    prefix_args: Vec<SsaVal>,
    /// Explicit arity attribute when present on `make_closure`.
    explicit_arity: Option<usize>,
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
fn try_devirtualize_known_apply(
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
fn record_known_closure_def(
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
struct AggregateClosureState {
    /// Set of array SSA IDs mutated via `hloml.array_set` anywhere in the function.
    mutated_arrays: BTreeSet<u32>,
    /// Raw `i64` constant map (`arith.constant`).
    raw_i64_consts: BTreeMap<u32, i64>,
    /// `!hloml.int` constant map (`hloml.const_int`).
    hloml_int_consts: BTreeMap<u32, i64>,
    /// Tuple or immutable array elements (`agg_id -> element SsaVals`).
    aggregates: BTreeMap<u32, Vec<SsaVal>>,
}

impl AggregateClosureState {
    /// Scans `f` for `hloml.array_set` mutations and initializes an empty [`AggregateClosureState`].
    ///
    /// # Arguments
    /// * `f` - Enclosing [`FunctionSpec`].
    ///
    /// # Returns
    /// Initialized [`AggregateClosureState`].
    fn for_function(f: &FunctionSpec) -> Self {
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
    fn observe_op(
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
fn devirtualize_closures_round(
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
fn prune_dead_partial_applies(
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
fn count_ssa_uses(fn_spec: &FunctionSpec) -> BTreeMap<u32, usize> {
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
fn collapse_trivial_jump_chains(fn_spec: &mut FunctionSpec) {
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

/// Counts total operations across all basic blocks of `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to measure.
///
/// # Returns
/// Total operation count.
fn total_ops_in_fn(fn_spec: &FunctionSpec) -> usize {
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
fn build_module_call_graph(functions: &[FunctionSpec]) -> BTreeMap<String, BTreeSet<String>> {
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
fn call_graph_reaches(graph: &BTreeMap<String, BTreeSet<String>>, start: &str, goal: &str) -> bool {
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
fn preallocate_cloned_ssa_map(src_fn: &FunctionSpec, next_ssa: &mut u32) -> BTreeMap<u32, SsaVal> {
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
fn split_block_ops_around_index(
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
fn clone_mapped_non_return_op<'a>(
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
fn shift_block_targets_after(ops: &mut [OpKind], split_blk: u32, delta: u32) {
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
fn clone_and_inline_call_site(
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
enum InlineSiteFilter<'a> {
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
fn is_inlineable_helper_shape(callee_fn: &FunctionSpec, max_ops: usize) -> bool {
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
fn fn_contains_generic_op(callee_fn: &FunctionSpec, target_op: &str) -> bool {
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
fn collect_env_capturing_closure_callees(functions: &[FunctionSpec]) -> BTreeSet<String> {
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
type ChosenInlineSite = ((usize, usize), Vec<SsaVal>, Vec<SsaVal>, FunctionSpec);

/// Runs cost-bounded (`<= 28` ops) non-recursive intra-unit `FuncCall` inlining under `filter`.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to transform in place.
/// * `filter` - [`InlineSiteFilter`] controlling module-specialization and closure-capture preservation.
fn inline_intra_unit_calls_filtered(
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
/// Scheduled before `specialize_modules` and `devirtualize_closures` in [`optimize_hloml`] so
/// first-class module helpers such as `apply_first_class packed_mod n1 i` expose `pack_module` /
/// `unpack_module` pairs and specialize to pure register arithmetic.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to inline in place.
pub fn inline_small_intra_unit_calls(module_spec: &mut MlirModuleSpec) {
    inline_intra_unit_calls_filtered(module_spec, InlineSiteFilter::PreSpecialize);
}

/// Temporary marker callee symbol used by [`peel_small_self_recursive_functions`].
const PEEL_SELF_MARKER: &str = "__olang_peel_self__";

/// Unrolls one level of non-tail self-recursive `FuncCall`s inside small (`<= 28` ops, exactly `2`
/// non-tail self-calls) acyclic divide-and-conquer functions (`build_tree`, `checksum_tree`, etc.).
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to transform in place.
fn peel_small_self_recursive_functions(module_spec: &mut MlirModuleSpec) {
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
enum BoundArgPlan {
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
fn emit_bound_arg_from_plan(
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
fn build_bound_arg_plans(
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
fn synthesize_specialized_partial_fn(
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
fn optimize_synthesized_partial_helpers(module: &mut MlirModuleSpec) {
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
type GenericOpView<'a> = (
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
fn match_partial_combinator_site(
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
fn alloc_unique_partial_sym(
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
struct PartialCombinatorState {
    /// Defined single-result functions keyed by symbol name.
    fn_map: BTreeMap<String, FunctionSpec>,
    /// Function `(arg_types, ret_types)` signatures keyed by symbol name.
    fn_sigs: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>,
    /// Newly synthesized `@*__partial_<N>` helper functions.
    synthesized: Vec<FunctionSpec>,
    /// Monotonic counter generating unique helper suffixes.
    partial_counter: usize,
}

/// Rewrites partial-combinator sites within a single [`FunctionSpec`].
///
/// # Arguments
/// * `f` - Mutable [`FunctionSpec`] being specialized.
/// * `call_graph` - Module-wide function call graph.
/// * `state` - Mutable [`PartialCombinatorState`].
fn specialize_partial_combinators_in_fn(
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
fn specialize_partial_combinators(module: &mut MlirModuleSpec) {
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

/// Strongly typed 63-bit OCaml integer binary operation kind for [`fold_int63_binop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Int63BinOp {
    /// 63-bit wrapping addition (`hloml.int_add`).
    Add,
    /// 63-bit wrapping subtraction (`hloml.int_sub`).
    Sub,
    /// 63-bit wrapping multiplication (`hloml.int_mul`).
    Mul,
    /// 63-bit signed truncating division (`hloml.int_div`).
    Div,
    /// 63-bit signed remainder (`hloml.int_rem`).
    Rem,
    /// 63-bit bitwise AND (`hloml.int_and`).
    And,
    /// 63-bit bitwise OR (`hloml.int_or`).
    Or,
    /// 63-bit bitwise XOR (`hloml.int_xor`).
    Xor,
    /// 63-bit logical left shift (`hloml.int_shl`).
    Shl,
    /// 63-bit logical right shift (`hloml.int_lshr`).
    Lshr,
    /// 63-bit arithmetic right shift (`hloml.int_ashr`).
    Ashr,
}

impl Int63BinOp {
    /// Parses an `hloml.int_*` operation name into [`Int63BinOp`].
    ///
    /// # Arguments
    /// * `op_name` - Candidate MLIR operation name.
    ///
    /// # Returns
    /// Matching [`Int63BinOp`], or `None` if `op_name` is not a binary 63-bit integer op.
    fn from_op_name(op_name: &str) -> Option<Self> {
        match op_name {
            "hloml.int_add" => Some(Self::Add),
            "hloml.int_sub" => Some(Self::Sub),
            "hloml.int_mul" => Some(Self::Mul),
            "hloml.int_div" => Some(Self::Div),
            "hloml.int_rem" => Some(Self::Rem),
            "hloml.int_and" => Some(Self::And),
            "hloml.int_or" => Some(Self::Or),
            "hloml.int_xor" => Some(Self::Xor),
            "hloml.int_shl" => Some(Self::Shl),
            "hloml.int_lshr" => Some(Self::Lshr),
            "hloml.int_ashr" => Some(Self::Ashr),
            _ => None,
        }
    }
}

/// Evaluates a pure binary 63-bit two's-complement [`OcamlInt63`] arithmetic operation when safe to fold.
///
/// Division and remainder by `0` return `None` so runtime `Division_by_zero` semantics are preserved.
///
/// # Arguments
/// * `binop` - [`Int63BinOp`] binary operation kind.
/// * `lhs` - Left [`OcamlInt63`] constant.
/// * `rhs` - Right [`OcamlInt63`] constant.
///
/// # Returns
/// Folded [`OcamlInt63`] if constant-foldable.
fn fold_int63_binop(binop: Int63BinOp, lhs: OcamlInt63, rhs: OcamlInt63) -> Option<OcamlInt63> {
    let a = lhs.raw();
    let b = rhs.raw();
    match binop {
        Int63BinOp::Add => Some(OcamlInt63::from_wrapping_i64(a.wrapping_add(b))),
        Int63BinOp::Sub => Some(OcamlInt63::from_wrapping_i64(a.wrapping_sub(b))),
        Int63BinOp::Mul => Some(OcamlInt63::from_wrapping_i64(a.wrapping_mul(b))),
        Int63BinOp::Div => a.checked_div(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::Rem => a.checked_rem(b).map(OcamlInt63::from_wrapping_i64),
        Int63BinOp::And => Some(OcamlInt63::from_wrapping_i64(a & b)),
        Int63BinOp::Or => Some(OcamlInt63::from_wrapping_i64(a | b)),
        Int63BinOp::Xor => Some(OcamlInt63::from_wrapping_i64(a ^ b)),
        Int63BinOp::Shl => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shl(sh)))
        }
        Int63BinOp::Lshr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            let mask63 = u64::MAX >> 1;
            let unsigned63 = u64::from_ne_bytes(a.to_ne_bytes()) & mask63;
            let shifted = unsigned63.wrapping_shr(sh);
            Some(OcamlInt63::from_wrapping_i64(i64::from_ne_bytes(
                shifted.to_ne_bytes(),
            )))
        }
        Int63BinOp::Ashr => {
            let sh = u32::try_from(b & 63).unwrap_or(0);
            Some(OcamlInt63::from_wrapping_i64(a.wrapping_shr(sh)))
        }
    }
}

/// Evaluates a constant `hloml.cmp` predicate on two [`OcamlInt63`] constants.
///
/// # Arguments
/// * `pred` - Predicate string (`"eq"`, `"ne"`, `"lt"`, `"le"`, `"gt"`, `"ge"`, `"phys_eq"`, `"phys_ne"`).
/// * `lhs` - Left [`OcamlInt63`].
/// * `rhs` - Right [`OcamlInt63`].
///
/// # Returns
/// Optional [`AttrFlag`] comparison outcome.
fn fold_int63_cmp(pred: &str, lhs: OcamlInt63, rhs: OcamlInt63) -> Option<AttrFlag> {
    let a = lhs.raw();
    let b = rhs.raw();
    let res = match pred {
        "eq" | "phys_eq" => a == b,
        "ne" | "phys_ne" => a != b,
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        "ge" => a >= b,
        _ => return None,
    };
    Some(if res {
        AttrFlag::Enabled
    } else {
        AttrFlag::Disabled
    })
}

/// Maps a boxed scalar `hloml` block argument type to its `(raw_scalar_ty, rebox_op_name)`.
///
/// # Arguments
/// * `ty` - Block parameter [`MlirType`].
///
/// # Returns
/// Optional `(raw_scalar_ty, box_op_name)` pair.
const fn classify_boxable_block_arg(ty: MlirType) -> Option<(MlirType, &'static str)> {
    match ty {
        MlirType::Hloml(HlomlType::Float) => Some((
            MlirType::Builtin(BuiltinScalarType::F64),
            "hloml.const_float",
        )),
        MlirType::Hloml(HlomlType::Int32) => {
            Some((MlirType::Builtin(BuiltinScalarType::I32), "hloml.box_int32"))
        }
        MlirType::Hloml(HlomlType::Int64) => {
            Some((MlirType::Builtin(BuiltinScalarType::I64), "hloml.box_int64"))
        }
        MlirType::Hloml(HlomlType::Nativeint) => Some((
            MlirType::Builtin(BuiltinScalarType::I64),
            "hloml.box_nativeint",
        )),
        MlirType::Hloml(_) | MlirType::Oml(_) | MlirType::Builtin(_) => None,
    }
}

/// Checks whether every incoming branch to `(b_idx, a_idx)` supplies a value in `raw_scalar_of`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `b_idx` - Target block index.
/// * `a_idx` - Target block parameter index.
/// * `raw_scalar_of` - Known `boxed_id -> raw_ssa` mapping.
///
/// # Returns
/// `true` if all incoming edges to `(b_idx, a_idx)` have known raw scalar origins.
fn all_predecessors_have_raw_scalar(
    fn_spec: &FunctionSpec,
    b_idx: usize,
    a_idx: usize,
    raw_scalar_of: &BTreeMap<u32, SsaVal>,
) -> bool {
    fn_spec.blocks.iter().all(|pred| {
        pred.ops.iter().all(|op| match op {
            OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => args
                .get(a_idx)
                .is_some_and(|v| raw_scalar_of.contains_key(&v.id)),
            OpKind::CfCondBr {
                true_dest,
                true_args,
                false_dest,
                false_args,
                ..
            } => {
                let t_ok = usize::try_from(true_dest.raw()) != Ok(b_idx)
                    || true_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                let f_ok = usize::try_from(false_dest.raw()) != Ok(b_idx)
                    || false_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                t_ok && f_ok
            }
            OpKind::CfSwitch {
                default_dest,
                default_args,
                cases,
                ..
            } => {
                let d_ok = usize::try_from(default_dest.raw()) != Ok(b_idx)
                    || default_args
                        .get(a_idx)
                        .is_some_and(|v| raw_scalar_of.contains_key(&v.id));
                d_ok && cases.iter().all(|(_, c_dest, c_args)| {
                    usize::try_from(c_dest.raw()) != Ok(b_idx)
                        || c_args
                            .get(a_idx)
                            .is_some_and(|v| raw_scalar_of.contains_key(&v.id))
                })
            }
            OpKind::Generic { .. }
            | OpKind::CfBr { .. }
            | OpKind::FuncCall { .. }
            | OpKind::FuncReturn { .. } => true,
        })
    })
}

/// Scans `fn_spec` for boxed scalar operations (`const_float`, `box_int*`) and maps `boxed_id -> raw_ssa`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to scan.
///
/// # Returns
/// Initial `boxed_id -> raw_ssa` map.
fn collect_initial_raw_scalars(fn_spec: &FunctionSpec) -> BTreeMap<u32, SsaVal> {
    let mut raw_scalar_of: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && matches!(
                    op_name.as_str(),
                    "hloml.const_float"
                        | "hloml.box_int32"
                        | "hloml.box_int64"
                        | "hloml.box_nativeint"
                )
            {
                let raw_v = hloml_op_at(operands, 0);
                let boxed_v = hloml_op_at(results, 0);
                raw_scalar_of.insert(boxed_v.id, raw_v);
            }
        }
    }
    raw_scalar_of
}

/// Unboxes loop-carried `!hloml.float`, `!hloml.int32`, `!hloml.int64`, and `!hloml.nativeint` block parameters.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] whose non-entry CFG loop block arguments are inspected and unboxed.
fn unbox_loop_carried_scalars(fn_spec: &mut FunctionSpec) {
    let mut raw_scalar_of = collect_initial_raw_scalars(fn_spec);
    let mut next_ssa = fn_spec.num_ssa_vals;
    let num_blocks = fn_spec.blocks.len();

    for b_idx in 1..num_blocks {
        let candidates: Vec<(usize, SsaVal, MlirType, &'static str)> =
            fn_spec.blocks.get(b_idx).map_or_else(Vec::new, |blk| {
                blk.args
                    .iter()
                    .enumerate()
                    .filter_map(|(a_idx, &arg)| {
                        let (rty, bop) = classify_boxable_block_arg(arg.ty)?;
                        Some((a_idx, arg, rty, bop))
                    })
                    .collect()
            });

        for (a_idx, old_arg, raw_ty, box_op) in candidates {
            if !all_predecessors_have_raw_scalar(fn_spec, b_idx, a_idx, &raw_scalar_of) {
                continue;
            }
            let new_raw_arg = SsaVal {
                id: next_ssa,
                ty: raw_ty,
            };
            next_ssa = next_ssa.saturating_add(1);
            raw_scalar_of.insert(old_arg.id, new_raw_arg);

            for pred in &mut fn_spec.blocks {
                for op in &mut pred.ops {
                    match op {
                        OpKind::CfBr { dest, args } if usize::try_from(dest.raw()) == Ok(b_idx) => {
                            let _ = args.get_mut(a_idx).map(|slot| {
                                *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                            });
                        }
                        OpKind::CfCondBr {
                            true_dest,
                            true_args,
                            false_dest,
                            false_args,
                            ..
                        } => {
                            if usize::try_from(true_dest.raw()) == Ok(b_idx) {
                                let _ = true_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                            if usize::try_from(false_dest.raw()) == Ok(b_idx) {
                                let _ = false_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                        }
                        OpKind::CfSwitch {
                            default_dest,
                            default_args,
                            cases,
                            ..
                        } => {
                            if usize::try_from(default_dest.raw()) == Ok(b_idx) {
                                let _ = default_args.get_mut(a_idx).map(|slot| {
                                    *slot = raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                });
                            }
                            for (_, c_dest, c_args) in cases {
                                if usize::try_from(c_dest.raw()) == Ok(b_idx) {
                                    let _ = c_args.get_mut(a_idx).map(|slot| {
                                        *slot =
                                            raw_scalar_of.get(&slot.id).copied().unwrap_or(*slot);
                                    });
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

            let _ = fn_spec.blocks.get_mut(b_idx).map(|target_blk| {
                let _ = target_blk
                    .args
                    .get_mut(a_idx)
                    .map(|arg_slot| *arg_slot = new_raw_arg);
                let mut rebox_prefix = vec![OpKind::Generic {
                    op_name: String::from(box_op),
                    operands: vec![new_raw_arg],
                    results: vec![old_arg],
                    attrs: Vec::new(),
                }];
                rebox_prefix.append(&mut target_blk.ops);
                target_blk.ops = rebox_prefix;
            });
        }
    }
    fn_spec.num_ssa_vals = next_ssa;
}

/// Maximum iteration fuel for [`fold_bounded_pure_int_loops`] compile-time `OcamlInt63` evaluation.
const MAX_PURE_INT_LOOP_STEPS: usize = 2_000_000;

/// Pre-decoded integer comparison predicate for [`PureIntStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PureIntCmpPred {
    /// `==` / `=`.
    Eq,
    /// `!=` / `<>`.
    Ne,
    /// `<`.
    Lt,
    /// `<=`.
    Le,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
}

impl PureIntCmpPred {
    /// Parses a `hloml.cmp` predicate attribute string.
    ///
    /// # Arguments
    /// * `s` - Predicate attribute text.
    ///
    /// # Returns
    /// Matching [`PureIntCmpPred`], or `None`.
    fn from_attr(s: &str) -> Option<Self> {
        match s {
            "eq" | "phys_eq" => Some(Self::Eq),
            "ne" | "phys_ne" => Some(Self::Ne),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            _ => None,
        }
    }

    /// Evaluates the predicate on two [`OcamlInt63`] values.
    ///
    /// # Arguments
    /// * `lhs` - Left operand.
    /// * `rhs` - Right operand.
    ///
    /// # Returns
    /// [`AttrFlag::Enabled`] when true, [`AttrFlag::Disabled`] when false.
    const fn eval(self, lhs: OcamlInt63, rhs: OcamlInt63) -> AttrFlag {
        let a = lhs.raw();
        let b = rhs.raw();
        let ok = match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        };
        if ok {
            AttrFlag::Enabled
        } else {
            AttrFlag::Disabled
        }
    }
}

/// Pre-decoded side-effect-free instruction step operating on flat SSA-indexed slot slices.
#[derive(Clone, Copy, Debug)]
enum PureIntStep {
    /// Writes a constant [`OcamlInt63`] into `dst`.
    ConstInt {
        /// Destination integer register slot index.
        dst: usize,
        /// Constant 63-bit integer value to store.
        val: OcamlInt63,
    },
    /// Evaluates [`Int63BinOp`] on `(lhs, rhs)` into `dst`.
    BinOp {
        /// Binary 63-bit integer arithmetic/bitwise operator.
        op: Int63BinOp,
        /// Destination integer register slot index.
        dst: usize,
        /// Left-hand integer register slot index.
        lhs: usize,
        /// Right-hand integer register slot index.
        rhs: usize,
    },
    /// Evaluates [`PureIntCmpPred`] on `(lhs, rhs)` into `bool_slots[dst]`.
    Cmp {
        /// Integer relational comparison predicate.
        pred: PureIntCmpPred,
        /// Destination boolean register slot index.
        dst: usize,
        /// Left-hand integer register slot index.
        lhs: usize,
        /// Right-hand integer register slot index.
        rhs: usize,
    },
    /// Copies `bool_slots[src]` into `bool_slots[dst]`.
    CopyBool {
        /// Destination boolean register slot index.
        dst: usize,
        /// Source boolean register slot index.
        src: usize,
    },
}

/// Compiles a non-terminator slice of block [`OpKind`]s into flat [`PureIntStep`]s.
///
/// # Arguments
/// * `ops` - Non-terminator block operations.
/// * `raw_i64` - Mutable `SSA ID -> raw i64` map for `arith.constant`.
/// * `defined_int` - Mutable `SSA slot -> bool` bitset tracking initialized integer slots.
/// * `defined_bool` - Mutable `SSA slot -> bool` bitset tracking initialized boolean slots.
///
/// # Returns
/// `Some(steps)` if every operation is a supported pure integer/boolean op, else `None`.
fn compile_pure_int_steps(
    ops: &[OpKind],
    raw_i64: &mut BTreeMap<u32, i64>,
    defined_int: &mut [AttrFlag],
    defined_bool: &mut [AttrFlag],
) -> Option<Vec<PureIntStep>> {
    let mut steps = Vec::with_capacity(ops.len());
    for op in ops {
        let OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } = op
        else {
            return None;
        };
        let dst = usize::try_from(hloml_op_at(results, 0).id).ok()?;
        if op_name == "arith.constant" {
            let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") else {
                return None;
            };
            raw_i64.insert(hloml_op_at(results, 0).id, *v);
        } else if op_name == "hloml.const_int" {
            let src_id = hloml_op_at(operands, 0).id;
            let &v = raw_i64.get(&src_id)?;
            *defined_int.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::ConstInt {
                dst,
                val: OcamlInt63::from_wrapping_i64(v),
            });
        } else if let Some(bop) = Int63BinOp::from_op_name(op_name) {
            let lhs = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            let rhs = usize::try_from(hloml_op_at(operands, 1).id).ok()?;
            if defined_int.get(lhs) != Some(&AttrFlag::Enabled)
                || defined_int.get(rhs) != Some(&AttrFlag::Enabled)
            {
                return None;
            }
            *defined_int.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::BinOp {
                op: bop,
                dst,
                lhs,
                rhs,
            });
        } else if op_name == "hloml.cmp" {
            let lhs = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            let rhs = usize::try_from(hloml_op_at(operands, 1).id).ok()?;
            let Some(MlirAttr::Str(ps)) = find_attr(attrs, "predicate") else {
                return None;
            };
            let pred = PureIntCmpPred::from_attr(ps)?;
            if defined_int.get(lhs) != Some(&AttrFlag::Enabled)
                || defined_int.get(rhs) != Some(&AttrFlag::Enabled)
            {
                return None;
            }
            *defined_bool.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::Cmp {
                pred,
                dst,
                lhs,
                rhs,
            });
        } else if matches!(op_name.as_str(), "hloml.switch_int" | "hloml.bool_to_i1") {
            let src = usize::try_from(hloml_op_at(operands, 0).id).ok()?;
            if defined_bool.get(src) != Some(&AttrFlag::Enabled) {
                return None;
            }
            *defined_bool.get_mut(dst)? = AttrFlag::Enabled;
            steps.push(PureIntStep::CopyBool { dst, src });
        } else {
            return None;
        }
    }
    Some(steps)
}

/// Executes a pre-decoded [`PureIntStep`] slice over flat `int_slots` and `bool_slots`.
///
/// # Arguments
/// * `steps` - Pre-decoded [`PureIntStep`] slice.
/// * `int_slots` - Mutable flat [`OcamlInt63`] register file.
/// * `bool_slots` - Mutable flat [`AttrFlag`] boolean register file.
///
/// # Returns
/// `true` if all arithmetic operations succeeded without division by zero, else `false`.
#[inline]
fn exec_pure_int_steps(
    steps: &[PureIntStep],
    int_slots: &mut [OcamlInt63],
    bool_slots: &mut [AttrFlag],
) -> bool {
    let z_int = OcamlInt63::from_wrapping_i64(0);
    let mut sink_int = z_int;
    let mut sink_bool = AttrFlag::Disabled;
    for step in steps {
        match *step {
            PureIntStep::ConstInt { dst, val } => {
                *int_slots.get_mut(dst).unwrap_or(&mut sink_int) = val;
            }
            PureIntStep::BinOp { op, dst, lhs, rhs } => {
                let lv = int_slots.get(lhs).copied().unwrap_or(z_int);
                let rv = int_slots.get(rhs).copied().unwrap_or(z_int);
                let Some(folded) = fold_int63_binop(op, lv, rv) else {
                    return false;
                };
                *int_slots.get_mut(dst).unwrap_or(&mut sink_int) = folded;
            }
            PureIntStep::Cmp {
                pred,
                dst,
                lhs,
                rhs,
            } => {
                let lv = int_slots.get(lhs).copied().unwrap_or(z_int);
                let rv = int_slots.get(rhs).copied().unwrap_or(z_int);
                *bool_slots.get_mut(dst).unwrap_or(&mut sink_bool) = pred.eval(lv, rv);
            }
            PureIntStep::CopyBool { dst, src } => {
                let flag = bool_slots.get(src).copied().unwrap_or(AttrFlag::Disabled);
                *bool_slots.get_mut(dst).unwrap_or(&mut sink_bool) = flag;
            }
        }
    }
    true
}

/// Evaluates a candidate `(hdr_blk, body_ops, latch_args)` pure `!hloml.int` natural loop up to [`MAX_PURE_INT_LOOP_STEPS`].
///
/// # Arguments
/// * `num_ssa` - Upper SSA slot count for flat register vectors.
/// * `hdr_blk` - Loop header [`BlockSpec`] ending in `CfCondBr`.
/// * `body_latch` - `(body_ops, latch_args)` of the single-predecessor latch block.
/// * `cond_id` - Condition SSA ID of `hdr_blk`'s `CfCondBr`.
/// * `init_vals` - Initial [`OcamlInt63`] values supplied by the preheader edge.
/// * `base_raw_i64` - Function-wide `arith.constant` `i64` map.
/// * `base_int63` - Function-wide invariant `hloml.const_int` map.
///
/// # Returns
/// `Some(final_vals)` when the loop terminates cleanly within [`MAX_PURE_INT_LOOP_STEPS`], else `None`.
fn run_pure_int_loop_interpreter(
    num_ssa: u32,
    hdr_blk: &BlockSpec,
    body_latch: (&[OpKind], &[SsaVal]),
    cond_id: u32,
    init_vals: Vec<OcamlInt63>,
    base_raw_i64: &BTreeMap<u32, i64>,
    base_int63: &BTreeMap<u32, OcamlInt63>,
) -> Option<Vec<OcamlInt63>> {
    let (body_ops, latch_args) = body_latch;
    let slot_cap = usize::try_from(num_ssa).ok()?.saturating_add(1);
    let cond_slot = usize::try_from(cond_id).ok()?;
    let hdr_non_term = hdr_blk.ops.len().checked_sub(1)?;
    let mut int_slots = vec![OcamlInt63::from_wrapping_i64(0); slot_cap];
    let mut bool_slots = vec![AttrFlag::Disabled; slot_cap];
    let mut defined_int = vec![AttrFlag::Disabled; slot_cap];
    let mut defined_bool = vec![AttrFlag::Disabled; slot_cap];
    for (&ssa_id, &val) in base_int63 {
        let idx = usize::try_from(ssa_id).ok()?;
        *int_slots.get_mut(idx)? = val;
        *defined_int.get_mut(idx)? = AttrFlag::Enabled;
    }
    let mut param_slots = Vec::with_capacity(hdr_blk.args.len());
    for param in &hdr_blk.args {
        let idx = usize::try_from(param.id).ok()?;
        *defined_int.get_mut(idx)? = AttrFlag::Enabled;
        param_slots.push(idx);
    }
    let mut raw_i64 = base_raw_i64.clone();
    let hdr_steps = compile_pure_int_steps(
        hdr_blk.ops.get(..hdr_non_term)?,
        &mut raw_i64,
        &mut defined_int,
        &mut defined_bool,
    )?;
    if defined_bool.get(cond_slot) != Some(&AttrFlag::Enabled) {
        return None;
    }
    let body_steps =
        compile_pure_int_steps(body_ops, &mut raw_i64, &mut defined_int, &mut defined_bool)?;
    let mut latch_slots = Vec::with_capacity(latch_args.len());
    for arg in latch_args {
        let idx = usize::try_from(arg.id).ok()?;
        if defined_int.get(idx) != Some(&AttrFlag::Enabled) {
            return None;
        }
        latch_slots.push(idx);
    }

    let z_int = OcamlInt63::from_wrapping_i64(0);
    let mut sink_int = z_int;
    let mut cur_vals = init_vals;
    for _ in 0..MAX_PURE_INT_LOOP_STEPS {
        for (&slot, &val) in param_slots.iter().zip(&cur_vals) {
            *int_slots.get_mut(slot).unwrap_or(&mut sink_int) = val;
        }
        if !exec_pure_int_steps(&hdr_steps, &mut int_slots, &mut bool_slots) {
            return None;
        }
        if bool_slots.get(cond_slot) == Some(&AttrFlag::Disabled) {
            return Some(cur_vals);
        }
        if !exec_pure_int_steps(&body_steps, &mut int_slots, &mut bool_slots) {
            return None;
        }
        for (val_dst, &l_slot) in cur_vals.iter_mut().zip(&latch_slots) {
            *val_dst = int_slots.get(l_slot).copied().unwrap_or(z_int);
        }
    }
    None
}

/// Collects constant `i64`/`OcamlInt63` SSA maps and CFG predecessor counts for `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Tuple `(raw_i64, int63, pred_counts)`.
fn collect_loop_fold_constants_and_preds(
    fn_spec: &FunctionSpec,
) -> (
    BTreeMap<u32, i64>,
    BTreeMap<u32, OcamlInt63>,
    BTreeMap<usize, usize>,
) {
    let mut raw_i64 = BTreeMap::new();
    let mut int63 = BTreeMap::new();
    let mut pred_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let bump = |map: &mut BTreeMap<usize, usize>, idx: usize| {
        let e = map.entry(idx).or_insert(0);
        *e = e.saturating_add(1);
    };
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } => {
                    if op_name == "arith.constant"
                        && let Some(MlirAttr::I64(v)) = find_attr(attrs, "value")
                    {
                        raw_i64.insert(hloml_op_at(results, 0).id, *v);
                    } else if op_name == "hloml.const_int"
                        && let Some(&v) = raw_i64.get(&hloml_op_at(operands, 0).id)
                    {
                        int63.insert(hloml_op_at(results, 0).id, OcamlInt63::from_wrapping_i64(v));
                    }
                }
                OpKind::CfBr { dest, .. } => bump(&mut pred_counts, block_idx_usize(*dest)),
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    bump(&mut pred_counts, block_idx_usize(*true_dest));
                    bump(&mut pred_counts, block_idx_usize(*false_dest));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    bump(&mut pred_counts, block_idx_usize(*default_dest));
                    for (_, c_dest, _) in cases {
                        bump(&mut pred_counts, block_idx_usize(*c_dest));
                    }
                }
                OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    (raw_i64, int63, pred_counts)
}

/// Evaluates bounded pure-integer natural loops with known initial values at compile time.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to simplify in place.
pub fn fold_bounded_pure_int_loops(fn_spec: &mut FunctionSpec) {
    let (mut raw_i64, mut int63, pred_counts) = collect_loop_fold_constants_and_preds(fn_spec);

    let mut folded_any = false;
    let mut next_ssa = fn_spec.num_ssa_vals;
    let num_blocks = fn_spec.blocks.len();
    for pre_idx in 0..num_blocks {
        let Some(OpKind::CfBr {
            dest: hdr_id,
            args: init_args,
        }) = fn_spec
            .blocks
            .get(pre_idx)
            .and_then(|b| b.ops.last())
            .cloned()
        else {
            continue;
        };
        let hdr_idx = block_idx_usize(hdr_id);
        if hdr_idx == pre_idx || pred_counts.get(&hdr_idx) != Some(&2) {
            continue;
        }
        let Some(hdr_blk) = fn_spec.blocks.get(hdr_idx) else {
            continue;
        };
        if hdr_blk.args.is_empty()
            || hdr_blk.args.len() != init_args.len()
            || !hdr_blk
                .args
                .iter()
                .all(|p| p.ty == MlirType::Hloml(HlomlType::Int))
        {
            continue;
        }
        let mut init_vals = Vec::with_capacity(init_args.len());
        for a in &init_args {
            if let Some(&v) = int63.get(&a.id) {
                init_vals.push(v);
            }
        }
        if init_vals.len() != init_args.len() {
            continue;
        }
        let Some(OpKind::CfCondBr {
            cond,
            true_dest: body_id,
            true_args,
            false_dest: exit_id,
            false_args,
        }) = hdr_blk.ops.last().cloned()
        else {
            continue;
        };
        let body_idx = block_idx_usize(body_id);
        if !true_args.is_empty()
            || !false_args.is_empty()
            || exit_id == hdr_id
            || exit_id == body_id
            || pred_counts.get(&body_idx) != Some(&1)
        {
            continue;
        }
        let Some(body_blk) = fn_spec.blocks.get(body_idx) else {
            continue;
        };
        let Some((OpKind::CfBr { dest, args }, body_ops)) = body_blk.ops.split_last() else {
            continue;
        };
        if *dest != hdr_id || args.len() != hdr_blk.args.len() {
            continue;
        }
        let Some(final_vals) = run_pure_int_loop_interpreter(
            next_ssa,
            hdr_blk,
            (body_ops, args),
            cond.id,
            init_vals,
            &raw_i64,
            &int63,
        ) else {
            continue;
        };
        splice_folded_loop_constants(
            fn_spec,
            (pre_idx, hdr_idx, hdr_id, exit_id),
            final_vals,
            &mut next_ssa,
            &mut raw_i64,
            &mut int63,
        );
        folded_any = true;
    }
    if folded_any {
        fn_spec.num_ssa_vals = next_ssa;
        remove_unreachable_blocks(fn_spec);
        fold_single_predecessor_block_args(fn_spec);
    }
}

/// Replaces a folded pure-integer loop's preheader terminator and header body with `final_vals`.
///
/// # Arguments
/// * `fn_spec` - Target [`FunctionSpec`].
/// * `cfg_ids` - `(pre_idx, hdr_idx, hdr_id, exit_id)` loop block indices and [`BlockId`]s.
/// * `final_vals` - Evaluated final [`OcamlInt63`] values for the loop header parameters.
/// * `next_ssa` - Mutable SSA allocator.
/// * `raw_i64` - Known `arith.constant` `i64` map.
/// * `int63` - Known `!hloml.int` [`OcamlInt63`] map.
fn splice_folded_loop_constants(
    fn_spec: &mut FunctionSpec,
    cfg_ids: (usize, usize, BlockId, BlockId),
    final_vals: Vec<OcamlInt63>,
    next_ssa: &mut u32,
    raw_i64: &mut BTreeMap<u32, i64>,
    int63: &mut BTreeMap<u32, OcamlInt63>,
) {
    let (pre_idx, hdr_idx, hdr_id, exit_id) = cfg_ids;
    let mut final_vals = final_vals;
    for (idx, blk) in fn_spec.blocks.iter_mut().enumerate() {
        if idx == pre_idx {
            let _ = blk.ops.pop();
            let mut final_ssas = Vec::with_capacity(final_vals.len());
            for val in std::mem::take(&mut final_vals) {
                let res_ssa = SsaVal {
                    id: *next_ssa,
                    ty: MlirType::Hloml(HlomlType::Int),
                };
                *next_ssa = next_ssa.saturating_add(1);
                emit_const_int63(val, res_ssa, next_ssa, raw_i64, int63, &mut blk.ops);
                final_ssas.push(res_ssa);
            }
            blk.ops.push(OpKind::CfBr {
                dest: hdr_id,
                args: final_ssas,
            });
        } else if idx == hdr_idx {
            blk.ops = vec![OpKind::CfBr {
                dest: exit_id,
                args: Vec::new(),
            }];
        }
    }
}

/// Runs `hloml-unbox-scalars-and-fold`: folds 63-bit two's-complement [`OcamlInt63`] constants,
/// evaluates bounded pure scalar loops, and unboxes local basic-block and CFG loop scalar operations.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Constant-folded and scalar-unboxed [`MlirModuleSpec`].
#[must_use]
pub fn unbox_scalars_and_fold(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        fold_scalars_and_unbox_in_fn(f);
        unbox_loop_carried_scalars(f);
        fold_bounded_pure_int_loops(f);
        fold_scalars_and_unbox_in_fn(f);
    }
    out
}

/// Folds or unboxes a single `hloml.float_*` unary or binary operation when unboxed `f64` origins exist.
///
/// # Arguments
/// * `op_name` - `hloml.float_*` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `f64_consts` - Known `f64` bit constants.
/// * `unboxed_f64` - Mapping from `!hloml.float` SSA ID to raw `f64` [`SsaVal`].
/// * `next_ssa` - Mutable SSA allocator.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if the operation was folded/unboxed into `new_ops`.
fn try_unbox_or_fold_float_op(
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    f64_consts: &mut BTreeMap<u32, u64>,
    unboxed_f64: &mut BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let lhs_v = hloml_op_at(operands, 0);
    let res = hloml_op_at(results, 0);
    if op_name == "hloml.float_neg" {
        let Some(&raw0) = unboxed_f64.get(&lhs_v.id) else {
            return false;
        };
        let raw_res = SsaVal {
            id: *next_ssa,
            ty: MlirType::Builtin(BuiltinScalarType::F64),
        };
        *next_ssa = next_ssa.saturating_add(1);
        if let Some(&bits) = f64_consts.get(&raw0.id) {
            let neg_bits = (-f64::from_bits(bits)).to_bits();
            f64_consts.insert(raw_res.id, neg_bits);
            new_ops.push(OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![raw_res],
                attrs: vec![(String::from("value"), MlirAttr::F64Bits(neg_bits))],
            });
        } else {
            new_ops.push(OpKind::Generic {
                op_name: String::from("llvm.fneg"),
                operands: vec![raw0],
                results: vec![raw_res],
                attrs: Vec::new(),
            });
        }
        unboxed_f64.insert(res.id, raw_res);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.const_float"),
            operands: vec![raw_res],
            results: vec![res],
            attrs: Vec::new(),
        });
        return true;
    }

    let rhs_v = hloml_op_at(operands, 1);
    let (Some(&rl), Some(&rr)) = (unboxed_f64.get(&lhs_v.id), unboxed_f64.get(&rhs_v.id)) else {
        return false;
    };
    let raw_res = SsaVal {
        id: *next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::F64),
    };
    *next_ssa = next_ssa.saturating_add(1);
    if let (Some(&bl), Some(&br)) = (f64_consts.get(&rl.id), f64_consts.get(&rr.id)) {
        let fl = f64::from_bits(bl);
        let fr = f64::from_bits(br);
        let fv = match op_name {
            "hloml.float_add" => fl + fr,
            "hloml.float_sub" => fl - fr,
            "hloml.float_mul" => fl * fr,
            _ => fl / fr,
        };
        let out_bits = fv.to_bits();
        f64_consts.insert(raw_res.id, out_bits);
        new_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![raw_res],
            attrs: vec![(String::from("value"), MlirAttr::F64Bits(out_bits))],
        });
    } else {
        let llvm_fop = match op_name {
            "hloml.float_add" => "llvm.fadd",
            "hloml.float_sub" => "llvm.fsub",
            "hloml.float_mul" => "llvm.fmul",
            _ => "llvm.fdiv",
        };
        new_ops.push(OpKind::Generic {
            op_name: String::from(llvm_fop),
            operands: vec![rl, rr],
            results: vec![raw_res],
            attrs: Vec::new(),
        });
    }
    unboxed_f64.insert(res.id, raw_res);
    new_ops.push(OpKind::Generic {
        op_name: String::from("hloml.const_float"),
        operands: vec![raw_res],
        results: vec![res],
        attrs: Vec::new(),
    });
    true
}

/// Deduplicates `box_int32` / `box_int64` / `box_nativeint` on identical raw scalar inputs.
///
/// # Arguments
/// * `operands` - Box op operands.
/// * `results` - Box op results.
/// * `table` - Canonical `raw_id -> boxed_val` map.
/// * `subst` - Active SSA substitution map.
///
/// # Returns
/// `true` if a duplicate box operation was folded into `subst`.
fn dedup_boxed_int(
    operands: &[SsaVal],
    results: &[SsaVal],
    table: &mut BTreeMap<u32, SsaVal>,
    subst: &mut BTreeMap<u32, SsaVal>,
) -> bool {
    let raw_v = hloml_op_at(operands, 0);
    let res = hloml_op_at(results, 0);
    if let Some(&existing) = table.get(&raw_v.id) {
        subst.insert(res.id, existing);
        return true;
    }
    table.insert(raw_v.id, res);
    false
}

/// Mutable constant and scalar-unboxing state used during `fold_scalars_and_unbox_in_fn`.
#[derive(Default)]
struct ScalarFoldState {
    /// Known `i1` constants (`ssa_id -> AttrFlag`).
    i1_consts: BTreeMap<u32, AttrFlag>,
    /// Known `i64` constants (`ssa_id -> i64`).
    i64_consts: BTreeMap<u32, i64>,
    /// Known `f64` constants (`ssa_id -> raw_bits`).
    f64_consts: BTreeMap<u32, u64>,
    /// Known 63-bit OCaml `int` constants (`ssa_id -> OcamlInt63`).
    int63_consts: BTreeMap<u32, OcamlInt63>,
    /// Known `!hloml.bool` constants (`ssa_id -> AttrFlag`).
    bool_consts: BTreeMap<u32, AttrFlag>,
    /// Unboxed `f64` scalar companion for `!hloml.float` values.
    unboxed_f64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int32` table (`raw_id -> boxed`).
    boxed_i32: BTreeMap<u32, SsaVal>,
    /// Canonical `box_int64` table (`raw_id -> boxed`).
    boxed_i64: BTreeMap<u32, SsaVal>,
    /// Canonical `box_nativeint` table (`raw_id -> boxed`).
    boxed_nat: BTreeMap<u32, SsaVal>,
    /// Active SSA substitution map.
    subst: BTreeMap<u32, SsaVal>,
}

impl ScalarFoldState {
    /// Records constant definitions (`arith.constant`, `const_int`, `const_bool`, `const_float`).
    ///
    /// # Arguments
    /// * `op_name` - Operation name string.
    /// * `operands` - Operation operands.
    /// * `results` - Operation results.
    /// * `attrs` - Operation attributes.
    fn record_const_def(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        results: &[SsaVal],
        attrs: &[(String, MlirAttr)],
    ) {
        let op0 = hloml_op_at(operands, 0);
        let res = hloml_op_at(results, 0);
        match op_name {
            "arith.constant" => match find_attr(attrs, "value") {
                Some(MlirAttr::Flag(fl)) => {
                    self.i1_consts.insert(res.id, *fl);
                }
                Some(MlirAttr::I64(v)) => {
                    self.i64_consts.insert(res.id, *v);
                }
                Some(MlirAttr::F64Bits(bits)) => {
                    self.f64_consts.insert(res.id, *bits);
                }
                _ => {}
            },
            "hloml.const_int" => {
                if let Some(&raw) = self.i64_consts.get(&op0.id) {
                    self.int63_consts
                        .insert(res.id, OcamlInt63::from_wrapping_i64(raw));
                }
            }
            "hloml.const_bool" => {
                if let Some(&fl) = self.i1_consts.get(&op0.id) {
                    self.bool_consts.insert(res.id, fl);
                }
            }
            "hloml.const_float" => {
                self.unboxed_f64.insert(res.id, op0);
            }
            _ => {}
        }
    }

    /// Attempts to constant-fold `hloml.cmp` on two known [`OcamlInt63`] operands.
    ///
    /// # Arguments
    /// * `operands` - `[lhs, rhs]`.
    /// * `results` - `[res_bool]`.
    /// * `attrs` - Optional `predicate` attribute.
    /// * `next_ssa` - Mutable SSA allocator.
    /// * `new_ops` - Output operation buffer.
    ///
    /// # Returns
    /// `true` if folded into `arith.constant` + `hloml.const_bool`.
    fn try_fold_cmp(
        &mut self,
        operands: &[SsaVal],
        results: &[SsaVal],
        attrs: &[(String, MlirAttr)],
        next_ssa: &mut u32,
        new_ops: &mut Vec<OpKind>,
    ) -> bool {
        let lhs_v = hloml_op_at(operands, 0);
        let rhs_v = hloml_op_at(operands, 1);
        let res = hloml_op_at(results, 0);
        let pred_s = match find_attr(attrs, "predicate") {
            Some(MlirAttr::Str(s)) => s.as_str(),
            _ => "eq",
        };
        let (Some(&lc), Some(&rc)) = (
            self.int63_consts.get(&lhs_v.id),
            self.int63_consts.get(&rhs_v.id),
        ) else {
            return false;
        };
        let Some(flag) = fold_int63_cmp(pred_s, lc, rc) else {
            return false;
        };
        let raw_b = SsaVal {
            id: *next_ssa,
            ty: MlirType::Builtin(BuiltinScalarType::I1),
        };
        *next_ssa = next_ssa.saturating_add(1);
        self.i1_consts.insert(raw_b.id, flag);
        self.bool_consts.insert(res.id, flag);
        new_ops.push(OpKind::Generic {
            op_name: String::from("arith.constant"),
            operands: Vec::new(),
            results: vec![raw_b],
            attrs: vec![(String::from("value"), MlirAttr::Flag(flag))],
        });
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.const_bool"),
            operands: vec![raw_b],
            results: vec![res],
            attrs: Vec::new(),
        });
        true
    }

    /// Attempts to fold `hloml.int_neg` or boolean `hloml.switch_int`.
    ///
    /// # Arguments
    /// * `op_name` - Operation name string.
    /// * `operands` - Unary operand slice.
    /// * `results` - Single result slice.
    /// * `next_ssa` - Mutable SSA allocator.
    /// * `new_ops` - Output operation buffer.
    ///
    /// # Returns
    /// `true` if folded.
    fn try_fold_unary_scalar(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        results: &[SsaVal],
        next_ssa: &mut u32,
        new_ops: &mut Vec<OpKind>,
    ) -> bool {
        let op0 = hloml_op_at(operands, 0);
        let res = hloml_op_at(results, 0);
        if op_name == "hloml.int_neg"
            && let Some(&c) = self.int63_consts.get(&op0.id)
        {
            let folded = OcamlInt63::from_wrapping_i64(0_i64.wrapping_sub(c.raw()));
            emit_const_int63(
                folded,
                res,
                next_ssa,
                &mut self.i64_consts,
                &mut self.int63_consts,
                new_ops,
            );
            return true;
        }
        if op_name == "hloml.switch_int"
            && res.ty == MlirType::Builtin(BuiltinScalarType::I1)
            && let Some(&flag) = self.bool_consts.get(&op0.id)
        {
            self.i1_consts.insert(res.id, flag);
            new_ops.push(OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![res],
                attrs: vec![(String::from("value"), MlirAttr::Flag(flag))],
            });
            return true;
        }
        false
    }
}

/// Performs a single pass of 63-bit integer constant folding and local scalar unboxing inside `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to transform in place.
fn fold_scalars_and_unbox_in_fn(fn_spec: &mut FunctionSpec) {
    let mut st = ScalarFoldState::default();
    let mut next_ssa = fn_spec.num_ssa_vals;

    for blk in &mut fn_spec.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len());

        for mut op in old_ops {
            rewrite_op_operands(&mut op, &st.subst);
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = &op
            {
                st.record_const_def(op_name, operands, results, attrs);
                match op_name.as_str() {
                    "hloml.box_int32"
                        if dedup_boxed_int(operands, results, &mut st.boxed_i32, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.box_int64"
                        if dedup_boxed_int(operands, results, &mut st.boxed_i64, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.box_nativeint"
                        if dedup_boxed_int(operands, results, &mut st.boxed_nat, &mut st.subst) =>
                    {
                        continue;
                    }
                    "hloml.int_neg" | "hloml.switch_int"
                        if st.try_fold_unary_scalar(
                            op_name,
                            operands,
                            results,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    "hloml.cmp"
                        if st.try_fold_cmp(
                            operands,
                            results,
                            attrs,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    "hloml.float_neg" | "hloml.float_add" | "hloml.float_sub"
                    | "hloml.float_mul" | "hloml.float_div"
                        if try_unbox_or_fold_float_op(
                            op_name,
                            operands,
                            results,
                            &mut st.f64_consts,
                            &mut st.unboxed_f64,
                            &mut next_ssa,
                            &mut new_ops,
                        ) =>
                    {
                        continue;
                    }
                    other
                        if Int63BinOp::from_op_name(other).is_some_and(|binop| {
                            try_fold_int63_op(
                                binop,
                                (operands, results),
                                &mut next_ssa,
                                &mut st.i64_consts,
                                &mut st.int63_consts,
                                &mut st.subst,
                                &mut new_ops,
                            )
                        }) =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            new_ops.push(op);
        }
        blk.ops = new_ops;
    }
    fn_spec.num_ssa_vals = next_ssa;
    fold_pack_unpack_and_box_in_fn(fn_spec);
}

/// Attempts constant folding or algebraic identity simplification (`+ 0`, `- 0`, `* 1`) on `hloml.int_*`.
///
/// # Arguments
/// * `binop` - [`Int63BinOp`] binary operation kind.
/// * `io` - Pair `(operands, results)` slices.
/// * `next_ssa` - Mutable SSA allocator.
/// * `i64_consts` - Known `i64` constant map.
/// * `int63_consts` - Known [`OcamlInt63`] constant map.
/// * `subst` - Active SSA substitution map.
/// * `new_ops` - Output operation buffer.
///
/// # Returns
/// `true` if `binop` was constant-folded or simplified.
fn try_fold_int63_op(
    binop: Int63BinOp,
    io: (&[SsaVal], &[SsaVal]),
    next_ssa: &mut u32,
    i64_consts: &mut BTreeMap<u32, i64>,
    int63_consts: &mut BTreeMap<u32, OcamlInt63>,
    subst: &mut BTreeMap<u32, SsaVal>,
    new_ops: &mut Vec<OpKind>,
) -> bool {
    let (operands, results) = io;
    let lhs_v = hloml_op_at(operands, 0);
    let rhs_v = hloml_op_at(operands, 1);
    let res = hloml_op_at(results, 0);
    if let (Some(&lc), Some(&rc)) = (int63_consts.get(&lhs_v.id), int63_consts.get(&rhs_v.id))
        && let Some(folded) = fold_int63_binop(binop, lc, rc)
    {
        emit_const_int63(folded, res, next_ssa, i64_consts, int63_consts, new_ops);
        return true;
    }
    if binop == Int63BinOp::Add && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Add && int63_consts.get(&lhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, rhs_v);
        return true;
    }
    if binop == Int63BinOp::Sub && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 0) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Mul && int63_consts.get(&rhs_v.id).is_some_and(|c| c.raw() == 1) {
        subst.insert(res.id, lhs_v);
        return true;
    }
    if binop == Int63BinOp::Mul && int63_consts.get(&lhs_v.id).is_some_and(|c| c.raw() == 1) {
        subst.insert(res.id, rhs_v);
        return true;
    }
    false
}

/// Appends `arith.constant` + `hloml.const_int` for a folded [`OcamlInt63`] into `out_ops`.
///
/// # Arguments
/// * `val` - Folded [`OcamlInt63`] value.
/// * `res` - Destination `!hloml.int` [`SsaVal`].
/// * `next_ssa` - Mutable SSA ID allocator.
/// * `i64_consts` - Known `i64` constant map.
/// * `int63_consts` - Known [`OcamlInt63`] constant map.
/// * `out_ops` - Output block operation buffer.
fn emit_const_int63(
    val: OcamlInt63,
    res: SsaVal,
    next_ssa: &mut u32,
    i64_consts: &mut BTreeMap<u32, i64>,
    int63_consts: &mut BTreeMap<u32, OcamlInt63>,
    out_ops: &mut Vec<OpKind>,
) {
    let raw_ssa = SsaVal {
        id: *next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    *next_ssa = next_ssa.saturating_add(1);
    i64_consts.insert(raw_ssa.id, val.raw());
    int63_consts.insert(res.id, val);
    out_ops.push(OpKind::Generic {
        op_name: String::from("arith.constant"),
        operands: Vec::new(),
        results: vec![raw_ssa],
        attrs: vec![(String::from("value"), MlirAttr::I64(val.raw()))],
    });
    out_ops.push(OpKind::Generic {
        op_name: String::from("hloml.const_int"),
        operands: vec![raw_ssa],
        results: vec![res],
        attrs: Vec::new(),
    });
}

/// Expands non-recursive local helper calls (`<= 32` ops) inside a cloned effect handler `body_fn`.
///
/// # Arguments
/// * `body_fn` - Handler body [`FunctionSpec`].
/// * `module_fns` - Defined functions in the enclosing module.
///
/// # Returns
/// Helper-inlined [`FunctionSpec`] clone.
fn inline_helpers_for_effect_body(
    body_fn: &FunctionSpec,
    module_fns: &BTreeMap<String, FunctionSpec>,
) -> FunctionSpec {
    let mut work = body_fn.clone();
    collapse_trivial_jump_chains(&mut work);
    let all_fns: Vec<FunctionSpec> = module_fns.values().cloned().collect();
    let call_graph = build_module_call_graph(&all_fns);

    for _round in 0..3_u8 {
        let mut chosen: Option<ChosenInlineSite> = None;
        for (b_idx, blk) in work.blocks.iter().enumerate() {
            for (o_idx, op) in blk.ops.iter().enumerate() {
                if let OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } = op
                    && let Some(callee_fn) = module_fns.get(callee)
                    && total_ops_in_fn(callee_fn) <= 32
                    && !call_graph_reaches(&call_graph, callee, callee)
                {
                    let mut clean_callee = callee_fn.clone();
                    collapse_trivial_jump_chains(&mut clean_callee);
                    chosen = Some(((b_idx, o_idx), args.clone(), results.clone(), clean_callee));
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
        clone_and_inline_call_site(&mut work, site, (&c_args, &c_res), &callee_fn);
    }
    fold_pack_unpack_and_box_in_fn(&mut work);
    work
}

/// Checks whether `op_name` may dynamically perform an effect or transfer control across fibers.
///
/// # Arguments
/// * `op_name` - Generic operation name.
///
/// # Returns
/// `true` if `op_name` is an opaque call or fiber/handler operation.
fn is_opaque_effect_op(op_name: &str) -> bool {
    matches!(
        op_name,
        "hloml.apply"
            | "hloml.direct_call"
            | "hloml.external_call"
            | "hloml.apply_functor"
            | "hloml.send_method"
            | "hloml.match_with_deep"
            | "hloml.try_region"
            | "hloml.push_try_trap"
            | "hloml.pop_try_trap"
            | "hloml.caught_exn"
            | "hloml.continue_deep"
            | "hloml.discontinue_deep"
            | "hloml.continue_with_shallow"
    )
}

/// Checks whether `callee` (and all its transitive callees in `module_fns`) is provably effect-free.
///
/// # Arguments
/// * `callee` - Root callee symbol name.
/// * `module_fns` - Defined functions in the module.
///
/// # Returns
/// `true` when every reachable callee is defined in `module_fns` and contains zero effect/opaque ops.
fn is_effect_free_callee(callee: &str, module_fns: &BTreeMap<String, FunctionSpec>) -> bool {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut worklist: Vec<&str> = vec![callee];
    while let Some(sym) = worklist.pop() {
        if !visited.insert(sym) {
            continue;
        }
        let Some(fn_spec) = module_fns.get(sym) else {
            return false;
        };
        for blk in &fn_spec.blocks {
            for op in &blk.ops {
                match op {
                    OpKind::Generic { op_name, .. } => {
                        if op_name == "hloml.perform" || is_opaque_effect_op(op_name) {
                            return false;
                        }
                    }
                    OpKind::FuncCall { callee: next, .. } => {
                        worklist.push(next.as_str());
                    }
                    OpKind::FuncReturn { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. } => {}
                }
            }
        }
    }
    true
}

/// Parameter layout of a deep effect clause `effc_fn`.
#[derive(Clone, Debug)]
enum EffcParamLayout {
    /// Direct `(caps..., %eff: !hloml.effect, %k: !hloml.cont_deep)` layout.
    Direct {
        /// Number of leading captured environment arguments.
        num_caps: usize,
        /// SSA ID of the `!hloml.effect` parameter.
        eff_id: u32,
        /// SSA ID of the `!hloml.cont_deep` parameter.
        k_id: u32,
    },
    /// Tuple-packed `(caps..., %pair: !hloml.tuple)` layout emitted by `pattern_compile.rs`.
    TuplePair {
        /// Number of leading captured environment arguments.
        num_caps: usize,
        /// SSA ID of the `!hloml.tuple` `(eff, k)` parameter.
        pair_id: u32,
        /// Projected `!hloml.effect` SSA IDs (`project_field(%pair, 0)`).
        eff_ids: BTreeSet<u32>,
        /// Projected `!hloml.cont_deep` SSA IDs (`project_field(%pair, 1)`).
        k_ids: BTreeSet<u32>,
    },
}

impl EffcParamLayout {
    /// Returns the number of leading captured environment parameters on `effc_fn`.
    ///
    /// # Returns
    /// Capture parameter count.
    const fn num_caps(&self) -> usize {
        match self {
            Self::Direct { num_caps, .. } | Self::TuplePair { num_caps, .. } => *num_caps,
        }
    }
}

/// Extracts and validates the `(eff, k)` parameter layout of `effc_fn`.
///
/// # Arguments
/// * `effc_fn` - Reachability-pruned effect-clause [`FunctionSpec`].
/// * `int_consts` - Pre-scanned `!hloml.int` constant map for `effc_fn`.
///
/// # Returns
/// Validated [`EffcParamLayout`], or `None` if `effc_fn` has an incompatible parameter signature.
fn extract_effc_param_layout(
    effc_fn: &FunctionSpec,
    int_consts: &BTreeMap<u32, i64>,
) -> Option<EffcParamLayout> {
    let entry_args: &[SsaVal] = effc_fn.blocks.first().map_or(&[], |b| b.args.as_slice());
    let len = entry_args.len();
    let last_arg = entry_args.last().copied()?;

    if len >= 2 && last_arg.ty == MlirType::Hloml(HlomlType::ContDeep) {
        let eff_arg = hloml_op_at(entry_args, len.saturating_sub(2));
        if eff_arg.ty == MlirType::Hloml(HlomlType::Effect) {
            return Some(EffcParamLayout::Direct {
                num_caps: len.saturating_sub(2),
                eff_id: eff_arg.id,
                k_id: last_arg.id,
            });
        }
    }

    if last_arg.ty != MlirType::Hloml(HlomlType::Tuple) {
        return None;
    }
    let pair_id = last_arg.id;
    let mut eff_ids = BTreeSet::new();
    let mut k_ids = BTreeSet::new();

    for blk in &effc_fn.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    if operands.iter().any(|v| v.id == pair_id) {
                        if op_name != "hloml.project_field" {
                            return None;
                        }
                        let idx_val = int_consts.get(&hloml_op_at(operands, 1).id).copied()?;
                        let res = hloml_op_at(results, 0);
                        if idx_val == 0 && res.ty == MlirType::Hloml(HlomlType::Effect) {
                            eff_ids.insert(res.id);
                        } else if idx_val == 1 && res.ty == MlirType::Hloml(HlomlType::ContDeep) {
                            k_ids.insert(res.id);
                        } else {
                            return None;
                        }
                    }
                }
                OpKind::FuncCall { args: ops, .. }
                | OpKind::FuncReturn { operands: ops }
                | OpKind::CfBr { args: ops, .. } => {
                    if ops.iter().any(|v| v.id == pair_id) {
                        return None;
                    }
                }
                OpKind::CfCondBr {
                    true_args,
                    false_args,
                    ..
                } => {
                    if true_args
                        .iter()
                        .chain(false_args.iter())
                        .any(|v| v.id == pair_id)
                    {
                        return None;
                    }
                }
                OpKind::CfSwitch {
                    default_args,
                    cases,
                    ..
                } => {
                    if default_args.iter().any(|v| v.id == pair_id)
                        || cases
                            .iter()
                            .any(|(_, _, c_args)| c_args.iter().any(|v| v.id == pair_id))
                    {
                        return None;
                    }
                }
            }
        }
    }

    Some(EffcParamLayout::TuplePair {
        num_caps: len.saturating_sub(1),
        pair_id,
        eff_ids,
        k_ids,
    })
}

/// Path state while verifying one-shot tail-resumptiveness across an acyclic `effc_fn` DAG.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EffcPathState {
    /// No terminal continuation or abort action has executed on this path yet.
    NoneYet,
    /// `hloml.continue_deep(k, val)` executed; `u32` tracks the expected tail-returned SSA ID.
    TailResumed(u32),
    /// `hloml.discontinue_deep` or `hloml.raise` executed on this path.
    Aborted,
}

/// Verifies that `k_ids` never escape and all `perform` ops inside `effc_fn` are default forwards.
///
/// # Arguments
/// * `effc_fn` - Reachability-pruned `effc_fn`.
/// * `eff_ids` - Valid `!hloml.effect` parameter/projection SSA IDs.
/// * `k_ids` - Valid `!hloml.cont_deep` parameter/projection SSA IDs.
///
/// # Returns
/// `true` if `k_ids` are used exclusively as the continuation operand of `continue_deep`/`discontinue_deep`.
fn verify_effc_k_and_performs(
    effc_fn: &FunctionSpec,
    eff_ids: &BTreeSet<u32>,
    k_ids: &BTreeSet<u32>,
) -> bool {
    let use_counts = count_ssa_uses(effc_fn);
    for blk in &effc_fn.blocks {
        let mut forwarded_perf_ids: BTreeSet<u32> = BTreeSet::new();
        for op in &blk.ops {
            match op {
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    ..
                } => {
                    let k_in_ops = operands.iter().any(|v| k_ids.contains(&v.id));
                    if op_name == "hloml.continue_deep" || op_name == "hloml.discontinue_deep" {
                        let k0 = hloml_op_at(operands, 0).id;
                        let tail_has_k = operands
                            .get(1..)
                            .is_some_and(|rest| rest.iter().any(|v| k_ids.contains(&v.id)));
                        if !k_ids.contains(&k0) || tail_has_k {
                            return false;
                        }
                        if op_name == "hloml.continue_deep" {
                            forwarded_perf_ids.remove(&hloml_op_at(operands, 1).id);
                        }
                    } else if k_in_ops || is_opaque_effect_op(op_name) {
                        return false;
                    } else if op_name == "hloml.perform" {
                        let eff_arg = hloml_op_at(operands, 0).id;
                        let perf_res = hloml_op_at(results, 0).id;
                        if !eff_ids.contains(&eff_arg) || use_counts.get(&perf_res) != Some(&1) {
                            return false;
                        }
                        forwarded_perf_ids.insert(perf_res);
                    } else if (op_name == "hloml.box_val" || op_name == "hloml.unbox_val")
                        && forwarded_perf_ids.remove(&hloml_op_at(operands, 0).id)
                    {
                        let r_id = hloml_op_at(results, 0).id;
                        if use_counts.get(&r_id) != Some(&1) {
                            return false;
                        }
                        forwarded_perf_ids.insert(r_id);
                    }
                }
                OpKind::FuncCall { args: ops, .. }
                | OpKind::FuncReturn { operands: ops }
                | OpKind::CfBr { args: ops, .. } => {
                    if ops.iter().any(|v| k_ids.contains(&v.id)) {
                        return false;
                    }
                }
                OpKind::CfCondBr {
                    true_args,
                    false_args,
                    ..
                } => {
                    if true_args
                        .iter()
                        .chain(false_args.iter())
                        .any(|v| k_ids.contains(&v.id))
                    {
                        return false;
                    }
                }
                OpKind::CfSwitch {
                    default_args,
                    cases,
                    ..
                } => {
                    if default_args.iter().any(|v| k_ids.contains(&v.id))
                        || cases
                            .iter()
                            .any(|(_, _, c_args)| c_args.iter().any(|v| k_ids.contains(&v.id)))
                    {
                        return false;
                    }
                }
            }
        }
        if !forwarded_perf_ids.is_empty() {
            return false;
        }
    }
    true
}

/// Collects `Option::None` tag-0 SSA IDs in `effc_fn` (`const_int(0)` or `construct_adt(const_0)`).
///
/// # Arguments
/// * `effc_fn` - Effect-clause [`FunctionSpec`].
/// * `int_consts` - `!hloml.int` constant map.
///
/// # Returns
/// Set of SSA IDs representing `None`.
fn collect_effc_none_ids(effc_fn: &FunctionSpec, int_consts: &BTreeMap<u32, i64>) -> BTreeSet<u32> {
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
fn is_effc_tail_wrapper_op(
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
fn verify_effc_tail_paths(effc_fn: &FunctionSpec, int_consts: &BTreeMap<u32, i64>) -> bool {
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
fn advance_effc_tail_resumed_op(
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
struct ResolvedHandlerSite<'a> {
    /// `(blk_idx, op_idx)` of `hloml.match_with_deep` in the caller.
    site: (usize, usize),
    /// Initial argument [`SsaVal`] passed to `body_fn`.
    init_arg: SsaVal,
    /// Destination result [`SsaVal`] of `hloml.match_with_deep`.
    match_res: SsaVal,
    /// Helper-expanded body [`FunctionSpec`] and its captured environment operands.
    body: (FunctionSpec, Vec<SsaVal>),
    /// Return-clause [`FunctionSpec`] and its captured environment operands.
    retc: (&'a FunctionSpec, Vec<SsaVal>),
    /// Optional exception-clause [`FunctionSpec`] and its captured environment operands.
    exnc: Option<(&'a FunctionSpec, Vec<SsaVal>)>,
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
fn build_clause_trampoline_block(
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
fn clone_single_handler_body_block(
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
fn splice_handler_body_into_caller(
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
fn elide_effect_free_handler(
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
struct EffcCloneTargets {
    /// Performed `!hloml.effect` [`SsaVal`] in caller SSA space.
    eff_val: SsaVal,
    /// Expected result [`MlirType`] of the split `hloml.perform`.
    perf_res_ty: MlirType,
    /// `^resume(%resumed_val)` continuation block ID.
    resume_id: BlockId,
    /// Optional `(exnc_blk_id, exnc_param_ty)` for `hloml.discontinue_deep`.
    exnc_target: Option<(BlockId, MlirType)>,
    /// `(after_match_id, match_res_ty)` for `hloml.raise` inside `effc_fn`.
    after_match: (BlockId, MlirType),
}

/// Outcome of cloning a single operation inside an `effc_fn` basic block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EffcOpCloneStep {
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
fn clone_single_effc_op(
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
fn clone_effc_blocks_for_perform(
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
fn rewrite_performs_to_direct_handler_jumps(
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
fn collect_local_closure_defs(fn_spec: &FunctionSpec) -> BTreeMap<u32, (String, Vec<SsaVal>)> {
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
const fn empty_placeholder_fn() -> FunctionSpec {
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
fn try_fuse_single_match_site(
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
fn emit_inlined_retc_call(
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

/// Runs `--hloml-canonicalize`: local `box_val`/`unbox_val`, `pack_module`/`unpack_module` &
/// tuple/ADT scalar forwarding, 63-bit integer constant folding, and pure dead-code elimination.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Canonicalized [`MlirModuleSpec`].
#[must_use]
pub fn canonicalize_hloml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        forward_local_aggregates(f);
        fold_scalars_and_unbox_in_fn(f);
    }
    out
}

/// Runs the complete `--hloml-opt` mid-end optimization pipeline.
///
/// Executes `coalesce_chained_applies`, `inline_small_intra_unit_calls`, `specialize_modules`,
/// `devirtualize_closures`, `fuse_local_effects`, `sroa_local_refs`, and `unbox_scalars_and_fold`.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Optimized [`MlirModuleSpec`].
#[must_use]
pub fn optimize_hloml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut s0 = module.clone();
    for f in &mut s0.functions {
        coalesce_chained_applies(f);
        forward_local_aggregates(f);
    }
    inline_small_intra_unit_calls(&mut s0);
    let s1 = specialize_modules(&s0);
    let env_captured = collect_env_capturing_closure_callees(&s1.functions);
    let mut s2 = devirtualize_closures(&s1);
    inline_intra_unit_calls_filtered(&mut s2, InlineSiteFilter::PostDevirtualize(&env_captured));
    let s3 = specialize_modules(&s2);
    let s4 = devirtualize_closures(&s3);
    let mut s5 = fuse_local_effects(&s4);
    inline_intra_unit_calls_filtered(&mut s5, InlineSiteFilter::PostDevirtualize(&env_captured));
    let mut s6 = devirtualize_closures(&s5);
    inline_intra_unit_calls_filtered(&mut s6, InlineSiteFilter::PostDevirtualize(&env_captured));
    peel_small_self_recursive_functions(&mut s6);
    let mut s7 = sroa_local_refs(&s6);
    inline_single_call_private_helpers(&mut s7, &env_captured);
    if devirtualize_homogeneous_closure_arrays(&mut s7) {
        inline_intra_unit_calls_filtered(
            &mut s7,
            InlineSiteFilter::PostDevirtualize(&env_captured),
        );
    }
    let mut s8 = unbox_scalars_and_fold(&s7);
    for f in &mut s8.functions {
        forward_local_aggregates(f);
    }
    let mut s9 = unbox_scalars_and_fold(&s8);
    prune_dead_private_functions(&mut s9);
    stack_alloc_locals(&s9)
}

/// Homogeneous closure layout `(callee, arity, num_caps)` shared across every element of a local array.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HomogeneousClosureShape {
    /// Target function symbol bound by every `hloml.make_closure` stored into the array.
    callee: String,
    /// Exact saturation arity recorded on every `hloml.make_closure`.
    arity: usize,
    /// Exact captured environment word count (`operands.len()`) on every `hloml.make_closure`.
    num_caps: usize,
}

/// Pair `(alias_roots, closure_shapes)` scanned across a single [`FunctionSpec`].
type FnClosureShapeScan = (BTreeMap<u32, u32>, BTreeMap<u32, HomogeneousClosureShape>);

/// Module-wide `(arg_types, ret_types)` function signature table.
type HomogeneousFnSigMap = BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)>;

/// Call-site signature and operand bundle `(param_tys, ret_tys, supplied_args, call_res)`.
type ClosureArrayCallSite<'a> = (&'a [MlirType], &'a [MlirType], &'a [SsaVal], SsaVal);

/// Scans `f` for `box_val`/`unbox_val` alias chains and single-function `hloml.make_closure` shapes.
///
/// # Arguments
/// * `f` - Inspected [`FunctionSpec`].
///
/// # Returns
/// Pair `(alias_root, closure_shapes)`.
fn collect_fn_closure_shapes(f: &FunctionSpec) -> FnClosureShapeScan {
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
fn collect_verified_closure_arrays(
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
fn prune_escaping_closure_arrays(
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
fn emit_closure_array_direct_call(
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
fn rewrite_closure_array_applies_in_fn(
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

/// Checks whether `f` contains an effect-handler or exception-try region op.
///
/// # Arguments
/// * `f` - Inspected [`FunctionSpec`].
///
/// # Returns
/// `true` if `f` contains `hloml.match_with_deep`, `hloml.match_with_shallow`, or `hloml.try_region`.
fn fn_has_handler_or_try_op(f: &FunctionSpec) -> bool {
    f.blocks.iter().flat_map(|b| &b.ops).any(|op| {
        matches!(
            op,
            OpKind::Generic { op_name, .. }
                if matches!(
                    op_name.as_str(),
                    "hloml.match_with_deep"
                        | "hloml.match_with_shallow"
                        | "hloml.try_region"
                        | "hloml.push_try_trap"
                )
        )
    })
}

/// Inlines private, non-recursive, environment-free single-call helper functions (`<= 16` blocks,
/// `<= 100` ops) after scalar loop unboxing so helpers containing loops (`energy` in `nbody` or
/// closure-table builders like `build_stage_table`) expose local array shapes in their sole caller.
///
/// # Arguments
/// * `module_spec` - Mutable [`MlirModuleSpec`] to transform in place.
/// * `env_captured` - Closure symbols capturing non-empty environments (preserved out-of-line).
fn inline_single_call_private_helpers(
    module_spec: &mut MlirModuleSpec,
    env_captured: &BTreeSet<String>,
) {
    let mut call_counts: BTreeMap<String, usize> = BTreeMap::new();
    for f in &module_spec.functions {
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::FuncCall { callee, .. } = op {
                    let entry = call_counts.entry(callee.clone()).or_insert(0);
                    *entry = entry.saturating_add(1);
                }
            }
        }
    }
    let call_graph = build_module_call_graph(&module_spec.functions);
    let candidates: BTreeMap<String, FunctionSpec> = module_spec
        .functions
        .iter()
        .filter(|f| {
            f.visibility == SymbolVisibility::Private
                && f.debug.inline_policy != olang_mlir::builder::FunctionInlinePolicy::Never
                && !f.blocks.is_empty()
                && f.blocks.len() <= 16
                && total_ops_in_fn(f) <= 100
                && !f.sym_name.contains("__modspec_")
                && !env_captured.contains(&f.sym_name)
                && call_counts.get(&f.sym_name).copied() == Some(1)
                && !call_graph_reaches(&call_graph, &f.sym_name, &f.sym_name)
                && (fn_contains_generic_op(f, "hloml.float_array_get")
                    || fn_contains_generic_op(f, "hloml.float_array_set")
                    || fn_contains_generic_op(f, "hloml.make_closure"))
                && !fn_has_handler_or_try_op(f)
        })
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();
    if candidates.is_empty() {
        return;
    }

    for f in &mut module_spec.functions {
        let host_sym = f.sym_name.clone();
        while f.blocks.len() <= 24
            && let Some((site, c_args, c_res, callee_fn)) =
                f.blocks.iter().enumerate().find_map(|(b_idx, blk)| {
                    blk.ops.iter().enumerate().find_map(|(o_idx, op)| match op {
                        OpKind::FuncCall {
                            callee,
                            args,
                            results,
                        } if callee != &host_sym => candidates
                            .get(callee)
                            .map(|cf| ((b_idx, o_idx), args.clone(), results.clone(), cf.clone())),
                        OpKind::Generic { .. }
                        | OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::CfSwitch { .. }
                        | OpKind::FuncCall { .. }
                        | OpKind::FuncReturn { .. } => None,
                    })
                })
        {
            clone_and_inline_call_site(f, site, (&c_args, &c_res), &callee_fn);
            fold_pack_unpack_and_box_in_fn(f);
        }
    }
}

/// Runs [`optimize_hloml`] (including [`stack_alloc_locals`]) for full `hloml -> oml` (`-O2`/`-O3`) compilation.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Optimized and stack-promoted [`MlirModuleSpec`].
#[must_use]
pub fn optimize_hloml_for_oml(module: &MlirModuleSpec) -> MlirModuleSpec {
    optimize_hloml(module)
}

/// Compact showcase `hloml` pass pipeline for freestanding `wasm32-unknown-unknown` builds.
///
/// Runs application coalescing, local effect fusion, and scalar unboxing/constant folding.
///
/// # Arguments
/// * `module` - Input [`MlirModuleSpec`] in the `hloml` dialect.
///
/// # Returns
/// Optimized [`MlirModuleSpec`].
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[must_use]
pub(crate) fn optimize_hloml_showcase_wasm(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut s0 = module.clone();
    for f in &mut s0.functions {
        coalesce_chained_applies(f);
    }
    let mut s1 = fuse_local_effects(&s0);
    for f in &mut s1.functions {
        fold_scalars_and_unbox_in_fn(f);
    }
    s1
}
