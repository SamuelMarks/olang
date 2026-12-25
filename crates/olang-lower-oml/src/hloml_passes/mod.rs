// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! High-level `hloml` optimization passes (`specialize`, `devirtualize`, `unbox`, `fuse-effects`).

/// Known-closure devirtualization, chained-apply coalescing, and homogeneous closure-array dispatch.
mod closure_devirt;
/// Scalar/float constant folding, algebraic identities, boxed-int deduplication, and effect-body inlining.
mod const_fold_dce;
/// Local deep/shallow algebraic effect handler classification and zero-fiber SSA block fusion.
mod effect_fusion;
/// CFG aggregate escape analysis, minor-heap to stack promotion, and first-class module specialization.
mod escape_stack_alloc;
/// Call-graph intra-unit inlining, self-recursive loop peeling, and partial-combinator specialization.
mod inliner_and_partials;
/// 63-bit integer arithmetic helpers, loop-carried scalar unboxing, and bounded pure-int loop evaluation.
mod loop_scalar_unbox;

use crate::sroa_refs::block_idx_usize;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BuiltinScalarType;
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

pub use self::closure_devirt::{coalesce_chained_applies, devirtualize_homogeneous_closure_arrays};
use self::const_fold_dce::fold_scalars_and_unbox_in_fn;
pub use self::effect_fusion::{classify_effect_handler_region, fuse_local_effects};
use self::escape_stack_alloc::prune_dead_private_functions;
pub use self::escape_stack_alloc::{
    AggregateEscapeState, analyze_aggregate_escapes, specialize_modules, stack_alloc_locals,
};
use self::inliner_and_partials::{
    InlineSiteFilter, build_module_call_graph, call_graph_reaches, clone_and_inline_call_site,
    collect_env_capturing_closure_callees, fn_contains_generic_op,
    inline_intra_unit_calls_filtered, peel_small_self_recursive_functions, total_ops_in_fn,
};
pub use self::inliner_and_partials::{devirtualize_closures, inline_small_intra_unit_calls};
pub use self::loop_scalar_unbox::{fold_bounded_pure_int_loops, unbox_scalars_and_fold};

pub use crate::sroa_refs::{RefCellId, RefEscapeState, sroa_local_refs};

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
