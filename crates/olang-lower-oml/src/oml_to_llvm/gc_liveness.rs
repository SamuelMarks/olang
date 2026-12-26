// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! CFG GC-root liveness fixed-point analysis, safepoint spill planning, and `tailcc` closure ccc shims.

use super::text_alloc_and_tags::check_tail_position;
use super::text_fn_driver::{
    encode_static_ocaml_string_words, escape_mlir_str_literal, format_llvm_func_gc_attr,
};
use super::{
    ClosureShimSpec, GcLeafAttr, ModuleEmitCtx, format_call_cconv_prefix, format_func_cconv_prefix,
    lower_oml_type_to_llvm_str_with_mode,
};
use crate::hloml_passes::find_attr;
use crate::oml_passes::collect_provable_immediates;
use crate::oml_passes::oml_op_at;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::ocaml_abi::ArbitraryRootBitmap;
use olang_types::ocaml_abi::BlockTag;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Exact GC frametable descriptor entry recorded at a safepoint, GC slow-path, `c_call_gc`, or fiber switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrametableSiteEntry {
    /// 0-based function index within the lowered compilation unit.
    pub fn_index: u32,
    /// 0-based safepoint/call site index within `fn_index`.
    pub site_index: u32,
    /// Total GC stack root slots allocated in `fn_index`'s frame.
    pub num_frame_slots: u32,
    /// Arbitrary-width bitmask where bit `k` is `1` iff frame slot `k` holds a live GC-traced `!oml.value` at this site.
    pub live_root_bitmap: ArbitraryRootBitmap,
}

/// Checks whether an `oml` / `func` operation is a GC safepoint, allocating slow-path, `c_call_gc`, or fiber switch.
///
/// Calls targeting proven [`olang_types::GcLeafStatus::GcLeaf`] intra-module functions (`gc_leaf_fns`) and
/// stack-frame `oml.alloc_stack_block` operations are non-safepoints.
///
/// # Arguments
/// * `op` - Candidate [`OpKind`].
/// * `static_closures` - Map of 0-capture static `oml.alloc_closure` result IDs that emit global constants.
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs (`oml.caml_modify` storing an immediate uses leaf SATB).
///
/// # Returns
/// `true` if `op` may inspect stack roots via the garbage collector or switch continuation stacks.
pub(super) fn is_gc_safepoint_op(
    op: &OpKind,
    static_closures: &BTreeMap<u32, (String, i64)>,
    gc_leaf_fns: &BTreeSet<String>,
    immediates: &BTreeSet<u32>,
) -> bool {
    match op {
        OpKind::FuncCall { callee, .. } => !gc_leaf_fns.contains(callee),
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => match op_name.as_str() {
            "oml.alloc_closure" => !static_closures.contains_key(&oml_op_at(results, 0).id),
            "oml.caml_modify" => !immediates.contains(&oml_op_at(operands, 3).id),
            "oml.direct_call" => {
                !matches!(find_attr(attrs, "callee"), Some(MlirAttr::SymRef(c)) if gc_leaf_fns.contains(c))
            }
            "oml.c_call_noalloc" => matches!(
                find_attr(attrs, "wasm_may_gc"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            ),
            "oml.push_exn_trap" => crate::inline_try::is_inline_cfg_trap_attrs(attrs),
            "oml.wasm_try_call"
            | "oml.poll_safepoint"
            | "oml.alloc_small"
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
            | "oml.reperform_unhandled" => true,
            _ => false,
        },
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    }
}

/// Collects 0-capture `oml.alloc_closure` result SSA IDs whose code symbol and arity are compile-time constants.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to scan.
///
/// # Returns
/// Map from `alloc_closure` result SSA ID to `(code_symbol_name, arity)`.
pub(super) fn collect_static_zero_cap_closures(
    fn_spec: &FunctionSpec,
) -> BTreeMap<u32, (String, i64)> {
    let mut const_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut sym_casts: BTreeMap<u32, String> = BTreeMap::new();
    let mut static_closures: BTreeMap<u32, (String, i64)> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            {
                let res = oml_op_at(results, 0);
                match op_name.as_str() {
                    "arith.constant" => {
                        if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                            const_i64.insert(res.id, *v);
                        }
                    }
                    "builtin.unrealized_conversion_cast" => {
                        if let Some(MlirAttr::Str(sym)) = find_attr(attrs, "sym_name") {
                            sym_casts.insert(res.id, sym.clone());
                        }
                    }
                    "oml.alloc_closure" if operands.len() == 4 => {
                        let code_s = oml_op_at(operands, 2);
                        let ar_s = oml_op_at(operands, 3);
                        if let (Some(sym), Some(&arity)) =
                            (sym_casts.get(&code_s.id), const_i64.get(&ar_s.id))
                        {
                            static_closures.insert(res.id, (sym.clone(), arity));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    static_closures
}

/// Returns `true` when `ty` carries a GC-traced heap block pointer (`!oml.value` or `!oml.fiber`).
///
/// # Arguments
/// * `ty` - Inspected [`MlirType`].
///
/// # Returns
/// `true` for `!oml.value` and `!oml.fiber` (`Cont_tag` continuation blocks).
const fn is_gc_traced_oml_type(ty: MlirType) -> bool {
    matches!(ty, MlirType::Oml(OmlType::Value | OmlType::Fiber))
}

/// Appends candidate GC-traced `!oml.value` / `!oml.fiber` non-branch-argument operand IDs read by `op` into `out`.
///
/// Outgoing branch arguments on [`OpKind::CfBr`] and [`OpKind::CfCondBr`] are filtered separately
/// against successor parameter liveness via [`collect_terminator_live_branch_args`].
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs excluded from pointer tracing.
/// * `out` - Destination set of GC-traced SSA IDs.
pub(super) fn collect_op_traced_uses(
    op: &OpKind,
    immediates: &BTreeSet<u32>,
    out: &mut BTreeSet<u32>,
) {
    let mut record = |v: SsaVal| {
        if is_gc_traced_oml_type(v.ty) && !immediates.contains(&v.id) {
            out.insert(v.id);
        }
    };
    match op {
        OpKind::Generic { operands, .. }
        | OpKind::FuncReturn { operands }
        | OpKind::FuncCall { args: operands, .. } => {
            for &v in operands {
                record(v);
            }
        }
        OpKind::CfCondBr { cond, .. } => {
            record(*cond);
        }
        OpKind::CfSwitch { flag, .. } => {
            record(*flag);
        }
        OpKind::CfBr { .. } => {}
    }
}

/// Appends `!oml.value` branch arguments on `op` whose destination block parameter is live in
/// `live_after_args` into `out`.
///
/// # Arguments
/// * `op` - Terminator [`OpKind`] to inspect.
/// * `fn_spec` - Enclosing `oml` [`FunctionSpec`].
/// * `non_roots` - Immediate and stack-block SSA IDs excluded from pointer tracing.
/// * `live_after_args` - Per-block live sets immediately after block entry parameters are bound.
/// * `out` - Destination set of live `!oml.value` SSA IDs.
pub(super) fn collect_terminator_live_branch_args(
    op: &OpKind,
    fn_spec: &FunctionSpec,
    non_roots: &BTreeSet<u32>,
    live_after_args: &BTreeMap<usize, BTreeSet<u32>>,
    out: &mut BTreeSet<u32>,
) {
    let empty = BTreeSet::new();
    let mut record_edge = |dest_idx: usize, args: &[SsaVal]| {
        let dest_params = fn_spec
            .blocks
            .get(dest_idx)
            .map_or(&[][..], |b| b.args.as_slice());
        let dest_live = live_after_args.get(&dest_idx).unwrap_or(&empty);
        for (idx, &v) in args.iter().enumerate() {
            let param_live = dest_params
                .get(idx)
                .is_none_or(|p| dest_live.contains(&p.id));
            if is_gc_traced_oml_type(v.ty) && !non_roots.contains(&v.id) && param_live {
                out.insert(v.id);
            }
        }
    };
    match op {
        OpKind::CfBr { dest, args } => {
            record_edge(usize::try_from(dest.raw()).unwrap_or(0), args);
        }
        OpKind::CfCondBr {
            true_dest,
            true_args,
            false_dest,
            false_args,
            ..
        } => {
            record_edge(usize::try_from(true_dest.raw()).unwrap_or(0), true_args);
            record_edge(usize::try_from(false_dest.raw()).unwrap_or(0), false_args);
        }
        OpKind::CfSwitch {
            default_dest,
            default_args,
            cases,
            ..
        } => {
            record_edge(
                usize::try_from(default_dest.raw()).unwrap_or(0),
                default_args,
            );
            for (_, c_dest, c_args) in cases {
                record_edge(usize::try_from(c_dest.raw()).unwrap_or(0), c_args);
            }
        }
        OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
    }
}

/// Appends `!oml.value` result IDs defined by `op` into `out`.
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
/// * `out` - Destination set of defined SSA IDs.
pub(super) fn collect_op_defs(op: &OpKind, out: &mut BTreeSet<u32>) {
    match op {
        OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
            for r in results {
                out.insert(r.id);
            }
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => {}
    }
}

/// Map from `oml.alloc_stack_block` SSA ID to optional static `(wosize, tag)` header constants.
pub(super) type StackBlockHdrMap = BTreeMap<u32, (Option<i64>, Option<i64>)>;

/// Collects stack-frame `oml.alloc_stack_block` result IDs and optional static `(opt_wosize, opt_tag)` headers,
/// along with distinct `oml.alloc_double_array` SSA IDs for LLVM alias-scope metadata.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to inspect.
///
/// # Returns
/// Pair `(stack_blocks, distinct_double_allocs)`.
pub(super) fn collect_stack_blocks_and_double_allocs(
    fn_spec: &FunctionSpec,
) -> (StackBlockHdrMap, Vec<u32>) {
    let mut const_i64: BTreeMap<u32, i64> = BTreeMap::new();
    let mut static_hdrs: StackBlockHdrMap = BTreeMap::new();
    let mut stack_blocks = BTreeMap::new();
    let mut double_allocs = Vec::new();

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
                    "arith.constant" => {
                        if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                            const_i64.insert(res_id, *v);
                        }
                    }
                    "builtin.unrealized_conversion_cast" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, c);
                        }
                    }
                    "oml.tag_int" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, (c.wrapping_shl(1)) | 1);
                        }
                    }
                    "oml.untag_int" => {
                        let s0 = oml_op_at(operands, 0).id;
                        if let Some(&c) = const_i64.get(&s0) {
                            const_i64.insert(res_id, c >> 1);
                        }
                    }
                    "llvm.or" => {
                        let s0 = oml_op_at(operands, 0).id;
                        let s1 = oml_op_at(operands, 1).id;
                        if let (Some(&a), Some(&b)) = (const_i64.get(&s0), const_i64.get(&s1)) {
                            const_i64.insert(res_id, a | b);
                        }
                    }
                    "oml.make_header" => {
                        let wo_id = oml_op_at(operands, 0).id;
                        let tag_id = oml_op_at(operands, 1).id;
                        static_hdrs.insert(
                            res_id,
                            (
                                const_i64.get(&wo_id).copied(),
                                const_i64.get(&tag_id).copied(),
                            ),
                        );
                    }
                    "oml.alloc_stack_block" => {
                        let hdr_id = oml_op_at(operands, 0).id;
                        stack_blocks.insert(
                            res_id,
                            static_hdrs.get(&hdr_id).copied().unwrap_or((None, None)),
                        );
                    }
                    "oml.alloc_double_array" => {
                        double_allocs.push(res_id);
                    }
                    _ => {}
                }
            }
        }
    }
    (stack_blocks, double_allocs)
}

/// Per-function backward-dataflow GC root liveness and immediate-representation plan.
pub(super) struct GcLivenessPlan {
    /// Provably `LSB == 1` immediate SSA IDs (`ValueRepKind::ImmediateInt63`).
    pub(super) immediates: BTreeSet<u32>,
    /// Stack-allocated `oml.alloc_stack_block` SSA IDs mapped to `(opt_wosize, opt_tag)`.
    pub(super) stack_blocks: BTreeMap<u32, (Option<i64>, Option<i64>)>,
    /// Distinct `oml.alloc_double_array` SSA IDs in declaration order for LLVM `noalias` metadata.
    pub(super) distinct_double_allocs: Vec<u32>,
    /// Static 0-capture `oml.alloc_closure` result SSA IDs mapped to `(code_sym, arity)`.
    pub(super) static_closures: BTreeMap<u32, (String, i64)>,
    /// Assigned 0-based `%gc_frame` slot (`0..64`) for each safepoint-crossing `!oml.value` SSA ID.
    pub(super) root_slots: BTreeMap<u32, u32>,
    /// Live `!oml.value` SSA IDs at entry of each basic block (`block_idx -> set`).
    pub(super) live_in: BTreeMap<usize, BTreeSet<u32>>,
    /// Exact live `!oml.value` root IDs across `(block_idx, op_idx)` safepoint sites.
    pub(super) live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>>,
}

/// Block-level `(body_uses, op_defs, arg_defs, cfg_successors)` extracted prior to backward liveness.
pub(super) type BlockUseDefSucc = (
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, BTreeSet<u32>>,
    BTreeMap<usize, Vec<usize>>,
);

/// Extracts per-block upward-exposed body uses, op definitions, block-parameter definitions, and CFG successors.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`].
/// * `immediates` - Provably `LSB == 1` immediate SSA IDs.
/// * `unwind_succs` - Per-block implicit inline-`try` exception-unwind `catch_blk` edges.
///
/// # Returns
/// [`BlockUseDefSucc`] tuple.
pub(super) fn compute_block_use_def(
    fn_spec: &FunctionSpec,
    immediates: &BTreeSet<u32>,
    unwind_succs: &BTreeMap<usize, Vec<usize>>,
) -> BlockUseDefSucc {
    let mut block_use = BTreeMap::new();
    let mut block_op_def = BTreeMap::new();
    let mut block_arg_def = BTreeMap::new();
    let mut succs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut arg_defs = BTreeSet::new();
        for a in &blk.args {
            arg_defs.insert(a.id);
        }
        let mut op_defs = BTreeSet::new();
        let mut uses = BTreeSet::new();
        let mut s_vec = unwind_succs.get(&b_idx).cloned().unwrap_or_default();
        for op in &blk.ops {
            let mut op_uses = BTreeSet::new();
            collect_op_traced_uses(op, immediates, &mut op_uses);
            for u in op_uses {
                if !op_defs.contains(&u) {
                    uses.insert(u);
                }
            }
            collect_op_defs(op, &mut op_defs);
            match op {
                OpKind::CfBr { dest, .. } => {
                    s_vec.push(usize::try_from(dest.raw()).unwrap_or(0));
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    s_vec.push(usize::try_from(true_dest.raw()).unwrap_or(0));
                    s_vec.push(usize::try_from(false_dest.raw()).unwrap_or(0));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    s_vec.push(usize::try_from(default_dest.raw()).unwrap_or(0));
                    for (_, c_dest, _) in cases {
                        s_vec.push(usize::try_from(c_dest.raw()).unwrap_or(0));
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
        block_use.insert(b_idx, uses);
        block_op_def.insert(b_idx, op_defs);
        block_arg_def.insert(b_idx, arg_defs);
        succs.insert(b_idx, s_vec);
    }
    (block_use, block_op_def, block_arg_def, succs)
}

/// Computes exact backward-dataflow liveness of GC-traced `!oml.value` roots across all safepoints in `fn_spec`.
///
/// Under [`GcRootLoweringMode::StatepointStackmaps`], `root_slots` is empty because LLVM 23's
/// `RewriteStatepointsForGC` pass materializes stackmap spills directly from `ptr addrspace(1)` SSA liveness.
///
/// # Arguments
/// * `fn_spec` - `oml` [`FunctionSpec`] to analyze.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `gc_leaf_fns` - Intra-module functions proven `GcLeaf`.
///
/// # Returns
/// [`GcLivenessPlan`] with immediate set, stack blocks, root slot assignments, and per-safepoint live sets.
pub(super) fn analyze_gc_liveness(
    fn_spec: &FunctionSpec,
    gc_mode: GcRootLoweringMode,
    gc_leaf_fns: &BTreeSet<String>,
) -> GcLivenessPlan {
    let immediates = collect_provable_immediates(fn_spec);
    let (stack_blocks, distinct_double_allocs) = collect_stack_blocks_and_double_allocs(fn_spec);
    let static_closures = collect_static_zero_cap_closures(fn_spec);
    let has_inline_trap = crate::inline_try::fn_has_inline_cfg_trap(fn_spec);
    if (gc_mode == GcRootLoweringMode::StatepointStackmaps && !has_inline_trap)
        || (gc_mode == GcRootLoweringMode::WasmLinearShadowStack
            && gc_leaf_fns.contains(&fn_spec.sym_name))
    {
        return GcLivenessPlan {
            immediates,
            stack_blocks,
            distinct_double_allocs,
            static_closures,
            root_slots: BTreeMap::new(),
            live_in: BTreeMap::new(),
            live_across_op: BTreeMap::new(),
        };
    }
    let trap_cfg = crate::inline_try::compute_inline_trap_cfg_info(fn_spec);
    let mut non_roots = immediates.clone();
    non_roots.extend(stack_blocks.keys().copied());
    let num_blocks = fn_spec.blocks.len();
    let (block_use, block_op_def, block_arg_def, succs) =
        compute_block_use_def(fn_spec, &non_roots, &trap_cfg.unwind_succs);

    let mut live_after_args: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let mut live_in: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    let mut live_out: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for b_idx in 0..num_blocks {
        live_after_args.insert(b_idx, BTreeSet::new());
        live_in.insert(b_idx, BTreeSet::new());
        live_out.insert(b_idx, BTreeSet::new());
    }
    loop {
        let mut changed = false;
        for (b_idx, blk) in fn_spec.blocks.iter().enumerate().rev() {
            let mut new_out = BTreeSet::new();
            for &s_idx in succs.get(&b_idx).into_iter().flatten() {
                for &v in live_in.get(&s_idx).into_iter().flatten() {
                    new_out.insert(v);
                }
            }
            for op in &blk.ops {
                collect_terminator_live_branch_args(
                    op,
                    fn_spec,
                    &non_roots,
                    &live_after_args,
                    &mut new_out,
                );
            }
            let mut new_after = block_use.get(&b_idx).cloned().unwrap_or_default();
            let op_defs = block_op_def.get(&b_idx);
            for v in &new_out {
                if op_defs.is_none_or(|d| !d.contains(v)) {
                    new_after.insert(*v);
                }
            }
            let arg_defs = block_arg_def.get(&b_idx);
            let new_in: BTreeSet<u32> = new_after
                .iter()
                .copied()
                .filter(|v| arg_defs.is_none_or(|d| !d.contains(v)))
                .collect();
            if live_out.get(&b_idx) != Some(&new_out)
                || live_after_args.get(&b_idx) != Some(&new_after)
            {
                live_out.insert(b_idx, new_out);
                live_after_args.insert(b_idx, new_after);
                live_in.insert(b_idx, new_in);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let (root_slots, live_across_op) = collect_safepoint_root_spills(
        fn_spec,
        &live_out,
        &non_roots,
        &static_closures,
        gc_leaf_fns,
    );

    GcLivenessPlan {
        immediates,
        stack_blocks,
        distinct_double_allocs,
        static_closures,
        root_slots,
        live_in,
        live_across_op,
    }
}

/// Pair `(root_slots, live_across_op)` produced by [`collect_safepoint_root_spills`].
pub(super) type SafepointRootSpills = (BTreeMap<u32, u32>, BTreeMap<(usize, usize), BTreeSet<u32>>);

/// Checks whether `op` at `op_idx` in `ops` is a retired tail-position call (`trap_depth == 0`)
/// that unlinks `CamlDomainState::local_roots` before transferring control to the callee.
///
/// # Arguments
/// * `ops` - Block [`OpKind`] slice.
/// * `op_idx` - 0-based index of `op` in `ops`.
/// * `op` - Candidate [`OpKind`].
/// * `fn_has_exn_trap` - Whether the enclosing function pushes any `oml.push_exn_trap` frames.
///
/// # Returns
/// `true` when the caller frame's `local_roots` entry is already popped prior to `op`.
pub(super) fn is_retired_tail_call_op(
    ops: &[OpKind],
    op_idx: usize,
    op: &OpKind,
    fn_has_exn_trap: bool,
) -> bool {
    if fn_has_exn_trap {
        return false;
    }
    match op {
        OpKind::FuncCall { results, .. } => {
            check_tail_position(ops, op_idx, results.first().copied(), 0) == AttrFlag::Enabled
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            ..
        } => {
            let is_eligible_call = op_name == "oml.direct_call"
                || (op_name == "oml.apply_closure"
                    && (1..=4).contains(&operands.len().saturating_sub(2)));
            is_eligible_call
                && check_tail_position(ops, op_idx, results.first().copied(), 0)
                    == AttrFlag::Enabled
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => false,
    }
}

/// Assigns compact `%gc_frame` slots and computes exact live-across-safepoint root sets.
///
/// # Arguments
/// * `fn_spec` - Canonicalized [`FunctionSpec`].
/// * `live_out` - Per-block live-out root sets.
/// * `non_roots` - Immediate and stack-block SSA IDs excluded from GC root spilling.
/// * `static_closures` - Static 0-capture closure map.
/// * `gc_leaf_fns` - Intra-module `GcLeaf` function symbols.
///
/// # Returns
/// [`SafepointRootSpills`] pair.
pub(super) fn collect_safepoint_root_spills(
    fn_spec: &FunctionSpec,
    live_out: &BTreeMap<usize, BTreeSet<u32>>,
    non_roots: &BTreeSet<u32>,
    static_closures: &BTreeMap<u32, (String, i64)>,
    gc_leaf_fns: &BTreeSet<String>,
) -> SafepointRootSpills {
    let mut live_across_op: BTreeMap<(usize, usize), BTreeSet<u32>> = BTreeMap::new();
    let mut all_spilled_ids: BTreeSet<u32> = BTreeSet::new();
    let fn_has_exn_trap = fn_spec.blocks.iter().any(|b| {
        b.ops.iter().any(|o| {
            matches!(
                o,
                OpKind::Generic { op_name, .. } if op_name == "oml.push_exn_trap"
            )
        })
    });

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let mut cur_live = live_out.get(&b_idx).cloned().unwrap_or_default();
        let mut pending_anchor: BTreeSet<u32> = BTreeSet::new();

        for (op_idx, op) in blk.ops.iter().enumerate().rev() {
            let mut op_defs = BTreeSet::new();
            collect_op_defs(op, &mut op_defs);
            for d in &op_defs {
                cur_live.remove(d);
            }
            if let OpKind::Generic {
                op_name, operands, ..
            } = op
                && op_name == "oml.frametable_anchor"
            {
                for v in operands {
                    if is_gc_traced_oml_type(v.ty) && !non_roots.contains(&v.id) {
                        pending_anchor.insert(v.id);
                    }
                }
            }
            if is_retired_tail_call_op(&blk.ops, op_idx, op, fn_has_exn_trap) {
                pending_anchor.clear();
            } else if is_gc_safepoint_op(op, static_closures, gc_leaf_fns, non_roots) {
                let mut site_roots = cur_live.clone();
                site_roots.extend(pending_anchor.iter().copied());
                pending_anchor.clear();
                if matches!(
                    op,
                    OpKind::Generic { op_name, .. } if op_name == "oml.alloc_closure"
                ) {
                    collect_op_traced_uses(op, non_roots, &mut site_roots);
                }
                for &rid in &site_roots {
                    all_spilled_ids.insert(rid);
                }
                live_across_op.insert((b_idx, op_idx), site_roots);
            }
            collect_op_traced_uses(op, non_roots, &mut cur_live);
        }
    }

    let mut root_slots = BTreeMap::new();
    for (slot_idx, ssa_id) in all_spilled_ids.into_iter().enumerate() {
        root_slots.insert(ssa_id, u32::try_from(slot_idx).unwrap_or(0));
    }
    (root_slots, live_across_op)
}

/// Distinguishes unconditional safepoints from conditional cold `@olang_rt_call_gc` branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SafepointBranchScope {
    /// Safepoint dominates continuation within the block (`active_root_ids` may drop zeroed dead slots).
    Unconditional,
    /// Safepoint sits inside a conditional cold GC slow-path (`active_root_ids` must retain dead slots).
    ConditionalColdPath,
}

/// Coerces an MLIR `llvm` dialect SSA `name` from `from_ty` to `to_ty`, appending conversion ops into `lines`.
///
/// # Arguments
/// * `lines` - Destination MLIR instruction line buffer.
/// * `next_tmp` - Monotonic `%tN` temporary counter.
/// * `name` - Source SSA value `%name`.
/// * `from_ty` - Source MLIR `llvm` dialect type.
/// * `to_ty` - Target MLIR `llvm` dialect type.
///
/// # Returns
/// Textual SSA `%name` of type `to_ty`.
pub(super) fn coerce_llvm_dialect_val(
    lines: &mut Vec<String>,
    next_tmp: &mut u32,
    name: String,
    from_ty: &'static str,
    to_ty: &'static str,
) -> String {
    if from_ty == to_ty {
        return name;
    }
    let mut mint = || {
        let id = *next_tmp;
        *next_tmp = next_tmp.saturating_add(1);
        format!("%t{id}")
    };
    match (from_ty, to_ty) {
        ("!llvm.ptr" | "!llvm.ptr<1>", "i64") => {
            let out = mint();
            lines.push(format!(
                "    {out} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            out
        }
        ("i64", "!llvm.ptr" | "!llvm.ptr<1>") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.inttoptr {name} : i64 to {to_ty}"));
            out
        }
        ("!llvm.ptr", "!llvm.ptr<1>") | ("!llvm.ptr<1>", "!llvm.ptr") => {
            let mid = mint();
            let out = mint();
            lines.push(format!(
                "    {mid} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            lines.push(format!("    {out} = llvm.inttoptr {mid} : i64 to {to_ty}"));
            out
        }
        ("i1" | "i8" | "i32", "i64") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.zext {name} : {from_ty} to i64"));
            out
        }
        ("i1" | "i8" | "i32", "!llvm.ptr" | "!llvm.ptr<1>") => {
            let wide = mint();
            let out = mint();
            lines.push(format!("    {wide} = llvm.zext {name} : {from_ty} to i64"));
            lines.push(format!("    {out} = llvm.inttoptr {wide} : i64 to {to_ty}"));
            out
        }
        ("i64", "i1" | "i8" | "i32") => {
            let out = mint();
            lines.push(format!("    {out} = llvm.trunc {name} : i64 to {to_ty}"));
            out
        }
        ("!llvm.ptr" | "!llvm.ptr<1>", "i1" | "i8" | "i32") => {
            let mid = mint();
            let out = mint();
            lines.push(format!(
                "    {mid} = llvm.ptrtoint {name} : {from_ty} to i64"
            ));
            lines.push(format!("    {out} = llvm.trunc {mid} : i64 to {to_ty}"));
            out
        }
        _ => {
            let out = mint();
            lines.push(format!(
                "    {out} = llvm.bitcast {name} : {from_ty} to {to_ty}"
            ));
            out
        }
    }
}

/// Appends closure capture GEP/load/coercion instructions into `body_lines` and `call_args`.
///
/// # Arguments
/// * `shim` - [`ClosureShimSpec`] descriptor.
/// * `cap_layout` - `(num_caps, rel_env_start)` capture layout pair.
/// * `val_ty` - Boxed value LLVM type string.
/// * `body_lines` - Instruction accumulator.
/// * `next_tmp` - Monotonic SSA temporary counter.
/// * `call_args` - Target call argument accumulator.
pub(super) fn emit_closure_shim_capture_loads(
    shim: &ClosureShimSpec,
    cap_layout: (usize, i64),
    val_ty: &'static str,
    body_lines: &mut Vec<String>,
    next_tmp: &mut u32,
    call_args: &mut Vec<String>,
) {
    let (num_caps, rel_env_start) = cap_layout;
    if num_caps == 0 {
        return;
    }
    let (clos_ptr, ptr_ty) = if val_ty == "!llvm.ptr<1>" {
        (String::from("%arg1"), "!llvm.ptr<1>")
    } else {
        let cp = format!("%t{}", *next_tmp);
        *next_tmp = next_tmp.saturating_add(1);
        body_lines.push(format!("    {cp} = llvm.inttoptr %arg1 : i64 to !llvm.ptr"));
        (cp, "!llvm.ptr")
    };
    for cap_idx in 0..num_caps {
        let ofs = rel_env_start.saturating_add(i64::try_from(cap_idx).unwrap_or(0));
        let (c_ofs, cap_gep, cap_raw) = (
            format!("%t{}", *next_tmp),
            format!("%t{}", next_tmp.saturating_add(1)),
            format!("%t{}", next_tmp.saturating_add(2)),
        );
        *next_tmp = next_tmp.saturating_add(3);
        body_lines.push(format!(
            "    {c_ofs} = llvm.mlir.constant({ofs} : i64) : i64"
        ));
        body_lines.push(format!(
            "    {cap_gep} = llvm.getelementptr {clos_ptr}[{c_ofs}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
        ));
        body_lines.push(format!(
            "    {cap_raw} = llvm.load {cap_gep} : {ptr_ty} -> {val_ty}"
        ));
        let pty = shim
            .params
            .get(cap_idx.saturating_add(1))
            .copied()
            .unwrap_or(val_ty);
        call_args.push(coerce_llvm_dialect_val(
            body_lines, next_tmp, cap_raw, val_ty, pty,
        ));
    }
}

/// Emits a uniform `(domain_state, closure_val, arg_0..arg_{N-1}) -> val_ty` `ccc` closure shim.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `shim` - [`ClosureShimSpec`] descriptor.
/// * `layout` - `(arity, num_caps, rel_env_start)` tuple.
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `val_ty` - Boxed value LLVM type string.
/// * `lf` - Newline character.
pub(super) fn emit_uniform_closure_ccc_shim(
    out: &mut String,
    shim: &ClosureShimSpec,
    layout: (usize, usize, i64),
    gc_mode: GcRootLoweringMode,
    val_ty: &'static str,
    lf: char,
) {
    let (arity, num_caps, rel_env_start) = layout;
    let cc_prefix = format_call_cconv_prefix(shim.target_cconv);
    let mut body_lines = Vec::new();
    let mut next_tmp = 0_u32;
    let mut header_params = Vec::with_capacity(arity.saturating_add(2));
    header_params.push(String::from("%arg0: !llvm.ptr"));
    header_params.push(format!("%arg1: {val_ty}"));
    for a_idx in 0..arity {
        header_params.push(format!("%arg{}: {val_ty}", a_idx.saturating_add(2)));
    }
    let mut call_args = Vec::with_capacity(shim.params.len());
    let ds_pty = shim.params.first().copied().unwrap_or("!llvm.ptr");
    call_args.push(coerce_llvm_dialect_val(
        &mut body_lines,
        &mut next_tmp,
        String::from("%arg0"),
        "!llvm.ptr",
        ds_pty,
    ));
    emit_closure_shim_capture_loads(
        shim,
        (num_caps, rel_env_start),
        val_ty,
        &mut body_lines,
        &mut next_tmp,
        &mut call_args,
    );
    for a_idx in 0..arity {
        let arg_name = format!("%arg{}", a_idx.saturating_add(2));
        let pty = shim
            .params
            .get(1_usize.saturating_add(num_caps).saturating_add(a_idx))
            .copied()
            .unwrap_or(val_ty);
        call_args.push(coerce_llvm_dialect_val(
            &mut body_lines,
            &mut next_tmp,
            arg_name,
            val_ty,
            pty,
        ));
    }
    let rt = shim.ret.unwrap_or(val_ty);
    let gc_attr = format_llvm_func_gc_attr(gc_mode, shim.leaf_status, None);
    let _ = write!(
        out,
        "  llvm.func internal @{}({}) -> {val_ty}{gc_attr} {{{lf}",
        shim.shim_sym,
        header_params.join(", ")
    );
    for line in &body_lines {
        let _ = write!(out, "{line}{lf}");
    }
    let tail_kw = if rt == val_ty { " tail" } else { "" };
    let _ = write!(
        out,
        "    %0 = llvm.call{cc_prefix}{tail_kw} @{}({}) : ({}) -> {rt}{lf}",
        shim.target_sym,
        call_args.join(", "),
        shim.params.join(", ")
    );
    let mut ret_lines = Vec::new();
    let ret_val = coerce_llvm_dialect_val(
        &mut ret_lines,
        &mut next_tmp,
        String::from("%0"),
        rt,
        val_ty,
    );
    for line in &ret_lines {
        let _ = write!(out, "{line}{lf}");
    }
    let _ = write!(out, "    llvm.return {ret_val} : {val_ty}{lf}  }}{lf}");
}

/// Emits synthesized `internal` `ccc`-to-`tailcc` closure and function-pointer shims into `out`.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `lf` - Newline character.
pub(super) fn emit_closure_ccc_shims(
    out: &mut String,
    mctx: &ModuleEmitCtx,
    gc_mode: GcRootLoweringMode,
    lf: char,
) {
    let val_ty = lower_oml_type_to_llvm_str_with_mode(MlirType::Oml(OmlType::Value), gc_mode);
    for shim in mctx.closure_shims.values() {
        if let Some(layout) = shim.uniform_layout {
            emit_uniform_closure_ccc_shim(out, shim, layout, gc_mode, val_ty, lf);
            continue;
        }
        let cc_prefix = format_call_cconv_prefix(shim.target_cconv);
        let is_ocaml_clos = shim.ret.is_some();
        let mut body_lines = Vec::new();
        let mut next_tmp = 0_u32;
        let mut header_params = Vec::with_capacity(shim.params.len());
        let mut call_args = Vec::with_capacity(shim.params.len());
        for (i, &pty) in shim.params.iter().enumerate() {
            let ext_ty = if is_ocaml_clos && i > 0 { val_ty } else { pty };
            let arg_name = format!("%arg{i}");
            header_params.push(format!("{arg_name}: {ext_ty}"));
            call_args.push(coerce_llvm_dialect_val(
                &mut body_lines,
                &mut next_tmp,
                arg_name,
                ext_ty,
                pty,
            ));
        }
        let shim_ret = if is_ocaml_clos {
            Some(val_ty)
        } else {
            shim.ret
        };
        let ret_sig = shim_ret.map_or_else(String::new, |rt| format!(" -> {rt}"));
        let gc_attr = format_llvm_func_gc_attr(gc_mode, shim.leaf_status, None);
        let _ = write!(
            out,
            "  llvm.func internal @{}({}){ret_sig}{gc_attr} {{{lf}",
            shim.shim_sym,
            header_params.join(", ")
        );
        for line in &body_lines {
            let _ = write!(out, "{line}{lf}");
        }
        if let (Some(rt), Some(ext_rt)) = (shim.ret, shim_ret) {
            let tail_kw = if rt == ext_rt { " tail" } else { "" };
            let _ = write!(
                out,
                "    %0 = llvm.call{cc_prefix}{tail_kw} @{}({}) : ({}) -> {rt}{lf}",
                shim.target_sym,
                call_args.join(", "),
                shim.params.join(", ")
            );
            let mut ret_lines = Vec::new();
            let ret_val = coerce_llvm_dialect_val(
                &mut ret_lines,
                &mut next_tmp,
                String::from("%0"),
                rt,
                ext_rt,
            );
            for line in &ret_lines {
                let _ = write!(out, "{line}{lf}");
            }
            let _ = write!(out, "    llvm.return {ret_val} : {ext_rt}{lf}");
        } else {
            let _ = write!(
                out,
                "    llvm.call{cc_prefix} tail @{}({}) : ({}) -> (){lf}    llvm.return{lf}",
                shim.target_sym,
                call_args.join(", "),
                shim.params.join(", ")
            );
        }
        let _ = write!(out, "  }}{lf}");
    }
}

/// Emits module-level static strings, inline method cache globals, external globals, and extern declarations.
///
/// # Arguments
/// * `out` - Output MLIR buffer.
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `lf` - Newline character.
pub(super) fn emit_module_globals_and_externs(
    out: &mut String,
    mctx: &mut ModuleEmitCtx,
    gc_mode: GcRootLoweringMode,
    lf: char,
) {
    for (ssym, stext) in &mctx.string_globals {
        let swords = encode_static_ocaml_string_words(stext.as_bytes());
        let slen = swords.len();
        let scsv: Vec<String> = swords.iter().map(ToString::to_string).collect();
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{ssym}(dense<[{}]> : tensor<{slen}xi64>) {{addr_space = 0 : i32}} : !llvm.array<{slen} x i64>{lf}",
            scsv.join(", ")
        );
    }

    for mcsym in &mctx.method_cache_globals {
        let _ = write!(
            out,
            "  llvm.mlir.global internal @{mcsym}(dense<[0, 0]> : tensor<2xi64>) {{addr_space = 0 : i32}} : !llvm.array<2 x i64>{lf}"
        );
    }

    let clos_hdr_word = (2_i64 << 10) | (3_i64 << 8) | i64::from(BlockTag::Closure.to_byte());
    for (csym, code_sym, arity) in &mctx.static_closures {
        let closinfo = (*arity << 1) | 1;
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{csym}() {{addr_space = 0 : i32, alignment = 8 : i64}} : !llvm.struct<(i64, !llvm.ptr, i64)> {{{lf}    %0 = llvm.mlir.constant({clos_hdr_word} : i64) : i64{lf}    %1 = llvm.mlir.addressof @{code_sym} : !llvm.ptr{lf}    %2 = llvm.mlir.constant({closinfo} : i64) : i64{lf}    %3 = llvm.mlir.zero : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %4 = llvm.insertvalue %0, %3[0] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %5 = llvm.insertvalue %1, %4[1] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    %6 = llvm.insertvalue %2, %5[2] : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}    llvm.return %6 : !llvm.struct<(i64, !llvm.ptr, i64)>{lf}  }}{lf}"
        );
    }
    emit_static_vtable_globals(out, &mctx.vtable_globals, lf);

    if mctx.extern_globals.remove("__olang_oo_id_block") {
        let _ = write!(
            out,
            "  llvm.mlir.global linkonce @__olang_oo_id_block(dense<[1024, 3000000003]> : tensor<2xi64>) {{addr_space = 0 : i32}} : !llvm.array<2 x i64>{lf}"
        );
    }

    for gsym in &mctx.extern_globals {
        if mctx.extern_fns.contains_key(gsym) {
            continue;
        }
        let _ = write!(
            out,
            "  llvm.mlir.global external @{gsym}() {{addr_space = 0 : i32}} : i64{lf}"
        );
    }

    for (esym, sig) in mctx
        .extern_fn_order
        .iter()
        .filter_map(|s| mctx.extern_fns.get(s).map(|sig| (s, sig)))
    {
        let ret_s = sig.ret.map_or_else(String::new, |rt| format!(" -> {rt}"));
        let mut passthrough_items: Vec<String> = Vec::new();
        if gc_mode == GcRootLoweringMode::StatepointStackmaps && sig.leaf == GcLeafAttr::LeafNoGc {
            passthrough_items.push(String::from("\"gc-leaf-function\""));
        }
        if esym == "olang_rt_arch_setjmp" {
            passthrough_items.push(String::from("\"returns_twice\""));
        }
        if let Some((imp_mod, imp_name)) = &sig.wasm_import {
            let em = escape_mlir_str_literal(imp_mod);
            let en = escape_mlir_str_literal(imp_name);
            passthrough_items.push(format!("[\"wasm-import-module\", \"{em}\"]"));
            passthrough_items.push(format!("[\"wasm-import-name\", \"{en}\"]"));
        }
        let ext_attr = if passthrough_items.is_empty() {
            String::new()
        } else {
            format!(
                " attributes {{passthrough = [{}]}}",
                passthrough_items.join(", ")
            )
        };
        let cc_str = format_func_cconv_prefix(sig.cconv);
        let _ = write!(
            out,
            "  llvm.func {cc_str}@{esym}({}){ret_s}{ext_attr}{lf}",
            sig.params.join(", ")
        );
    }
}

/// Emits static read-only `llvm.mlir.global internal constant @__olang_vtable_*` dispatch tables.
///
/// # Arguments
/// * `out` - Destination MLIR `llvm`-dialect text buffer.
/// * `vtable_globals` - Map `vtable_sym -> [(static_clos_sym, tag_hash)]` sorted by `tag_hash`.
/// * `lf` - Newline character.
pub(super) fn emit_static_vtable_globals(
    out: &mut String,
    vtable_globals: &BTreeMap<String, Vec<(String, i64)>>,
    lf: char,
) {
    for (vsym, entries) in vtable_globals {
        let m_cnt = i64::try_from(entries.len()).unwrap_or(0);
        let wosize = 2_i64.saturating_add(m_cnt.saturating_mul(2));
        let hdr_word = (wosize << 10) | (3_i64 << 8);
        let tagged_mc = (m_cnt << 1) | 1;
        let mut field_tys = vec!["i64", "i64", "i64"];
        for _ in entries {
            field_tys.push("!llvm.ptr");
            field_tys.push("i64");
        }
        let struct_ty = format!("!llvm.struct<({})>", field_tys.join(", "));
        let _ = write!(
            out,
            "  llvm.mlir.global internal constant @{vsym}() {{addr_space = 0 : i32, alignment = 8 : i64}} : {struct_ty} {{{lf}"
        );
        let _ = write!(
            out,
            "    %h = llvm.mlir.constant({hdr_word} : i64) : i64{lf}    %mc = llvm.mlir.constant({tagged_mc} : i64) : i64{lf}    %r0 = llvm.mlir.constant(1 : i64) : i64{lf}    %c8 = llvm.mlir.constant(8 : i64) : i64{lf}    %s0 = llvm.mlir.zero : {struct_ty}{lf}    %s1 = llvm.insertvalue %h, %s0[0] : {struct_ty}{lf}    %s2 = llvm.insertvalue %mc, %s1[1] : {struct_ty}{lf}    %s3 = llvm.insertvalue %r0, %s2[2] : {struct_ty}{lf}"
        );
        let mut prev_s = String::from("%s3");
        for (idx, (clos_sym, tag_hash)) in entries.iter().enumerate() {
            let slot_cl = 3_usize.saturating_add(idx.saturating_mul(2));
            let slot_tg = slot_cl.saturating_add(1);
            let tagged_hash = (*tag_hash << 1) | 1;
            let s_cl = format!("%sa{idx}");
            let s_tg = format!("%sb{idx}");
            let _ = write!(
                out,
                "    %b{idx} = llvm.mlir.addressof @{clos_sym} : !llvm.ptr{lf}    %p{idx} = llvm.getelementptr %b{idx}[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8{lf}    %t{idx} = llvm.mlir.constant({tagged_hash} : i64) : i64{lf}    {s_cl} = llvm.insertvalue %p{idx}, {prev_s}[{slot_cl}] : {struct_ty}{lf}    {s_tg} = llvm.insertvalue %t{idx}, {s_cl}[{slot_tg}] : {struct_ty}{lf}"
            );
            prev_s = s_tg;
        }
        let _ = write!(out, "    llvm.return {prev_s} : {struct_ty}{lf}  }}{lf}");
    }
}
