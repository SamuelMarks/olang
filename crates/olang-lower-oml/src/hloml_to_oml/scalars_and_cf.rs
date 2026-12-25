// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Switch/passthrough lowering, RPO block ordering, entry domain binding, and `convert_hloml_to_oml` driver.

use super::arrays_and_floats::lower_generic_op;
use super::blocks_and_globals::emit_i64_ne;
use super::{
    CustomIntKind, ExtraExternDeclMap, FnLowerState, PendingEntryBox, cast_type,
    collect_boxed_val_uses, emit_box_float, emit_header_tag, emit_llvm_i64_binop,
    emit_symbol_c_ptr, ensure_oml_value, function_needs_prologue_safepoint, lower_type_to_oml,
    lower_unboxed_worker_type_to_oml,
};
use crate::hloml_passes::find_attr;
use crate::showcase_emit::sanitize_unit_symbol as sanitize_frametable_unit;
use olang_error::OlangResult;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleBuilder;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Lowers `switch_int`, `switch_tag`, `box_val`, `unbox_val`, and already-lowered passthrough ops.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_switch_and_passthrough_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.switch_int" | "hloml.switch_tag" => {
            let res_ty = results
                .first()
                .map_or(MlirType::Builtin(BuiltinScalarType::I64), |r| {
                    lower_type_to_oml(r.ty)
                });
            if res_ty == i1_ty {
                if op_name == "hloml.switch_int"
                    && let Some(flag_i1) = operands
                        .first()
                        .and_then(|s0| state.raw_i1_map.get(&s0.id))
                        .copied()
                {
                    bind1(state, flag_i1);
                } else {
                    let scrut = state.op_oml(fb, operands, 0);
                    let raw = fb.oml().untag_int(scrut);
                    let z0 = fb.arith_const_i64(0);
                    let flag = emit_i64_ne(fb, raw, z0);
                    bind1(state, flag);
                }
            } else {
                let scrut = state.op_oml(fb, operands, 0);
                let raw = if op_name == "hloml.switch_tag" {
                    let is_imm = fb.oml().is_immediate(scrut);
                    let (imm_b, _) = fb.create_block(&[]);
                    let (blk_b, _) = fb.create_block(&[]);
                    let (join_b, join_args) =
                        fb.create_block(&[MlirType::Builtin(BuiltinScalarType::I64)]);
                    fb.cf_cond_br(is_imm, imm_b, &[], blk_b, &[]);
                    fb.switch_to_block(imm_b)?;
                    let u_imm = fb.oml().untag_int(scrut);
                    fb.cf_br(join_b, &[u_imm]);
                    fb.switch_to_block(blk_b)?;
                    let h_tag = emit_header_tag(fb, scrut);
                    fb.cf_br(join_b, &[h_tag]);
                    fb.switch_to_block(join_b)?;
                    join_args.first().copied().unwrap_or(u_imm)
                } else {
                    fb.oml().untag_int(scrut)
                };
                bind1(state, cast_type(fb, raw, res_ty));
            }
        }
        "hloml.box_val" | "hloml.unbox_val" => {
            let src = state.op_val(fb, operands, 0);
            let _ = results.first().map(|r0| {
                let tgt = lower_type_to_oml(r0.ty);
                let out = if tgt == val_ty {
                    ensure_oml_value(fb, src)
                } else {
                    cast_type(fb, src, tgt)
                };
                state.val_map.insert(r0.id, out)
            });
        }
        _ => {
            let mut mapped_ops = Vec::with_capacity(operands.len());
            for &o in operands {
                mapped_ops.push(state.get_val(fb, o));
            }
            let mapped_res_tys: Vec<MlirType> =
                results.iter().map(|r| lower_type_to_oml(r.ty)).collect();
            let minted = fb.emit_op_multi(op_name, &mapped_ops, attrs.to_vec(), &mapped_res_tys);
            for (src_r, dst_r) in results.iter().zip(minted) {
                state.val_map.insert(src_r.id, dst_r);
            }
        }
    }
    Ok(())
}

/// Lowers a single `func.func` from `hloml` into `oml`, threading `%domain: !oml.domain_state`
/// and inserting `oml.poll_safepoint(%domain)` at allocating prologues and CFG loop backedges.
///
/// # Arguments
/// * `fn_spec` - Source [`FunctionSpec`].
/// * `threaded_callees` - Module functions accepting a prepended `!oml.domain_state` argument.
/// * `fn_hloml_arities` - Module function `hloml` parameter counts (excluding `%domain`).
///
/// # Returns
/// Lowered `oml` [`FunctionSpec`].
/// Marks lowered `!oml.value` block parameters originating from `hloml` scalar immediate types
/// (`Int`, `Bool`, `Char`, `Unit`) with `LSB == 1` (`w | 1`) before any safepoint so downstream
/// `oml` parity analysis (`ValueRepKind::ImmediateInt63`) excludes them from GC root spilling.
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `b_idx` - Source basic block index (`0` for entry block).
/// * `src_blk` - Original `hloml` [`olang_mlir::builder::BlockSpec`].
pub(super) fn mark_immediate_block_args(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    b_idx: usize,
    src_blk: &olang_mlir::builder::BlockSpec,
) {
    if b_idx > 0
        && matches!(
            src_blk.ops.as_slice(),
            [OpKind::FuncReturn { .. } | OpKind::CfBr { .. }]
        )
    {
        return;
    }
    let src_args = &src_blk.args;
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let val_ty = MlirType::Oml(OmlType::Value);
    for &src_a in src_args {
        if matches!(
            src_a.ty,
            MlirType::Hloml(HlomlType::Int | HlomlType::Bool | HlomlType::Char | HlomlType::Unit)
        ) {
            let dst_a = state.val_map.get(&src_a.id).copied().unwrap_or(SsaVal {
                id: src_a.id,
                ty: val_ty,
            });
            let w = cast_type(fb, dst_a, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let odd_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, w, c1);
            state.val_map.insert(src_a.id, cast_type(fb, odd_w, val_ty));
        }
    }
}

/// Extracts the exported `WebAssembly` symbol name if `fn_spec` carries `wasm_export_name = "..."`.
///
/// # Arguments
/// * `fn_spec` - Inspected `hloml` or `oml` [`FunctionSpec`].
///
/// # Returns
/// `Some(export_name)` if `fn_spec` is a synthesized `[@@wasm_export]` C-ABI wrapper.
pub(crate) fn fn_wasm_export_name(fn_spec: &FunctionSpec) -> Option<String> {
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic { attrs, .. } = op
                && let Some(MlirAttr::Str(s)) = find_attr(attrs, "wasm_export_name")
            {
                return Some(s.clone());
            }
        }
    }
    None
}

/// Resolves `%domain: !oml.domain_state` and entry parameter offset for [`lower_function_to_oml`].
///
/// Synthesized `[@@wasm_export]` C-ABI wrappers preserve their exact C-ABI parameter list
/// (`param_offset = 0`) and obtain `%domain` via `oml.c_call_noalloc(@caml_domain_state_ptr)`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`] positioned at `BlockId::ENTRY`.
/// * `entry_args` - Lowered entry block formal arguments.
/// * `has_leading_domain` - Whether `fn_spec` already declared a leading `!oml.domain_state` parameter.
/// * `wasm_export_opt` - Optional `[@@wasm_export]` symbol name.
///
/// # Returns
/// Pair `(domain_ssa, param_offset)`.
pub(super) fn prepare_oml_entry_domain(
    fb: &mut FunctionBuilder,
    entry_args: &[SsaVal],
    has_leading_domain: bool,
    wasm_export_opt: Option<String>,
) -> (SsaVal, usize) {
    if let Some(exp_name) = wasm_export_opt {
        let fn_p = emit_symbol_c_ptr(fb, "caml_domain_state_ptr");
        let ds = fb.emit_op1(
            "oml.c_call_noalloc",
            &[fn_p],
            vec![(String::from("wasm_export_name"), MlirAttr::Str(exp_name))],
            MlirType::Oml(OmlType::DomainState),
        );
        return (ds, 0);
    }
    let ds = entry_args.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    });
    (ds, usize::from(!has_leading_domain))
}

/// Lowers a single `hloml` [`FunctionSpec`] into an `oml` [`FunctionSpec`] plus any synthesized
/// external `@*$unboxed` declarations required by cross-module `unboxed_abi` calls.
///
/// # Arguments
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
/// * `threaded_callees` - Callees receiving a prepended `!oml.domain_state` parameter.
/// * `fn_hloml_arities` - Map from symbol name to `hloml` parameter count.
///
/// # Returns
/// Pair `(lowered_fn_spec, extra_extern_decls)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block construction.
pub(super) fn lower_function_to_oml(
    fn_spec: &FunctionSpec,
    threaded_callees: &BTreeSet<String>,
    fn_hloml_arities: &BTreeMap<String, usize>,
) -> OlangResult<(FunctionSpec, ExtraExternDeclMap)> {
    let is_unboxed_worker = fn_spec.sym_name.ends_with("$unboxed");
    let map_boundary_ty = |t: MlirType| -> MlirType {
        if is_unboxed_worker {
            lower_unboxed_worker_type_to_oml(t)
        } else {
            lower_type_to_oml(t)
        }
    };
    let has_leading_domain = fn_spec
        .arg_types
        .first()
        .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));
    let wasm_export_opt = fn_wasm_export_name(fn_spec);

    let mut lowered_arg_types = Vec::with_capacity(fn_spec.arg_types.len().saturating_add(1));
    if !has_leading_domain && wasm_export_opt.is_none() {
        lowered_arg_types.push(MlirType::Oml(OmlType::DomainState));
    }
    for &aty in &fn_spec.arg_types {
        lowered_arg_types.push(map_boundary_ty(aty));
    }
    let lowered_ret_types: Vec<MlirType> = fn_spec
        .ret_types
        .iter()
        .map(|&r| map_boundary_ty(r))
        .collect();

    if fn_spec.blocks.is_empty() {
        return Ok((
            FunctionSpec {
                sym_name: fn_spec.sym_name.clone(),
                visibility: fn_spec.visibility,
                arg_types: lowered_arg_types,
                ret_types: lowered_ret_types,
                blocks: Vec::new(),
                num_ssa_vals: 0,
                debug: fn_spec.debug.clone(),
            },
            BTreeMap::new(),
        ));
    }

    let mut fb = FunctionBuilder::new(
        fn_spec.sym_name.clone(),
        fn_spec.visibility,
        &lowered_arg_types,
        &lowered_ret_types,
    );
    if let Some(ref floc) = fn_spec.debug.fn_loc {
        fb.set_fn_loc(floc.clone());
    }
    let entry_args = fb.entry_args().to_vec();
    let (domain, param_offset) =
        prepare_oml_entry_domain(&mut fb, &entry_args, has_leading_domain, wasm_export_opt);

    let (val_map, raw_f64_map, pending_entry_boxes, block_map) = bind_oml_entry_and_cfg_blocks(
        &mut fb,
        fn_spec,
        &entry_args,
        param_offset,
        is_unboxed_worker,
    );

    let boxed_uses = collect_boxed_val_uses(fn_spec);
    let needs_prologue_poll = function_needs_prologue_safepoint(fn_spec, &boxed_uses);
    let mut state = FnLowerState {
        fn_sym: sanitize_frametable_unit(&fn_spec.sym_name),
        domain,
        val_map,
        raw_f64_map,
        raw_custom_int_map: BTreeMap::new(),
        raw_i1_map: BTreeMap::new(),
        extra_extern_decls: BTreeMap::new(),
        boxed_uses,
        block_map,
        const_i64: BTreeMap::new(),
        const_hloml_int: BTreeMap::new(),
        atomic_locs: BTreeMap::new(),
        inline_slot_counter: 0,
        threaded_callees: threaded_callees.clone(),
        fn_hloml_arities: fn_hloml_arities.clone(),
    };

    let lower_res = lower_all_fn_blocks(
        &mut state,
        &mut fb,
        fn_spec,
        &lowered_ret_types,
        needs_prologue_poll,
        &pending_entry_boxes,
    );
    lower_res?;
    propagate_lowered_debug_vars(&state, &mut fb, &fn_spec.debug.variables);
    let mut lowered = fb.finish();
    lowered.debug.inline_policy = fn_spec.debug.inline_policy;
    reorder_blocks_rpo(&mut lowered);
    Ok((lowered, state.extra_extern_decls))
}

/// Remaps `hloml` [`olang_mlir::builder::MlirDebugVar`] SSA bindings onto lowered `oml` SSA values in `fb`.
///
/// # Arguments
/// * `state` - Completed [`FnLowerState`].
/// * `fb` - Target `oml` [`FunctionBuilder`].
/// * `variables` - Source `hloml` [`olang_mlir::builder::MlirDebugVar`] slice.
pub(super) fn propagate_lowered_debug_vars(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    variables: &[olang_mlir::builder::MlirDebugVar],
) {
    for var in variables {
        let mapped_id = state
            .val_map
            .get(&var.ssa_id)
            .or_else(|| state.raw_f64_map.get(&var.ssa_id))
            .or_else(|| state.raw_i1_map.get(&var.ssa_id))
            .map(|v| v.id)
            .or_else(|| state.raw_custom_int_map.get(&var.ssa_id).map(|(_, v)| v.id));
        if let Some(mid) = mapped_id {
            fb.record_debug_var(olang_mlir::builder::MlirDebugVar {
                name: var.name.clone(),
                ssa_id: mid,
                kind: var.kind,
                line: var.line,
                col: var.col,
            });
        }
    }
}

/// Initial value, raw-`f64`, pending-entry-box, and block ID tables built at `lower_function_to_oml` setup.
pub(super) type EntryAndCfgBlockMaps = (
    BTreeMap<u32, SsaVal>,
    BTreeMap<u32, SsaVal>,
    Vec<PendingEntryBox>,
    BTreeMap<u32, BlockId>,
);

/// Creates non-entry `oml` CFG blocks and maps entry/block parameters into initial SSA tables.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
/// * `entry_args` - Lowered entry block formal [`SsaVal`]s.
/// * `param_offset` - Offset of the first OCaml parameter in `entry_args`.
/// * `is_unboxed_worker` - Whether `fn_spec` uses the `@*$unboxed` scalar boundary ABI.
///
/// # Returns
/// [`EntryAndCfgBlockMaps`] tuple `(val_map, raw_f64_map, pending_entry_boxes, block_map)`.
pub(super) fn bind_oml_entry_and_cfg_blocks(
    fb: &mut FunctionBuilder,
    fn_spec: &FunctionSpec,
    entry_args: &[SsaVal],
    param_offset: usize,
    is_unboxed_worker: bool,
) -> EntryAndCfgBlockMaps {
    let mut val_map = BTreeMap::new();
    let mut raw_f64_map = BTreeMap::new();
    let mut pending_entry_boxes: Vec<PendingEntryBox> = Vec::new();
    for (idx, &src_arg) in fn_spec
        .blocks
        .first()
        .into_iter()
        .flat_map(|b| &b.args)
        .enumerate()
    {
        if let Some(&dst_arg) = entry_args.get(idx.saturating_add(param_offset)) {
            if is_unboxed_worker && src_arg.ty == MlirType::Hloml(HlomlType::Float) {
                raw_f64_map.insert(src_arg.id, dst_arg);
                pending_entry_boxes.push(PendingEntryBox::Float(src_arg.id, dst_arg));
            } else if is_unboxed_worker && let Some(kind) = CustomIntKind::from_hloml_ty(src_arg.ty)
            {
                pending_entry_boxes.push(PendingEntryBox::CustomInt(src_arg.id, kind, dst_arg));
            } else {
                val_map.insert(src_arg.id, dst_arg);
            }
        }
    }

    let mut block_map = BTreeMap::new();
    block_map.insert(0, BlockId::ENTRY);
    for (b_idx, src_blk) in fn_spec.blocks.iter().enumerate().skip(1) {
        let mapped_tys: Vec<MlirType> = src_blk
            .args
            .iter()
            .map(|a| lower_type_to_oml(a.ty))
            .collect();
        let (new_bid, new_args) = fb.create_block(&mapped_tys);
        for (&src_a, &dst_a) in src_blk.args.iter().zip(new_args.iter()) {
            val_map.insert(src_a.id, dst_a);
        }
        block_map.insert(u32::try_from(b_idx).unwrap_or(0), new_bid);
    }
    (val_map, raw_f64_map, pending_entry_boxes, block_map)
}

/// Lowers every basic block of `fn_spec` into `fb`, emitting any prologue safepoint and lazy entry boxes.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_spec` - Source `hloml` [`FunctionSpec`].
/// * `lowered_ret_types` - Lowered return [`MlirType`] slice.
/// * `needs_prologue_poll` - Whether block `0` requires `oml.poll_safepoint`.
/// * `pending_entry_boxes` - Entry scalar parameters of `@*$unboxed` workers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_all_fn_blocks(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    fn_spec: &FunctionSpec,
    lowered_ret_types: &[MlirType],
    needs_prologue_poll: bool,
    pending_entry_boxes: &[PendingEntryBox],
) -> OlangResult<()> {
    let domain = state.domain;
    for (b_idx, src_blk) in fn_spec.blocks.iter().enumerate() {
        let src_bid_u32 = u32::try_from(b_idx).unwrap_or(0);
        let dst_bid = state
            .block_map
            .get(&src_bid_u32)
            .copied()
            .unwrap_or(BlockId::ENTRY);
        fb.switch_to_block(dst_bid)?;
        mark_immediate_block_args(state, fb, b_idx, src_blk);

        if b_idx == 0 && needs_prologue_poll {
            fb.oml().poll_safepoint(domain);
        }
        if b_idx == 0 {
            let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
            for item in pending_entry_boxes {
                match *item {
                    PendingEntryBox::Float(arg_id, raw_f) => {
                        if state.boxed_uses.contains(&arg_id) {
                            let boxed = emit_box_float(fb, domain, raw_f);
                            state.val_map.insert(arg_id, boxed);
                        }
                    }
                    PendingEntryBox::CustomInt(arg_id, kind, raw_arg) => {
                        let raw_i64 = if raw_arg.ty == MlirType::Builtin(BuiltinScalarType::I32) {
                            fb.emit_op1("llvm.sext", &[raw_arg], Vec::new(), i64_ty)
                        } else {
                            cast_type(fb, raw_arg, i64_ty)
                        };
                        state.raw_custom_int_map.insert(arg_id, (kind, raw_i64));
                        if state.boxed_uses.contains(&arg_id) {
                            let blk = state.alloc_custom_int_block(fb, kind, raw_i64);
                            state.val_map.insert(arg_id, blk);
                        }
                    }
                }
            }
        }

        for (o_idx, op) in src_blk.ops.iter().enumerate() {
            let op_u32 = u32::try_from(o_idx).unwrap_or(0);
            let op_loc = match op {
                OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => results
                    .first()
                    .and_then(|r| fn_spec.debug.ssa_locs.get(&r.id)),
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => None,
            }
            .or_else(|| fn_spec.debug.op_locs.get(&(src_bid_u32, op_u32)))
            .or(fn_spec.debug.fn_loc.as_ref())
            .cloned();
            let _ = fb.set_current_loc(op_loc);
            lower_single_op_in_block(state, fb, src_bid_u32, lowered_ret_types, op)?;
        }
    }
    Ok(())
}

/// Depth-first postorder CFG walk from `blk_idx` collecting block indices into `postorder`.
///
/// # Arguments
/// * `blk_idx` - Current 0-based block index.
/// * `blocks` - Enclosing block slice.
/// * `visited` - Visited block index set.
/// * `postorder` - Output postorder index list.
pub(super) fn dfs_postorder(
    blk_idx: usize,
    blocks: &[olang_mlir::builder::BlockSpec],
    visited: &mut BTreeSet<usize>,
    postorder: &mut Vec<usize>,
) {
    if !visited.insert(blk_idx) {
        return;
    }
    for op in blocks.get(blk_idx).into_iter().flat_map(|b| &b.ops) {
        match op {
            OpKind::CfBr { dest, .. } => {
                let next = usize::try_from(dest.raw()).unwrap_or(0);
                dfs_postorder(next, blocks, visited, postorder);
            }
            OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            } => {
                let t_next = usize::try_from(true_dest.raw()).unwrap_or(0);
                let f_next = usize::try_from(false_dest.raw()).unwrap_or(0);
                dfs_postorder(t_next, blocks, visited, postorder);
                dfs_postorder(f_next, blocks, visited, postorder);
            }
            OpKind::CfSwitch {
                default_dest,
                cases,
                ..
            } => {
                let d_next = usize::try_from(default_dest.raw()).unwrap_or(0);
                dfs_postorder(d_next, blocks, visited, postorder);
                for (_, c_dest, _) in cases {
                    let c_next = usize::try_from(c_dest.raw()).unwrap_or(0);
                    dfs_postorder(c_next, blocks, visited, postorder);
                }
            }
            OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
        }
    }
    postorder.push(blk_idx);
}

/// Reorders `fn_spec.blocks` into reverse postorder from entry block `0` so dominating split blocks
/// always precede dominated blocks during single-pass MLIR materialization.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to reorder in place.
pub(super) fn reorder_blocks_rpo(fn_spec: &mut FunctionSpec) {
    let num_blocks = fn_spec.blocks.len();
    if num_blocks <= 1 {
        return;
    }
    let mut visited = BTreeSet::new();
    let mut order = Vec::with_capacity(num_blocks);
    dfs_postorder(0, &fn_spec.blocks, &mut visited, &mut order);
    order.reverse();
    for idx in 0..num_blocks {
        if !visited.contains(&idx) {
            order.push(idx);
        }
    }
    let mut old_to_new: BTreeMap<u32, BlockId> = BTreeMap::new();
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new.insert(
            u32::try_from(old_idx).unwrap_or(0),
            BlockId::new(u32::try_from(new_idx).unwrap_or(0)),
        );
    }
    let mut old_map: BTreeMap<usize, olang_mlir::builder::BlockSpec> =
        fn_spec.blocks.drain(..).enumerate().collect();
    let mut new_blocks: Vec<olang_mlir::builder::BlockSpec> = order
        .into_iter()
        .filter_map(|old_idx| old_map.remove(&old_idx))
        .collect();
    for blk in &mut new_blocks {
        for op in &mut blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => {
                    *dest = old_to_new.get(&dest.raw()).copied().unwrap_or(*dest);
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    *true_dest = old_to_new
                        .get(&true_dest.raw())
                        .copied()
                        .unwrap_or(*true_dest);
                    *false_dest = old_to_new
                        .get(&false_dest.raw())
                        .copied()
                        .unwrap_or(*false_dest);
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    *default_dest = old_to_new
                        .get(&default_dest.raw())
                        .copied()
                        .unwrap_or(*default_dest);
                    for (_, c_dest, _) in cases {
                        *c_dest = old_to_new.get(&c_dest.raw()).copied().unwrap_or(*c_dest);
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    if !fn_spec.debug.op_locs.is_empty() {
        let prev_locs = std::mem::take(&mut fn_spec.debug.op_locs);
        for ((old_b, op_i), loc) in prev_locs {
            let _ = old_to_new.get(&old_b).map(|&new_b| {
                fn_spec.debug.op_locs.insert((new_b.raw(), op_i), loc);
            });
        }
    }
    fn_spec.blocks = new_blocks;
}

/// Lowers one [`OpKind`] statement inside block `src_bid_u32` during `hloml -> oml` function lowering.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_bid_u32` - Source basic-block index (used to detect loop backedges).
/// * `lowered_ret_types` - Lowered return [`MlirType`] slice of the enclosing function.
/// * `op` - Source [`OpKind`] to lower.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_single_op_in_block(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    src_bid_u32: u32,
    lowered_ret_types: &[MlirType],
    op: &OpKind,
) -> OlangResult<()> {
    let domain = state.domain;
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            lower_generic_op(state, fb, op_name, operands, results, attrs)?;
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            lower_func_call_op(state, fb, callee, args, results);
        }
        OpKind::CfBr { dest, args } => {
            if dest.raw() <= src_bid_u32 {
                fb.oml().poll_safepoint(domain);
            }
            let dst_target = state
                .block_map
                .get(&dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let mut mapped_args = Vec::with_capacity(args.len());
            for &a in args {
                mapped_args.push(state.get_val(fb, a));
            }
            fb.cf_br(dst_target, &mapped_args);
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            if true_dest.raw() <= src_bid_u32 || false_dest.raw() <= src_bid_u32 {
                fb.oml().poll_safepoint(domain);
            }
            let c_val = state.get_val(fb, *cond);
            let t_dst = state
                .block_map
                .get(&true_dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let f_dst = state
                .block_map
                .get(&false_dest.raw())
                .copied()
                .unwrap_or(BlockId::ENTRY);
            let mut t_args = Vec::with_capacity(true_args.len());
            for &a in true_args {
                t_args.push(state.get_val(fb, a));
            }
            let mut f_args = Vec::with_capacity(false_args.len());
            for &a in false_args {
                f_args.push(state.get_val(fb, a));
            }
            fb.cf_cond_br(c_val, t_dst, &t_args, f_dst, &f_args);
        }
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            lower_cf_switch_op(
                state,
                fb,
                src_bid_u32,
                (*flag, *default_dest, default_args),
                cases,
            );
        }
        OpKind::FuncReturn { operands } => {
            let mut mapped = Vec::with_capacity(operands.len());
            for (&op_v, &ret_ty) in operands.iter().zip(lowered_ret_types.iter()) {
                let coerced = state.get_unboxed_boundary_val(fb, op_v, ret_ty);
                mapped.push(coerced);
            }
            fb.func_return(&mapped);
        }
    }
    Ok(())
}

/// Lowers `OpKind::CfSwitch` during `hloml -> oml` function lowering, inserting a safepoint poll on backedges.
///
/// # Arguments
/// * `state` - Shared [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_bid_u32` - Source basic-block index.
/// * `head` - Tuple `(flag, default_dest, default_args)`.
/// * `cases` - Slice of `(case_val, case_dest, case_args)` arms.
pub(super) fn lower_cf_switch_op(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    src_bid_u32: u32,
    head: (SsaVal, BlockId, &[SsaVal]),
    cases: &[(i64, BlockId, Vec<SsaVal>)],
) {
    let (flag, default_dest, default_args) = head;
    if default_dest.raw() <= src_bid_u32 || cases.iter().any(|(_, cd, _)| cd.raw() <= src_bid_u32) {
        fb.oml().poll_safepoint(state.domain);
    }
    let f_val = state.get_val(fb, flag);
    let d_dst = state
        .block_map
        .get(&default_dest.raw())
        .copied()
        .unwrap_or(BlockId::ENTRY);
    let mut d_args = Vec::with_capacity(default_args.len());
    for &a in default_args {
        d_args.push(state.get_val(fb, a));
    }
    let mut mapped_cases = Vec::with_capacity(cases.len());
    for (cv, c_dest, c_args) in cases {
        let c_dst = state
            .block_map
            .get(&c_dest.raw())
            .copied()
            .unwrap_or(BlockId::ENTRY);
        let mut mc_args = Vec::with_capacity(c_args.len());
        for &a in c_args {
            mc_args.push(state.get_val(fb, a));
        }
        mapped_cases.push((*cv, c_dst, mc_args));
    }
    fb.cf_switch(f_val, d_dst, &d_args, &mapped_cases);
}

/// Lowers `OpKind::FuncCall` during `hloml -> oml` function lowering (including `@*$unboxed` workers).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `callee` - Callee symbol name.
/// * `args` - Call argument [`SsaVal`] slice.
/// * `results` - Call result [`SsaVal`] slice.
pub(super) fn lower_func_call_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    callee: &str,
    args: &[SsaVal],
    results: &[SsaVal],
) {
    let callee_unboxed = callee.ends_with("$unboxed");
    let mut call_args = Vec::with_capacity(args.len().saturating_add(1));
    if state.threaded_callees.contains(callee) {
        call_args.push(state.domain);
    }
    for &a in args {
        if callee_unboxed {
            let p_ty = lower_unboxed_worker_type_to_oml(a.ty);
            call_args.push(state.get_unboxed_boundary_val(fb, a, p_ty));
        } else {
            call_args.push(state.get_val(fb, a));
        }
    }
    if let Some(first_res) = results.first() {
        let rty = if callee_unboxed {
            lower_unboxed_worker_type_to_oml(first_res.ty)
        } else {
            lower_type_to_oml(first_res.ty)
        };
        let out = fb.func_call(callee, &call_args, rty);
        if callee_unboxed {
            state.bind_unboxed_worker_call_res(fb, results, out);
        } else {
            state.val_map.insert(first_res.id, out);
        }
    } else {
        fb.push_raw_op(OpKind::FuncCall {
            callee: callee.to_owned(),
            args: call_args,
            results: Vec::new(),
        });
    }
}

/// Converts a `hloml` [`MlirModuleSpec`] into a verified-ready `oml` [`MlirModuleSpec`].
///
/// # Arguments
/// * `module` - Input `hloml` [`MlirModuleSpec`].
///
/// # Returns
/// Lowered `oml` [`MlirModuleSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any CFG block transition is malformed.
pub fn convert_hloml_to_oml(module: &MlirModuleSpec) -> OlangResult<MlirModuleSpec> {
    let mut threaded_callees = BTreeSet::new();
    let mut fn_hloml_arities = BTreeMap::new();
    for f in &module.functions {
        let already_has_domain = f
            .arg_types
            .first()
            .is_some_and(|&t| t == MlirType::Oml(OmlType::DomainState));
        let hloml_param_len = f
            .arg_types
            .len()
            .saturating_sub(usize::from(already_has_domain));
        let is_wasm_export = fn_wasm_export_name(f).is_some();
        fn_hloml_arities.insert(f.sym_name.clone(), hloml_param_len);
        if !already_has_domain && !is_wasm_export {
            threaded_callees.insert(f.sym_name.clone());
        }
    }

    let mut all_extra_decls: BTreeMap<String, (Vec<MlirType>, Vec<MlirType>)> = BTreeMap::new();
    let mut lowered_fns = Vec::with_capacity(module.functions.len());
    for f in &module.functions {
        let (lowered_f, extra_decls) =
            lower_function_to_oml(f, &threaded_callees, &fn_hloml_arities)?;
        for (esym, sig) in extra_decls {
            all_extra_decls.entry(esym).or_insert(sig);
        }
        lowered_fns.push(lowered_f);
    }

    let mut mb = MlirModuleBuilder::new();
    for (esym, (arg_types, ret_types)) in all_extra_decls {
        mb.add_function(FunctionSpec {
            sym_name: esym,
            visibility: olang_mlir::builder::SymbolVisibility::Private,
            arg_types,
            ret_types,
            blocks: Vec::new(),
            num_ssa_vals: 0,
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
        });
    }
    for lf in lowered_fns {
        mb.add_function(lf);
    }
    Ok(mb.finish())
}
