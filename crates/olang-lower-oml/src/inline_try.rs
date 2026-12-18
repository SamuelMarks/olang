// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Zero-allocation inline CFG `try ... with` analysis and `WebAssembly` SESE region outlining.
//!
//! Computes exact per-block active trap depths and implicit exception-unwind CFG edges for native
//! inline trap lowering, and outlines single-entry single-normal-exit `inline_cfg` `try` regions
//! into stack-environment `C`-ABI helpers under [`olang_types::compiler::GcRootLoweringMode::WasmLinearShadowStack`].

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{
    AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionSpec, MlirAttr, MlirModuleSpec,
    MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
};

/// Sentinel [`SsaVal`] returned when an operand or result slice index is out of bounds.
const FALLBACK_SSA: SsaVal = SsaVal {
    id: u32::MAX,
    ty: MlirType::Oml(OmlType::Value),
};

/// Looks up `slice.get(idx)` without panicking or indexing.
///
/// # Arguments
/// * `slice` - Operand or result [`SsaVal`] slice.
/// * `idx` - Zero-based position.
///
/// # Returns
/// `slice[idx]` if in bounds, or [`FALLBACK_SSA`].
#[must_use]
const fn ssa_at(slice: &[SsaVal], idx: usize) -> SsaVal {
    if let Some((first, rest)) = slice.split_first() {
        if idx == 0 {
            *first
        } else {
            ssa_at(rest, idx.saturating_sub(1))
        }
    } else {
        FALLBACK_SSA
    }
}

/// Checks whether `attrs` carries `inline_cfg = true`.
///
/// # Arguments
/// * `attrs` - Operation attribute list.
///
/// # Returns
/// `true` iff `inline_cfg` is [`AttrFlag::Enabled`].
#[must_use]
pub fn is_inline_cfg_trap_attrs(attrs: &[(String, MlirAttr)]) -> bool {
    attrs
        .iter()
        .any(|(k, v)| k == "inline_cfg" && *v == MlirAttr::Flag(AttrFlag::Enabled))
}

/// Checks whether `fn_spec` contains at least one `oml.push_exn_trap {inline_cfg = true}` operation.
///
/// # Arguments
/// * `fn_spec` - Inspected `oml` [`FunctionSpec`].
///
/// # Returns
/// `true` when `fn_spec` installs an inline CFG exception trap.
#[must_use]
pub fn fn_has_inline_cfg_trap(fn_spec: &FunctionSpec) -> bool {
    fn_spec.blocks.iter().any(|blk| {
        blk.ops.iter().any(|op| {
            matches!(
                op,
                OpKind::Generic { op_name, attrs, .. }
                    if op_name == "oml.push_exn_trap" && is_inline_cfg_trap_attrs(attrs)
            )
        })
    })
}

/// Per-block inline trap depth and implicit exception-unwind CFG successor metadata.
#[derive(Clone, Debug, Default)]
pub struct InlineTrapCfgInfo {
    /// Active inline `push_exn_trap` depth at entry of each basic block `b_idx`.
    pub entry_trap_depth: BTreeMap<usize, u32>,
    /// Implicit exception-unwind `catch_blk` successor indices for each basic block `b_idx`.
    pub unwind_succs: BTreeMap<usize, Vec<usize>>,
}

/// Propagates `active` trap token IDs into `active_in[dest]` and returns `true` when new IDs were added.
///
/// # Arguments
/// * `active_in` - Per-block active trap-token sets.
/// * `dest` - Successor [`BlockId`].
/// * `active` - Outgoing active trap-token set.
///
/// # Returns
/// `true` if `active_in[dest]` grew.
fn merge_trap_set(active_in: &mut [BTreeSet<u32>], dest: BlockId, active: &BTreeSet<u32>) -> bool {
    let idx = usize::try_from(dest.raw()).unwrap_or(usize::MAX);
    let Some(dst_set) = active_in.get_mut(idx) else {
        return false;
    };
    let prev_len = dst_set.len();
    dst_set.extend(active.iter().copied());
    dst_set.len() != prev_len
}

/// Computes active inline trap depths and implicit unwind edges across all basic blocks of `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Canonicalized `oml` [`FunctionSpec`].
///
/// # Returns
/// Populated [`InlineTrapCfgInfo`].
#[must_use]
pub fn compute_inline_trap_cfg_info(fn_spec: &FunctionSpec) -> InlineTrapCfgInfo {
    if !fn_has_inline_cfg_trap(fn_spec) {
        return InlineTrapCfgInfo::default();
    }
    let mut trap_catch: BTreeMap<u32, usize> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        let mut pushed_tok = None;
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                results,
                attrs,
                ..
            } = op
                && op_name == "oml.push_exn_trap"
                && is_inline_cfg_trap_attrs(attrs)
            {
                pushed_tok = Some(ssa_at(results, 0).id);
            }
        }
        if let (Some(tok_id), Some(OpKind::CfCondBr { true_dest, .. })) =
            (pushed_tok, blk.ops.last())
        {
            trap_catch.insert(tok_id, usize::try_from(true_dest.raw()).unwrap_or(0));
        }
    }

    let mut active_in = vec![BTreeSet::<u32>::new(); fn_spec.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
            let mut cur = active_in.get(b_idx).cloned().unwrap_or_default();
            let mut pushed_tok = None;
            for op in &blk.ops {
                match op {
                    OpKind::Generic {
                        op_name,
                        operands,
                        results,
                        attrs,
                    } => {
                        if op_name == "oml.pop_exn_trap" {
                            cur.remove(&ssa_at(operands, 1).id);
                        } else if op_name == "oml.push_exn_trap" && is_inline_cfg_trap_attrs(attrs)
                        {
                            pushed_tok = Some(ssa_at(results, 0).id);
                        }
                    }
                    OpKind::CfBr { dest, .. } => {
                        changed |= merge_trap_set(&mut active_in, *dest, &cur);
                    }
                    OpKind::CfCondBr {
                        true_dest,
                        false_dest,
                        ..
                    } => {
                        changed |= merge_trap_set(&mut active_in, *true_dest, &cur);
                        let mut try_set = cur.clone();
                        if let Some(tok_id) = pushed_tok {
                            try_set.insert(tok_id);
                        }
                        changed |= merge_trap_set(&mut active_in, *false_dest, &try_set);
                    }
                    OpKind::CfSwitch {
                        default_dest,
                        cases,
                        ..
                    } => {
                        changed |= merge_trap_set(&mut active_in, *default_dest, &cur);
                        for (_, c_dest, _) in cases {
                            changed |= merge_trap_set(&mut active_in, *c_dest, &cur);
                        }
                    }
                    OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
                }
            }
        }
    }

    let mut info = InlineTrapCfgInfo::default();
    for (b_idx, set) in active_in.iter().enumerate() {
        let depth = u32::try_from(set.len()).unwrap_or(0);
        if depth > 0 {
            info.entry_trap_depth.insert(b_idx, depth);
            let catches: Vec<usize> = set
                .iter()
                .filter_map(|t| trap_catch.get(t).copied())
                .collect();
            info.unwind_succs.insert(b_idx, catches);
        }
    }
    info
}

/// Discovered innermost single-entry single-normal-exit `inline_cfg` `try` region for `WebAssembly`.
struct WasmInlineTryRegion {
    /// Header block index containing `oml.push_exn_trap {inline_cfg = true}`.
    hdr_blk: usize,
    /// Operation index of `oml.push_exn_trap` inside `hdr_blk`.
    push_op_idx: usize,
    /// `!oml.domain_state` [`SsaVal`] passed to `oml.push_exn_trap`.
    ds_val: SsaVal,
    /// Entry block index of the protected `try` body (`false_dest` of `hdr_blk`).
    try_entry_blk: usize,
    /// Handler block index (`true_dest` of `hdr_blk`).
    catch_blk: usize,
    /// Normal-exit block index containing matching `oml.pop_exn_trap {inline_cfg = true}`.
    pop_blk: usize,
    /// Operation index of `oml.pop_exn_trap` inside `pop_blk`.
    pop_op_idx: usize,
    /// All basic block indices belonging to `[try_entry_blk .. pop_blk]`.
    region_blks: BTreeSet<usize>,
}

/// Collects CFG block indices reachable from `try_entry` without traversing outgoing edges of `pop_blk`.
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
/// * `try_entry` - Protected `try` entry block index.
/// * `pop_blk` - Matching `pop_exn_trap` block index.
///
/// # Returns
/// Sorted set of block indices inside the `try` region.
fn collect_sese_try_blocks(
    fn_spec: &FunctionSpec,
    try_entry: usize,
    pop_blk: usize,
) -> BTreeSet<usize> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![try_entry];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) || cur == pop_blk {
            continue;
        }
        let Some(blk) = fn_spec.blocks.get(cur) else {
            continue;
        };
        for op in &blk.ops {
            match op {
                OpKind::CfBr { dest, .. } => {
                    stack.push(usize::try_from(dest.raw()).unwrap_or(0));
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    stack.push(usize::try_from(true_dest.raw()).unwrap_or(0));
                    stack.push(usize::try_from(false_dest.raw()).unwrap_or(0));
                }
                OpKind::CfSwitch {
                    default_dest,
                    cases,
                    ..
                } => {
                    stack.push(usize::try_from(default_dest.raw()).unwrap_or(0));
                    for (_, c_dest, _) in cases {
                        stack.push(usize::try_from(c_dest.raw()).unwrap_or(0));
                    }
                }
                OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    visited
}

/// Locates an innermost `oml.push_exn_trap {inline_cfg = true}` .. `oml.pop_exn_trap` region in `fn_spec`.
///
/// # Arguments
/// * `fn_spec` - Inspected [`FunctionSpec`].
///
/// # Returns
/// `Some(WasmInlineTryRegion)` if at least one inline `try` region remains, else `None`.
fn find_innermost_wasm_try_region(fn_spec: &FunctionSpec) -> Option<WasmInlineTryRegion> {
    for (hdr_blk, blk) in fn_spec.blocks.iter().enumerate() {
        for (push_op_idx, op) in blk.ops.iter().enumerate() {
            let OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } = op
            else {
                continue;
            };
            if op_name != "oml.push_exn_trap" || !is_inline_cfg_trap_attrs(attrs) {
                continue;
            }
            let ds_val = ssa_at(operands, 0);
            let tok_id = ssa_at(results, 0).id;
            let Some(OpKind::CfCondBr {
                true_dest,
                false_dest,
                ..
            }) = blk.ops.last()
            else {
                continue;
            };
            let catch_blk = usize::try_from(true_dest.raw()).unwrap_or(0);
            let try_entry_blk = usize::try_from(false_dest.raw()).unwrap_or(0);
            let Some((pop_blk, pop_op_idx)) =
                fn_spec.blocks.iter().enumerate().find_map(|(bi, b)| {
                    b.ops.iter().enumerate().find_map(|(oi, cand)| {
                        matches!(
                            cand,
                            OpKind::Generic { op_name: n, operands: ops, .. }
                                if n == "oml.pop_exn_trap" && ssa_at(ops, 1).id == tok_id
                        )
                        .then_some((bi, oi))
                    })
                })
            else {
                continue;
            };
            let region_blks = collect_sese_try_blocks(fn_spec, try_entry_blk, pop_blk);
            let has_nested = region_blks.iter().any(|&bi| {
                let Some(rb) = fn_spec.blocks.get(bi) else {
                    return false;
                };
                let limit = if bi == pop_blk {
                    pop_op_idx
                } else {
                    rb.ops.len()
                };
                rb.ops.get(..limit).unwrap_or_default().iter().any(|ro| {
                    matches!(
                        ro,
                        OpKind::Generic { op_name: rn, attrs: ra, .. }
                            if rn == "oml.push_exn_trap" && is_inline_cfg_trap_attrs(ra)
                    )
                })
            });
            if !has_nested {
                return Some(WasmInlineTryRegion {
                    hdr_blk,
                    push_op_idx,
                    ds_val,
                    try_entry_blk,
                    catch_blk,
                    pop_blk,
                    pop_op_idx,
                    region_blks,
                });
            }
        }
    }
    None
}

/// Records all [`SsaVal`] operands (including terminator branch arguments) read by `op` into `uses`,
/// and all results defined by `op` into `defs`.
///
/// # Arguments
/// * `op` - Inspected [`OpKind`].
/// * `uses` - Map accumulating referenced `ssa_id -> SsaVal`.
/// * `defs` - Map accumulating defined `ssa_id -> SsaVal`.
fn scan_op_uses_and_defs(
    op: &OpKind,
    uses: &mut BTreeMap<u32, SsaVal>,
    defs: &mut BTreeMap<u32, SsaVal>,
) {
    match op {
        OpKind::Generic {
            operands, results, ..
        }
        | OpKind::FuncCall {
            args: operands,
            results,
            ..
        } => {
            for &v in operands {
                uses.insert(v.id, v);
            }
            for &r in results {
                defs.insert(r.id, r);
            }
        }
        OpKind::CfBr { args, .. } | OpKind::FuncReturn { operands: args } => {
            for &v in args {
                uses.insert(v.id, v);
            }
        }
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            uses.insert(cond.id, *cond);
            for &v in true_args.iter().chain(false_args.iter()) {
                uses.insert(v.id, v);
            }
        }
        OpKind::CfSwitch {
            flag,
            default_args,
            cases,
            ..
        } => {
            uses.insert(flag.id, *flag);
            for &v in default_args {
                uses.insert(v.id, v);
            }
            for (_, _, c_args) in cases {
                for &v in c_args {
                    uses.insert(v.id, v);
                }
            }
        }
    }
}

/// Remaps [`BlockId`] targets on `op` using `remap`.
///
/// # Arguments
/// * `op` - Source [`OpKind`].
/// * `remap` - Map from old block index to new [`BlockId`].
///
/// # Returns
/// Cloned [`OpKind`] with updated [`BlockId`] destinations.
fn remap_op_blocks(op: &OpKind, remap: &BTreeMap<usize, BlockId>) -> OpKind {
    let map_id = |b: BlockId| {
        let idx = usize::try_from(b.raw()).unwrap_or(0);
        remap.get(&idx).copied().unwrap_or(b)
    };
    match op {
        OpKind::Generic { .. } | OpKind::FuncCall { .. } | OpKind::FuncReturn { .. } => op.clone(),
        OpKind::CfBr { dest, args } => OpKind::CfBr {
            dest: map_id(*dest),
            args: args.clone(),
        },
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => OpKind::CfCondBr {
            cond: *cond,
            true_dest: map_id(*true_dest),
            true_args: true_args.clone(),
            false_dest: map_id(*false_dest),
            false_args: false_args.clone(),
        },
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => OpKind::CfSwitch {
            flag: *flag,
            default_dest: map_id(*default_dest),
            default_args: default_args.clone(),
            cases: cases
                .iter()
                .map(|(v, d, a)| (*v, map_id(*d), a.clone()))
                .collect(),
        },
    }
}

/// Computes `(live_ins, live_outs, sym_cast_ops)` across the boundary of `reg` in `fn_spec`.
///
/// Pure `builtin.unrealized_conversion_cast {sym_name}` ops defined outside `reg` are cloned directly
/// into the outlined helper instead of marshaling `!oml.c_ptr` through `%env`.
///
/// # Arguments
/// * `fn_spec` - Enclosing [`FunctionSpec`].
/// * `reg` - Target [`WasmInlineTryRegion`].
///
/// # Returns
/// Triple `(live_ins, live_outs, cloned_sym_cast_ops)`.
fn analyze_wasm_try_boundary(
    fn_spec: &FunctionSpec,
    reg: &WasmInlineTryRegion,
) -> (Vec<SsaVal>, Vec<SsaVal>, Vec<OpKind>) {
    let mut sym_cast_defs: BTreeMap<u32, OpKind> = BTreeMap::new();
    for blk in &fn_spec.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                results,
                attrs,
                ..
            } = op
                && op_name == "builtin.unrealized_conversion_cast"
                && attrs.iter().any(|(k, _)| k == "sym_name")
            {
                sym_cast_defs.insert(ssa_at(results, 0).id, op.clone());
            }
        }
    }

    let mut try_uses = BTreeMap::new();
    let mut try_defs = BTreeMap::new();
    for &bi in &reg.region_blks {
        let Some(blk) = fn_spec.blocks.get(bi) else {
            continue;
        };
        for &a in &blk.args {
            try_defs.insert(a.id, a);
        }
        let ops_slice = if bi == reg.pop_blk {
            blk.ops.get(..reg.pop_op_idx).unwrap_or_default()
        } else {
            blk.ops.as_slice()
        };
        for op in ops_slice {
            scan_op_uses_and_defs(op, &mut try_uses, &mut try_defs);
        }
    }

    let mut outer_uses = BTreeMap::new();
    let mut outer_defs = BTreeMap::new();
    for (bi, blk) in fn_spec.blocks.iter().enumerate() {
        if reg.region_blks.contains(&bi) && bi != reg.pop_blk {
            continue;
        }
        let slice = if bi == reg.hdr_blk {
            blk.ops.get(..reg.push_op_idx).unwrap_or_default()
        } else if bi == reg.pop_blk {
            blk.ops
                .get(reg.pop_op_idx.saturating_add(1)..)
                .unwrap_or_default()
        } else {
            blk.ops.as_slice()
        };
        for op in slice {
            scan_op_uses_and_defs(op, &mut outer_uses, &mut outer_defs);
        }
    }

    let mut live_ins = Vec::new();
    let mut cloned_casts = Vec::new();
    for (&uid, &uval) in &try_uses {
        if uid == reg.ds_val.id || try_defs.contains_key(&uid) {
            continue;
        }
        if let Some(cast_op) = sym_cast_defs.get(&uid) {
            cloned_casts.push(cast_op.clone());
        } else {
            live_ins.push(uval);
        }
    }
    let live_outs: Vec<SsaVal> = try_defs
        .iter()
        .filter(|(did, _)| outer_uses.contains_key(did))
        .map(|(_, &v)| v)
        .collect();
    (live_ins, live_outs, cloned_casts)
}

/// Builds the outlined `internal` `C`-ABI helper `FunctionSpec` `@__olang_wtry_<fn>_<call_id>`.
///
/// # Arguments
/// * `caller` - Enclosing [`FunctionSpec`].
/// * `reg` - Target [`WasmInlineTryRegion`].
/// * `helper_sym` - Minted helper symbol name.
/// * `boundary` - `(live_ins, live_outs, cloned_casts)` from [`analyze_wasm_try_boundary`].
///
/// # Returns
/// Outlined helper [`FunctionSpec`].
fn build_outlined_wasm_try_helper(
    caller: &FunctionSpec,
    reg: &WasmInlineTryRegion,
    helper_sym: String,
    boundary: (&[SsaVal], &[SsaVal], &[OpKind]),
) -> FunctionSpec {
    let (live_ins, live_outs, cloned_casts) = boundary;
    let mut next_ssa = caller.num_ssa_vals.saturating_add(4);
    let env_ptr = SsaVal {
        id: next_ssa,
        ty: MlirType::Oml(OmlType::CPtr),
    };
    next_ssa = next_ssa.saturating_add(1);
    let ret_zero = SsaVal {
        id: next_ssa,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    };
    next_ssa = next_ssa.saturating_add(1);

    let mut helper_remap = BTreeMap::new();
    for (new_idx, &old_bi) in reg.region_blks.iter().enumerate() {
        let hid = u32::try_from(new_idx.saturating_add(1)).unwrap_or(1);
        helper_remap.insert(old_bi, BlockId::new(hid));
    }

    let mut entry_ops = Vec::with_capacity(
        live_ins
            .len()
            .saturating_add(cloned_casts.len())
            .saturating_add(2),
    );
    entry_ops.push(OpKind::Generic {
        op_name: String::from("oml.wasm_env_load"),
        operands: vec![env_ptr],
        results: vec![reg.ds_val],
        attrs: vec![(String::from("slot"), MlirAttr::I64(0))],
    });
    for (idx, &in_v) in live_ins.iter().enumerate() {
        let slot = i64::try_from(idx.saturating_add(1)).unwrap_or(1);
        entry_ops.push(OpKind::Generic {
            op_name: String::from("oml.wasm_env_load"),
            operands: vec![env_ptr],
            results: vec![in_v],
            attrs: vec![(String::from("slot"), MlirAttr::I64(slot))],
        });
    }
    entry_ops.extend_from_slice(cloned_casts);
    let fallback_entry = BlockId::new(1);
    let entry_target = helper_remap
        .get(&reg.try_entry_blk)
        .copied()
        .unwrap_or(fallback_entry);
    entry_ops.push(OpKind::CfBr {
        dest: entry_target,
        args: Vec::new(),
    });

    let mut blocks = Vec::with_capacity(reg.region_blks.len().saturating_add(1));
    blocks.push(BlockSpec {
        args: vec![env_ptr],
        ops: entry_ops,
    });
    for &old_bi in &reg.region_blks {
        let src_blk = caller.blocks.get(old_bi);
        let args = src_blk.map_or_else(Vec::new, |b| b.args.clone());
        let raw_ops = src_blk.map_or(&[][..], |b| {
            if old_bi == reg.pop_blk {
                b.ops.get(..reg.pop_op_idx).unwrap_or_default()
            } else {
                b.ops.as_slice()
            }
        });
        let mut ops: Vec<OpKind> = raw_ops
            .iter()
            .map(|o| remap_op_blocks(o, &helper_remap))
            .collect();
        if old_bi == reg.pop_blk {
            for (m, &out_v) in live_outs.iter().enumerate() {
                let slot =
                    i64::try_from(live_ins.len().saturating_add(1).saturating_add(m)).unwrap_or(1);
                ops.push(OpKind::Generic {
                    op_name: String::from("oml.wasm_env_store"),
                    operands: vec![env_ptr, out_v],
                    results: Vec::new(),
                    attrs: vec![(String::from("slot"), MlirAttr::I64(slot))],
                });
            }
            ops.push(OpKind::Generic {
                op_name: String::from("arith.constant"),
                operands: Vec::new(),
                results: vec![ret_zero],
                attrs: vec![(String::from("value"), MlirAttr::I64(0))],
            });
            ops.push(OpKind::FuncReturn {
                operands: vec![ret_zero],
            });
        }
        blocks.push(BlockSpec { args, ops });
    }

    FunctionSpec {
        sym_name: helper_sym,
        visibility: SymbolVisibility::Private,
        arg_types: vec![MlirType::Oml(OmlType::CPtr)],
        ret_types: vec![MlirType::Builtin(BuiltinScalarType::I64)],
        blocks,
        num_ssa_vals: next_ssa,
        debug: olang_mlir::builder::FunctionDebugInfo::empty(),
    }
}

/// Rewrites `caller` in place, replacing `reg` with `oml.wasm_try_call` + `oml.wasm_try_res` and compacting blocks.
///
/// # Arguments
/// * `caller` - Mutable caller [`FunctionSpec`].
/// * `reg` - Outlined [`WasmInlineTryRegion`].
/// * `call_id` - Unique 0-based `call_id` within `caller`.
/// * `helper_sym` - Minted helper symbol name.
/// * `live_ins` - Captured input [`SsaVal`] slice.
/// * `live_outs` - Live-out [`SsaVal`] slice.
fn splice_wasm_try_call_into_caller(
    caller: &mut FunctionSpec,
    reg: &WasmInlineTryRegion,
    call_id: u32,
    helper_sym: &str,
    live_ins: &[SsaVal],
    live_outs: &[SsaVal],
) {
    let caught_i1 = SsaVal {
        id: caller.num_ssa_vals,
        ty: MlirType::Builtin(BuiltinScalarType::I1),
    };
    caller.num_ssa_vals = caller.num_ssa_vals.saturating_add(1);
    let env_words = i64::try_from(
        1_usize
            .saturating_add(live_ins.len())
            .saturating_add(live_outs.len()),
    )
    .unwrap_or(1);
    let post_pop_raw_ops = caller
        .blocks
        .get(reg.pop_blk)
        .and_then(|b| b.ops.get(reg.pop_op_idx.saturating_add(1)..))
        .unwrap_or_default()
        .to_vec();

    let mut post_ops = Vec::with_capacity(live_outs.len().saturating_add(post_pop_raw_ops.len()));
    for (m, &out_v) in live_outs.iter().enumerate() {
        let slot = i64::try_from(live_ins.len().saturating_add(1).saturating_add(m)).unwrap_or(1);
        post_ops.push(OpKind::Generic {
            op_name: String::from("oml.wasm_try_res"),
            operands: Vec::new(),
            results: vec![out_v],
            attrs: vec![
                (String::from("call_id"), MlirAttr::I64(i64::from(call_id))),
                (String::from("slot"), MlirAttr::I64(slot)),
            ],
        });
    }
    post_ops.extend(post_pop_raw_ops);
    let _ = caller.blocks.get_mut(reg.pop_blk).map(|pop_b| {
        *pop_b = BlockSpec {
            args: Vec::new(),
            ops: post_ops,
        };
    });

    let _ = caller.blocks.get_mut(reg.hdr_blk).map(|hdr| {
        hdr.ops.truncate(reg.push_op_idx);
        let mut call_ops = Vec::with_capacity(live_ins.len().saturating_add(1));
        call_ops.push(reg.ds_val);
        call_ops.extend_from_slice(live_ins);
        hdr.ops.push(OpKind::Generic {
            op_name: String::from("oml.wasm_try_call"),
            operands: call_ops,
            results: vec![caught_i1],
            attrs: vec![
                (
                    String::from("callee"),
                    MlirAttr::SymRef(helper_sym.to_owned()),
                ),
                (String::from("call_id"), MlirAttr::I64(i64::from(call_id))),
                (String::from("env_words"), MlirAttr::I64(env_words)),
            ],
        });
        hdr.ops.push(OpKind::CfCondBr {
            cond: caught_i1,
            true_dest: BlockId::new(u32::try_from(reg.catch_blk).unwrap_or(0)),
            true_args: Vec::new(),
            false_dest: BlockId::new(u32::try_from(reg.pop_blk).unwrap_or(0)),
            false_args: Vec::new(),
        });
    });

    let is_removed = |bi: usize| reg.region_blks.contains(&bi) && bi != reg.pop_blk;
    let mut keep_remap = BTreeMap::new();
    let mut new_idx = 0_u32;
    for old_bi in 0..caller.blocks.len() {
        if !is_removed(old_bi) {
            keep_remap.insert(old_bi, BlockId::new(new_idx));
            new_idx = new_idx.saturating_add(1);
        }
    }
    let mut compacted = Vec::with_capacity(keep_remap.len());
    for (old_bi, blk) in caller.blocks.iter().enumerate() {
        if !is_removed(old_bi) {
            compacted.push(BlockSpec {
                args: blk.args.clone(),
                ops: blk
                    .ops
                    .iter()
                    .map(|o| remap_op_blocks(o, &keep_remap))
                    .collect(),
            });
        }
    }
    caller.blocks = compacted;
}

/// Outlines all `oml.push_exn_trap {inline_cfg = true}` regions in `module` into stack-environment
/// `C`-ABI helpers for `WebAssembly` native EH (`try_table`/`catch`) with zero heap allocations.
///
/// # Arguments
/// * `module` - Source `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Transformed [`MlirModuleSpec`] ready for `WasmLinearShadowStack` emission.
#[must_use]
pub fn outline_wasm_inline_try_regions(module: &MlirModuleSpec) -> MlirModuleSpec {
    if !module.functions.iter().any(fn_has_inline_cfg_trap) {
        return module.clone();
    }
    let mut functions = Vec::with_capacity(module.functions.len().saturating_add(4));
    let mut helpers = Vec::new();
    for f in &module.functions {
        if !fn_has_inline_cfg_trap(f) {
            functions.push(f.clone());
            continue;
        }
        let mut cur = f.clone();
        let mut call_id = 0_u32;
        while let Some(reg) = find_innermost_wasm_try_region(&cur) {
            let (live_ins, live_outs, cloned_casts) = analyze_wasm_try_boundary(&cur, &reg);
            let helper_sym = format!("__olang_wtry_{}_{call_id}", cur.sym_name);
            let helper_fn = build_outlined_wasm_try_helper(
                &cur,
                &reg,
                helper_sym.clone(),
                (&live_ins, &live_outs, &cloned_casts),
            );
            splice_wasm_try_call_into_caller(
                &mut cur,
                &reg,
                call_id,
                &helper_sym,
                &live_ins,
                &live_outs,
            );
            helpers.push(helper_fn);
            call_id = call_id.saturating_add(1);
        }
        functions.push(cur);
    }
    functions.extend(helpers);
    MlirModuleSpec { functions }
}
