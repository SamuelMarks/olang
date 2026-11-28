// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Low-level `oml` GC write-barrier, young-alloc, and leaf-safepoint optimization passes.

use std::collections::{BTreeMap, BTreeSet};

use olang_mlir::builder::{
    BuiltinScalarType, FunctionSpec, MlirAttr, MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal,
};

use crate::hloml_passes::find_attr;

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
        OpKind::Generic { op_name, .. } => matches!(
            op_name.as_str(),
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
                | "oml.runstack"
                | "oml.perform_switch"
                | "oml.resume_fiber"
                | "oml.discontinue_fiber"
                | "oml.reperform_unhandled"
                | "oml.raise_value"
        ),
        OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::FuncReturn { .. } => false,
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

/// Collects SSA value IDs across `fn_spec` that are provably `LSB == 1` tagged immediates.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to analyze.
///
/// # Returns
/// Set of SSA IDs guaranteed to have bit `0 == 1` (never heap pointers).
pub(crate) fn collect_provable_immediates(fn_spec: &FunctionSpec) -> BTreeSet<u32> {
    let mut odd_i64: BTreeSet<u32> = BTreeSet::new();
    let mut even_i64: BTreeSet<u32> = BTreeSet::new();
    let mut imm_vals: BTreeSet<u32> = BTreeSet::new();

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
                let a = oml_op_at(operands, 0);
                let b = oml_op_at(operands, 1);
                match op_name.as_str() {
                    "arith.constant" => {
                        if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                            if (v & 1) != 0 {
                                odd_i64.insert(res.id);
                            } else {
                                even_i64.insert(res.id);
                            }
                        }
                    }
                    "oml.tag_int" => {
                        imm_vals.insert(res.id);
                    }
                    "builtin.unrealized_conversion_cast" => {
                        if res.ty == MlirType::Builtin(BuiltinScalarType::I64)
                            && imm_vals.contains(&a.id)
                        {
                            odd_i64.insert(res.id);
                        } else if res.ty == MlirType::Oml(OmlType::Value) && odd_i64.contains(&a.id)
                        {
                            imm_vals.insert(res.id);
                        }
                    }
                    "llvm.add" | "llvm.sub" => {
                        let a_odd = odd_i64.contains(&a.id);
                        let a_even = even_i64.contains(&a.id);
                        let b_odd = odd_i64.contains(&b.id);
                        let b_even = even_i64.contains(&b.id);
                        if (a_odd && b_odd) || (a_even && b_even) {
                            even_i64.insert(res.id);
                        } else if (a_odd && b_even) || (a_even && b_odd) {
                            odd_i64.insert(res.id);
                        }
                    }
                    "llvm.mul" => {
                        if even_i64.contains(&a.id) || even_i64.contains(&b.id) {
                            even_i64.insert(res.id);
                        } else if odd_i64.contains(&a.id) && odd_i64.contains(&b.id) {
                            odd_i64.insert(res.id);
                        }
                    }
                    "llvm.or" if odd_i64.contains(&a.id) || odd_i64.contains(&b.id) => {
                        odd_i64.insert(res.id);
                    }
                    "llvm.and" if odd_i64.contains(&a.id) && odd_i64.contains(&b.id) => {
                        odd_i64.insert(res.id);
                    }
                    _ => {}
                }
            }
        }
    }
    imm_vals
}

/// Runs `oml-elim-write-barriers`, replacing `oml.caml_modify` with `oml.store_init` when safe.
///
/// Eliminates the write barrier when storing a provable `LSB == 1` immediate or mutating an
/// uncrossed young minor-heap allocation in the same basic block prior to any safepoint.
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
        for blk in &mut f.blocks {
            let mut fresh_young: BTreeSet<u32> = BTreeSet::new();
            for op in &mut blk.ops {
                let rewrite_args = if let OpKind::Generic {
                    op_name, operands, ..
                } = op
                    && op_name == "oml.caml_modify"
                {
                    let blk_v = oml_op_at(operands, 1);
                    let idx_v = oml_op_at(operands, 2);
                    let stored_v = oml_op_at(operands, 3);
                    if imm_vals.contains(&stored_v.id) || fresh_young.contains(&blk_v.id) {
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

                if may_trigger_gc_or_safepoint(op) {
                    fresh_young.clear();
                }

                if let OpKind::Generic {
                    op_name, results, ..
                } = op
                    && matches!(
                        op_name.as_str(),
                        "oml.alloc_small" | "oml.alloc_closure" | "oml.box_float"
                    )
                {
                    fresh_young.insert(oml_op_at(results, 0).id);
                }
            }
        }
    }
    out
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
            | OpKind::FuncCall { .. }
            | OpKind::FuncReturn { .. } => true,
        });
    }
}

/// Checks whether `fn_spec` is a bounded (loop-free), non-allocating leaf function.
///
/// # Arguments
/// * `fn_spec` - [`FunctionSpec`] to inspect.
///
/// # Returns
/// `true` if `fn_spec` has no CFG backedges, no heap/fiber allocations, and no GC-able calls/switches.
fn is_bounded_non_allocating_leaf(fn_spec: &FunctionSpec) -> bool {
    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let cur_b = u32::try_from(b_idx).unwrap_or(0);
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { .. } => return false,
                OpKind::CfBr { dest, .. } => {
                    if dest.raw() <= cur_b {
                        return false;
                    }
                }
                OpKind::CfCondBr {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    if true_dest.raw() <= cur_b || false_dest.raw() <= cur_b {
                        return false;
                    }
                }
                OpKind::Generic { op_name, .. } => {
                    if matches!(
                        op_name.as_str(),
                        "oml.alloc_small"
                            | "oml.alloc_shr"
                            | "oml.alloc_double_array"
                            | "oml.box_float"
                            | "oml.alloc_closure"
                            | "oml.alloc_fiber"
                            | "oml.apply_closure"
                            | "oml.direct_call"
                            | "oml.c_call_gc"
                            | "oml.runstack"
                            | "oml.perform_switch"
                            | "oml.resume_fiber"
                            | "oml.discontinue_fiber"
                            | "oml.reperform_unhandled"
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

/// Runs `oml-prune-leaf-safepoints`: removes `oml.poll_safepoint` operations in bounded
/// (acyclic), non-allocating leaf functions.
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Safepoint-pruned [`MlirModuleSpec`].
#[must_use]
pub fn prune_leaf_safepoints(module: &MlirModuleSpec) -> MlirModuleSpec {
    let mut out = module.clone();
    for f in &mut out.functions {
        if is_bounded_non_allocating_leaf(f) {
            for blk in &mut f.blocks {
                blk.ops.retain(|op| {
                    !matches!(
                        op,
                        OpKind::Generic { op_name, .. } if op_name == "oml.poll_safepoint"
                    )
                });
            }
        }
    }
    out
}

/// Runs the complete `--oml-opt` pipeline (`elim_write_barriers` -> `coalesce_young_allocs` ->
/// `prune_leaf_safepoints`).
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
///
/// # Returns
/// Optimized `oml` [`MlirModuleSpec`].
#[must_use]
pub fn optimize_oml(module: &MlirModuleSpec) -> MlirModuleSpec {
    let s1 = elim_write_barriers(module);
    let s2 = coalesce_young_allocs(&s1);
    prune_leaf_safepoints(&s2)
}
