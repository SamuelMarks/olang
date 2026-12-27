// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Textual block header ops, method cache lookups, direct calls, self-tail loops, and closure allocation.

use super::gc_liveness::GcLivenessPlan;
use super::text_alloc_and_tags::{
    GenericOpView, check_tail_position, emit_inline_bump_alloc, emit_load_block_header_word,
    format_tail_attr,
};
use super::text_calls_and_atomics::{emit_apply_closure_llvm, emit_fibers_and_atomics_llvm_op};
use super::{
    FnEmitState, GcLeafAttr, ModuleEmitCtx, UNIFORM_CLOS_ABI_TAG_I64, UNIFORM_CLOS_ARITY_MASK_I64,
    format_call_cconv_prefix, lower_oml_type_to_llvm_str_with_mode, resolve_callee_cconv,
};
use crate::hloml_passes::find_attr;
use crate::oml_passes::oml_op_at;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::GcLeafStatus;
use olang_types::compiler::LlvmCallingConv;

/// Lowers `oml.make_header`, `oml.header_tag`, and `oml.header_wosize` to `llvm` bit/memory ops.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - Header operation name.
/// * `operands` - Operation operands.
/// * `results` - Single result slice.
pub(super) fn emit_header_llvm_op(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    if op_name == "oml.make_header" {
        let wo_s = oml_op_at(operands, 0);
        let tag_s = oml_op_at(operands, 1);
        let res = oml_op_at(results, 0);
        if let (Some(&wo_k), Some(&tag_k)) =
            (st.const_i64.get(&wo_s.id), st.const_i64.get(&tag_s.id))
        {
            st.static_headers.insert(res.id, (wo_k, tag_k));
        }
        let wo_v = st.use_as_i64(wo_s);
        let tag_v = st.use_as_i64(tag_s);
        let c10 = st.fresh_val();
        let cff = st.fresh_val();
        let hi = st.fresh_val();
        let lo = st.fresh_val();
        let hdr = st.fresh_val();
        st.lines
            .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
        st.lines
            .push(format!("    {cff} = llvm.mlir.constant(255 : i64) : i64"));
        st.lines
            .push(format!("    {hi} = llvm.shl {wo_v}, {c10} : i64"));
        st.lines
            .push(format!("    {lo} = llvm.and {tag_v}, {cff} : i64"));
        st.lines
            .push(format!("    {hdr} = llvm.or {hi}, {lo} : i64"));
        st.ssa_actual_tys.insert(res.id, "i64");
        st.ssa_names.insert(res.id, hdr);
        return;
    }
    let blk_s = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    let hword = emit_load_block_header_word(st, blk_s);
    let extracted = if op_name == "oml.header_tag" {
        let cff = st.fresh_val();
        let t = st.fresh_val();
        st.lines
            .push(format!("    {cff} = llvm.mlir.constant(255 : i64) : i64"));
        st.lines
            .push(format!("    {t} = llvm.and {hword}, {cff} : i64"));
        t
    } else {
        let c10 = st.fresh_val();
        let w = st.fresh_val();
        st.lines
            .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
        st.lines
            .push(format!("    {w} = llvm.lshr {hword}, {c10} : i64"));
        w
    };
    let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let out_v = st.coerce_ssa(extracted, "i64", dst_ty);
    st.ssa_actual_tys.insert(res.id, dst_ty);
    st.ssa_names.insert(res.id, out_v);
}

/// Lowers `oml.alloc_small` (including coalesced multi-block bump allocations) to inline bump check + slow-path.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, header]`.
/// * `results` - `[block_val]`.
/// * `attrs` - Optional `coalesced_headers` metadata.
pub(super) fn emit_alloc_small_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let ds_s = oml_op_at(operands, 0);
    let hdr_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let ds_v = st.use_val(ds_s);
    let hdr_v = st.use_val(hdr_s);
    let (byte_sz_v, first_hdr_v) =
        if let Some(MlirAttr::DenseI64Array(pairs)) = find_attr(attrs, "coalesced_headers") {
            let w0 = pairs.first().copied().unwrap_or(0);
            let t0 = pairs.get(1).copied().unwrap_or(0);
            let mut total_words: i64 = 0;
            let mut idx = 0;
            while let Some(&wi) = pairs.get(idx) {
                total_words = total_words.saturating_add(wi).saturating_add(1);
                idx = idx.saturating_add(2);
            }
            let total_bytes = total_words.saturating_mul(8);
            let first_packed = (w0 << 10) | (t0 & 0xFF);
            let bsz = st.fresh_val();
            let fhdr = st.fresh_val();
            st.lines.push(format!(
                "    {bsz} = llvm.mlir.constant({total_bytes} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {fhdr} = llvm.mlir.constant({first_packed} : i64) : i64"
            ));
            (bsz, fhdr)
        } else if let Some(&(wo_k, _tag_k)) = st.static_headers.get(&hdr_s.id) {
            let bytes = wo_k.saturating_add(1).saturating_mul(8);
            let bsz = st.fresh_val();
            st.lines.push(format!(
                "    {bsz} = llvm.mlir.constant({bytes} : i64) : i64"
            ));
            (bsz, hdr_v)
        } else {
            let c10 = st.fresh_val();
            let c1 = st.fresh_val();
            let c3 = st.fresh_val();
            let wo = st.fresh_val();
            let words = st.fresh_val();
            let bsz = st.fresh_val();
            st.lines
                .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {c3} = llvm.mlir.constant(3 : i64) : i64"));
            st.lines
                .push(format!("    {wo} = llvm.lshr {hdr_v}, {c10} : i64"));
            st.lines
                .push(format!("    {words} = llvm.add {wo}, {c1} : i64"));
            st.lines
                .push(format!("    {bsz} = llvm.shl {words}, {c3} : i64"));
            (bsz, hdr_v)
        };
    let blk_v = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &byte_sz_v, &first_hdr_v);
    let vt = st.val_ty();
    st.define_typed(res.id, blk_v, vt, plan);
}

/// Computes `(field_ptr_ssa, ptr_ty)` for 64-bit word field `idx_s` of block `blk_s`.
///
/// Under [`olang_types::compiler::GcRootLoweringMode::StatepointStackmaps`], indexes directly in `addrspace(1)` (`!llvm.ptr<1>`)
/// so LLVM's `RewriteStatepointsForGC` tracks derived pointers without `ptrtoint`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `blk_s` - `!oml.value` block [`SsaVal`].
/// * `idx_s` - Integer word index [`SsaVal`].
///
/// # Returns
/// Pair `(field_ptr_name, ptr_type_str)`.
pub(super) fn emit_field_gep(
    st: &mut FnEmitState,
    blk_s: SsaVal,
    idx_s: SsaVal,
) -> (String, &'static str) {
    let iv_raw = st.use_val(idx_s);
    let idx_ty = st.actual_ty(idx_s);
    let iv = if idx_ty == "i64" {
        iv_raw
    } else if matches!(idx_ty, "i1" | "i8" | "i32") {
        let ext = st.fresh_val();
        st.lines
            .push(format!("    {ext} = llvm.sext {iv_raw} : {idx_ty} to i64"));
        ext
    } else {
        st.coerce_ssa(iv_raw, idx_ty, "i64")
    };
    if st.actual_ty(blk_s) == "!llvm.ptr" {
        let bv = st.use_val(blk_s);
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr inbounds {bv}[{iv}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        (fptr, "!llvm.ptr")
    } else if st.val_ty() == "!llvm.ptr<1>" {
        let bv = st.use_as_val_ty(blk_s);
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr {bv}[{iv}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        (fptr, "!llvm.ptr<1>")
    } else {
        let bv = st.use_as_i64(blk_s);
        let bptr = st.fresh_val();
        let fptr = st.fresh_val();
        st.lines.push(format!(
            "    {bptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {fptr} = llvm.getelementptr {bptr}[{iv}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        (fptr, "!llvm.ptr")
    }
}

/// Lowers major allocations, closures, and method lookups into `st.lines`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
pub(super) fn emit_runtime_and_atomic_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;

    match op_name {
        "oml.alloc_shr" | "oml.alloc_double_array" => {
            let ds_s = oml_op_at(operands, 0);
            let arg_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let rt_sym = if op_name == "oml.alloc_shr" {
                "olang_rt_alloc_shr"
            } else {
                "olang_rt_alloc_double_array"
            };
            let vt = st.val_ty();
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", "i64"], Some(vt));
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let arg_v = st.use_as_i64(arg_s);
            st.pre_safepoint(mctx, plan, site_key);
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({ds_v}, {arg_v}) : (!llvm.ptr, i64) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.alloc_closure" => {
            emit_alloc_closure_llvm(mctx, st, plan, site_key, operands, results);
        }
        "oml.infix_offset" => {
            let base_s = oml_op_at(operands, 0);
            let off_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let off_i64 = st.use_as_i64(off_s);
            let vt = st.val_ty();
            let base_i64 = st.use_as_i64(base_s);
            let c3 = st.fresh_val();
            let byte_off = st.fresh_val();
            let addr_i64 = st.fresh_val();
            st.lines
                .push(format!("    {c3} = llvm.mlir.constant(3 : i64) : i64"));
            st.lines
                .push(format!("    {byte_off} = llvm.shl {off_i64}, {c3} : i64"));
            st.lines.push(format!(
                "    {addr_i64} = llvm.add {base_i64}, {byte_off} : i64"
            ));
            let out = st.coerce_ssa(addr_i64, "i64", vt);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.apply_closure" => {
            emit_apply_closure_llvm(mctx, st, plan, site_key, block_ops, operands, results);
        }
        "oml.direct_call" => {
            emit_direct_call_llvm(mctx, st, plan, site_key, block_ops, op);
        }
        "oml.lookup_method_cached" => {
            emit_lookup_method_cached_llvm(mctx, st, plan, operands, results);
        }
        _ => emit_fibers_and_atomics_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Lowers `oml.lookup_method_cached` to a lock-free per-call-site 2-word `{ last_vtable, cached_closure }`
/// inline method cache, falling back to `@olang_rt_lookup_method` on miss.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `operands` - `[recv, tag_hash, cache_slot]`.
/// * `results` - `[method_closure]`.
pub(super) fn emit_lookup_method_cached_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let r_s = oml_op_at(operands, 0);
    let h_s = oml_op_at(operands, 1);
    let c_s = oml_op_at(operands, 2);
    let res = oml_op_at(results, 0);
    let vt = st.val_ty();
    mctx.require_leaf_rt_fn("olang_rt_lookup_method", &[vt, "i64", "i64"], Some(vt));
    mctx.require_leaf_rt_fn("olang_rt_note_inline_method_cache", &["!llvm.ptr"], None);
    let cache_sym = mctx.alloc_method_cache_global();
    let rv = st.use_as_val_ty(r_s);
    let rv_i64 = st.use_as_i64(r_s);
    let hv = st.use_as_i64(h_s);
    let cv = st.use_as_i64(c_s);

    let (c0, c1, cache_ptr, cl_slot_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (tag_bit, is_even, is_nz, is_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (probe_lbl, hit_lbl, miss_lbl, done_lbl) = (
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
    );

    st.lines
        .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {cache_ptr} = llvm.mlir.addressof @{cache_sym} : !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {cl_slot_ptr} = llvm.getelementptr {cache_ptr}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    {tag_bit} = llvm.and {rv_i64}, {c1} : i64"));
    st.lines.push(format!(
        r#"    {is_even} = llvm.icmp "eq" {tag_bit}, {c0} : i64"#
    ));
    st.lines.push(format!(
        r#"    {is_nz} = llvm.icmp "ne" {rv_i64}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_ptr} = llvm.and {is_even}, {is_nz} : i1"));
    st.lines.push(format!(
        "    llvm.cond_br {is_ptr}, {probe_lbl}, {miss_lbl}"
    ));

    st.lines.push(format!("  {probe_lbl}:"));
    let obj_vt = emit_receiver_vtable_load(st, &rv, &rv_i64);
    let (last_vt, vt_eq, vt_nz, is_hit) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    st.lines.push(format!(
        "    {last_vt} = llvm.load {cache_ptr} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        r#"    {vt_eq} = llvm.icmp "eq" {obj_vt}, {last_vt} : i64"#
    ));
    st.lines.push(format!(
        r#"    {vt_nz} = llvm.icmp "ne" {last_vt}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_hit} = llvm.and {vt_eq}, {vt_nz} : i1"));
    st.lines
        .push(format!("    llvm.cond_br {is_hit}, {hit_lbl}, {miss_lbl}"));

    st.lines.push(format!("  {hit_lbl}:"));
    let cached_cl = st.fresh_val();
    st.lines.push(format!(
        "    {cached_cl} = llvm.load {cl_slot_ptr} : !llvm.ptr -> {vt}"
    ));
    st.lines
        .push(format!("    llvm.br {done_lbl}({cached_cl} : {vt})"));

    emit_lookup_method_cache_miss_blocks(
        st,
        (&miss_lbl, &done_lbl),
        (&rv, &rv_i64, &hv, &cv),
        (&c0, &is_even, &is_nz),
        (&cache_ptr, &cl_slot_ptr),
    );

    let merged_cl = st.fresh_val();
    st.lines.push(format!("  {done_lbl}({merged_cl} : {vt}):"));
    st.define_typed(res.id, merged_cl, vt, plan);
}

/// Emits the cold `^miss_lbl` runtime lookup and `^upd_lbl` 2-word slot update blocks for
/// [`emit_lookup_method_cached_llvm`].
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `labels` - Pair `(miss_lbl, done_lbl)` block labels.
/// * `call_vals` - Tuple `(rv, rv_i64, hv, cv)` receiver, hash, and slot SSA names.
/// * `guards` - Tuple `(c0, is_even, is_nz)` SSA names for pointer guard reuse.
/// * `slot_ptrs` - Pair `(cache_ptr, cl_slot_ptr)` global cache pointers.
pub(super) fn emit_lookup_method_cache_miss_blocks(
    st: &mut FnEmitState,
    labels: (&str, &str),
    call_vals: (&str, &str, &str, &str),
    guards: (&str, &str, &str),
    slot_ptrs: (&str, &str),
) {
    let vt = st.val_ty();
    let (miss_lbl, done_lbl) = labels;
    let (rv, rv_i64, hv, cv) = call_vals;
    let (c0, is_even, is_nz) = guards;
    let (cache_ptr, cl_slot_ptr) = slot_ptrs;

    st.lines.push(format!("  {miss_lbl}:"));
    let (resolved, is_ptr_miss, upd_lbl) = (st.fresh_val(), st.fresh_val(), st.fresh_block());
    st.lines.push(format!(
        "    {resolved} = llvm.call @olang_rt_lookup_method({rv}, {hv}, {cv}) : ({vt}, i64, i64) -> {vt}"
    ));
    st.lines.push(format!(
        "    {is_ptr_miss} = llvm.and {is_even}, {is_nz} : i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {is_ptr_miss}, {upd_lbl}, {done_lbl}({resolved} : {vt})"
    ));

    st.lines.push(format!("  {upd_lbl}:"));
    let upd_vt = emit_receiver_vtable_load(st, rv, rv_i64);
    st.lines
        .push(format!("    llvm.store {c0}, {cache_ptr} : i64, !llvm.ptr"));
    st.lines.push(format!(
        "    llvm.store {resolved}, {cl_slot_ptr} : {vt}, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {upd_vt}, {cache_ptr} : i64, !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.call @olang_rt_note_inline_method_cache({cache_ptr}) : (!llvm.ptr) -> ()"
    ));
    st.lines
        .push(format!("    llvm.br {done_lbl}({resolved} : {vt})"));
}

/// Emits a field-0 vtable word `i64` load from object receiver `rv` (`!llvm.ptr<1>` or `i64`).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `rv` - Receiver SSA name in `st.val_ty()`.
/// * `rv_i64` - Receiver SSA name coerced to `i64`.
///
/// # Returns
/// Loaded vtable `i64` SSA name.
pub(super) fn emit_receiver_vtable_load(st: &mut FnEmitState, rv: &str, rv_i64: &str) -> String {
    let out = st.fresh_val();
    if st.val_ty() == "!llvm.ptr<1>" {
        st.lines
            .push(format!("    {out} = llvm.load {rv} : !llvm.ptr<1> -> i64"));
    } else {
        let obj_ptr = st.fresh_val();
        st.lines.push(format!(
            "    {obj_ptr} = llvm.inttoptr {rv_i64} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {out} = llvm.load {obj_ptr} : !llvm.ptr -> i64"
        ));
    }
    out
}

/// Emits `oml.direct_call`, lowering self-recursive `musttail` calls to `llvm.br ^tail_loop_header`
/// when a separated prologue/loop header is active.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing block's operations.
/// * `op` - [`GenericOpView`] tuple carrying operands, result, and `callee` attribute.
pub(super) fn emit_direct_call_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (_op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let callee = match find_attr(attrs, "callee") {
        Some(MlirAttr::SymRef(s)) => s.clone(),
        _ => String::from("olang_direct_callee"),
    };
    let arg_tys: Vec<&'static str> = operands
        .iter()
        .map(|&op_s| lower_oml_type_to_llvm_str_with_mode(op_s.ty, st.gc_mode))
        .collect();
    let ret_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let sig_matches = st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == Some(ret_ty);
    if callee == st.fn_sym
        && is_tail == AttrFlag::Enabled
        && sig_matches
        && try_emit_self_tail_loop_br(st, operands)
    {
        return;
    }
    let callee_cc = resolve_callee_cconv(&callee, &mctx.fn_cconvs);
    let callee_is_leaf = st.gc_leaf_fns.contains(&callee);
    let callee_leaf = if callee_is_leaf {
        GcLeafStatus::GcLeaf
    } else {
        GcLeafStatus::MayTriggerGc
    };
    let cc_s = format_call_cconv_prefix(callee_cc);
    let tail_s = format_tail_attr(st, callee_cc, callee_leaf, &arg_tys, Some(ret_ty), is_tail);
    let mut arg_names = Vec::with_capacity(operands.len());
    for (&op_s, &aty) in operands.iter().zip(arg_tys.iter()) {
        arg_names.push(st.use_as_ty(op_s, aty));
    }
    let ext_leaf = if callee_is_leaf {
        GcLeafAttr::LeafNoGc
    } else {
        GcLeafAttr::MayCollect
    };
    mctx.register_extern_fn(&callee, &arg_tys, Some(ret_ty), ext_leaf, callee_cc);
    if is_tail == AttrFlag::Enabled {
        st.clear_all_active_roots();
    } else if !callee_is_leaf {
        st.pre_safepoint(mctx, plan, site_key);
    }
    let prev_elig = (is_tail == AttrFlag::Disabled && !callee_is_leaf)
        .then(|| st.enter_non_tail_fiber_elig(mctx));
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call{cc_s}{tail_s} @{callee}({}) : ({}) -> {ret_ty}",
        arg_names.join(", "),
        arg_tys.join(", ")
    ));
    if let Some(ref saved_elig) = prev_elig {
        st.exit_non_tail_fiber_elig(mctx, saved_elig);
    }
    if is_tail == AttrFlag::Disabled {
        if !callee_is_leaf {
            st.post_safepoint(plan, site_key);
        }
        st.define_typed(res.id, out, ret_ty, plan);
    } else {
        st.ssa_actual_tys.insert(res.id, ret_ty);
        st.ssa_names.insert(res.id, out);
    }
}

/// Emits `llvm.br ^tail_loop_header(...)` for a self-recursive `musttail` call when `st.tail_loop_param_tys` is active.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `call_operands` - Full call operand slice (including leading `%arg0` domain pointer when present).
///
/// # Returns
/// `true` if `llvm.br ^tail_loop_header` was emitted.
pub(super) fn try_emit_self_tail_loop_br(st: &mut FnEmitState, call_operands: &[SsaVal]) -> bool {
    let Some(loop_tys) = st.tail_loop_param_tys.clone() else {
        return false;
    };
    let skip_cnt = call_operands.len().saturating_sub(loop_tys.len());
    let forwarded = call_operands.get(skip_cnt..).unwrap_or_default();
    let mut names = Vec::with_capacity(loop_tys.len());
    for (&arg_s, &lty) in forwarded.iter().zip(loop_tys.iter()) {
        names.push(st.use_as_ty(arg_s, lty));
    }
    if loop_tys.is_empty() {
        st.lines.push(String::from("    llvm.br ^tail_loop_header"));
    } else {
        st.lines.push(format!(
            "    llvm.br ^tail_loop_header({} : {})",
            names.join(", "),
            loop_tys.join(", ")
        ));
    }
    st.emitted_self_tail_br = true;
    true
}

/// Resolves a 0-capture `code_sym` + `arity` into its deduplicated `@__olang_static_clos_<idx>` global symbol.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `code_sym` - Target code symbol name.
/// * `arity` - Uncurried closure parameter arity.
///
/// # Returns
/// Static closure global symbol name.
pub(super) fn resolve_static_closure_global_sym(
    mctx: &mut ModuleEmitCtx,
    st: &FnEmitState,
    code_sym: &str,
    arity: i64,
) -> String {
    let vt = st.val_ty();
    let (effective_code_sym, is_uniform) = if let Some(ushim) =
        mctx.try_ensure_uniform_closure_shim(code_sym, (arity, 0, 2), vt, &st.gc_leaf_fns)
    {
        (ushim, true)
    } else if resolve_callee_cconv(code_sym, &mctx.fn_cconvs) == LlvmCallingConv::TailCc {
        (
            mctx.ensure_ccc_shim_for_module_fn(code_sym, &st.gc_leaf_fns),
            false,
        )
    } else {
        (code_sym.to_owned(), false)
    };
    let tagged_arity = if is_uniform {
        arity | (1_i64 << 61)
    } else {
        arity
    };
    mctx.alloc_static_closure_global(effective_code_sym, tagged_arity)
}

/// Emits a static read-only `@__olang_static_clos_<idx>` field-0 pointer reference.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res_id` - Destination `oml.alloc_closure` SSA ID.
/// * `code_sym` - Target code symbol name.
/// * `arity` - Closure parameter arity.
pub(super) fn emit_static_closure_ref_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res_id: u32,
    code_sym: &str,
    arity: i64,
) {
    let clos_sym = resolve_static_closure_global_sym(mctx, st, code_sym, arity);
    emit_global_block_field0_ref(st, plan, res_id, &clos_sym);
}

/// Emits `addressof @<sym> + 8` (`Field 0` of a static constant block) into `res_id`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res_id` - Destination SSA ID.
/// * `sym` - Static global block symbol name.
pub(super) fn emit_global_block_field0_ref(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res_id: u32,
    sym: &str,
) {
    let vt = st.val_ty();
    let p = st.fresh_val();
    let base_i = st.fresh_val();
    let c8 = st.fresh_val();
    let fld0 = st.fresh_val();
    st.lines
        .push(format!("    {p} = llvm.mlir.addressof @{sym} : !llvm.ptr"));
    st.lines.push(format!(
        "    {base_i} = llvm.ptrtoint {p} : !llvm.ptr to i64"
    ));
    st.lines
        .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines
        .push(format!("    {fld0} = llvm.add {base_i}, {c8} : i64"));
    let coerced = st.coerce_ssa(fld0, "i64", vt);
    st.define_typed(res_id, coerced, vt, plan);
}

/// Resolves the `(code_ptr_ssa, is_uniform_clos)` pair for [`emit_alloc_closure_llvm`].
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `code_s` - Closure code-pointer [`SsaVal`].
/// * `ar_s` - Closure arity/packed-info [`SsaVal`].
/// * `env_len` - Number of trailing environment words passed to `oml.alloc_closure`.
///
/// # Returns
/// Pair `(code_ptr_ssa_name, uses_uniform_abi)`.
pub(super) fn resolve_closure_code_ptr_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    code_s: SsaVal,
    ar_s: SsaVal,
    env_len: usize,
) -> (String, bool) {
    let vt = st.val_ty();
    let orig_sym_opt = st
        .orig_fn_syms
        .get(&code_s.id)
        .or_else(|| st.known_c_syms.get(&code_s.id))
        .cloned();
    if let Some(ref orig_sym) = orig_sym_opt
        && let Some(&ar_packed) = st.const_i64.get(&ar_s.id)
        && ar_packed > 0
    {
        let packed_env_start = ar_packed >> 32;
        let (arity_k, num_caps, rel_env_start) = if packed_env_start >= 2 {
            let infix_pad = usize::try_from(packed_env_start.saturating_sub(2)).unwrap_or(0);
            (
                ar_packed & 0xFFFF_FFFF,
                env_len.saturating_sub(infix_pad),
                packed_env_start,
            )
        } else {
            (ar_packed, env_len, 2)
        };
        if let Some(shim_sym) = mctx.try_ensure_uniform_closure_shim(
            orig_sym,
            (arity_k, num_caps, rel_env_start),
            vt,
            &st.gc_leaf_fns,
        ) {
            let pv = st.fresh_val();
            st.lines.push(format!(
                "    {pv} = llvm.mlir.addressof @{shim_sym} : !llvm.ptr"
            ));
            return (pv, true);
        }
    }
    if let Some(orig_sym) = orig_sym_opt
        && st.closure_only_c_ptrs.contains(&code_s.id)
    {
        let addr_sym = if mctx.module_fns.contains_key(&orig_sym)
            && mctx.fn_cconvs.get(&orig_sym) == Some(&LlvmCallingConv::TailCc)
        {
            mctx.ensure_ccc_shim_for_module_fn(&orig_sym, &st.gc_leaf_fns)
        } else {
            if !mctx.module_fns.contains_key(&orig_sym) && !mctx.extern_fns.contains_key(&orig_sym)
            {
                mctx.extern_globals.insert(orig_sym.clone());
            }
            orig_sym
        };
        let pv = st.fresh_val();
        st.lines.push(format!(
            "    {pv} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
        ));
        return (pv, false);
    }
    (st.use_as_ty(code_s, "!llvm.ptr"), false)
}

/// Lowers `oml.alloc_closure` inline bump allocation and code/arity/environment initialization.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, header, code_ptr, arity, env...]`.
/// * `results` - `[closure_val]`.
pub(super) fn emit_alloc_closure_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let hdr_s = oml_op_at(operands, 1);
    let code_s = oml_op_at(operands, 2);
    let ar_s = oml_op_at(operands, 3);
    let res = oml_op_at(results, 0);
    if let Some((code_sym, arity)) = plan.static_closures.get(&res.id) {
        emit_static_closure_ref_llvm(mctx, st, plan, res.id, code_sym, *arity);
        return;
    }
    let env_ops = operands.get(4..).unwrap_or_default();
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let hdr_v = st.use_as_i64(hdr_s);
    let vt = st.val_ty();
    let (code_v, is_uniform_clos) =
        resolve_closure_code_ptr_llvm(mctx, st, code_s, ar_s, env_ops.len());
    let ar_v = st.use_as_i64(ar_s);
    let total_words = i64::try_from(env_ops.len()).unwrap_or(0).saturating_add(3);
    let byte_sz = total_words.saturating_mul(8);
    let bsz_v = st.fresh_val();
    st.lines.push(format!(
        "    {bsz_v} = llvm.mlir.constant({byte_sz} : i64) : i64"
    ));
    let cl_blk = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz_v, &hdr_v);
    let code_int = st.fresh_val();
    st.lines.push(format!(
        "    {code_int} = llvm.ptrtoint {code_v} : !llvm.ptr to i64"
    ));
    let (bptr, ptr_ty) = if vt == "!llvm.ptr<1>" {
        (cl_blk.clone(), "!llvm.ptr<1>")
    } else {
        let bp = st.fresh_val();
        st.lines.push(format!(
            "    {bp} = llvm.inttoptr {cl_blk} : i64 to !llvm.ptr"
        ));
        (bp, "!llvm.ptr")
    };
    st.lines
        .push(format!("    llvm.store {code_int}, {bptr} : i64, {ptr_ty}"));
    let idx1 = st.fresh_val();
    let ar_shl = st.fresh_val();
    let ar_imm_base = st.fresh_val();
    let p1 = st.fresh_val();
    st.lines
        .push(format!("    {idx1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {ar_shl} = llvm.shl {ar_v}, {idx1} : i64"));
    st.lines.push(format!(
        "    {ar_imm_base} = llvm.or {ar_shl}, {idx1} : i64"
    ));
    let ar_imm = if is_uniform_clos {
        let ubit = st.fresh_val();
        let tagged = st.fresh_val();
        st.lines.push(format!(
            "    {ubit} = llvm.mlir.constant({UNIFORM_CLOS_ABI_TAG_I64} : i64) : i64"
        ));
        st.lines.push(format!(
            "    {tagged} = llvm.or {ar_imm_base}, {ubit} : i64"
        ));
        tagged
    } else {
        ar_imm_base
    };
    st.lines.push(format!(
        "    {p1} = llvm.getelementptr {bptr}[{idx1}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
    ));
    st.lines
        .push(format!("    llvm.store {ar_imm}, {p1} : i64, {ptr_ty}"));
    for (e_idx, &env_s) in env_ops.iter().enumerate() {
        let env_ty = if plan.immediates.contains(&env_s.id) {
            "i64"
        } else {
            vt
        };
        let ev = st.use_as_ty(env_s, env_ty);
        let slot = i64::try_from(e_idx).unwrap_or(0).saturating_add(2);
        let sc = st.fresh_val();
        let sp = st.fresh_val();
        st.lines
            .push(format!("    {sc} = llvm.mlir.constant({slot} : i64) : i64"));
        st.lines.push(format!(
            "    {sp} = llvm.getelementptr {bptr}[{sc}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
        ));
        st.lines
            .push(format!("    llvm.store {ev}, {sp} : {env_ty}, {ptr_ty}"));
    }
    st.define_typed(res.id, cl_blk, vt, plan);
}

/// Loads `(h_raw, cl_ptr, ptr_ty)` from closure block `(cl_val, cl_i64)` under active pointer representation.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cl_val` - Closure SSA name in `st.val_ty()`.
/// * `cl_i64` - Closure SSA name in `i64`.
///
/// # Returns
/// Triple `(h_raw_ssa, cl_ptr_ssa, ptr_ty_str)`.
pub(super) fn load_closure_header_and_ptr(
    st: &mut FnEmitState,
    cl_val: &str,
    cl_i64: &str,
) -> (String, String, &'static str) {
    let h_ptr = st.fresh_val();
    let h_raw = st.fresh_val();
    if st.val_ty() == "!llvm.ptr<1>" {
        let neg1 = st.fresh_val();
        st.lines
            .push(format!("    {neg1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {h_ptr} = llvm.getelementptr {cl_val}[{neg1}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        st.lines.push(format!(
            "    {h_raw} = llvm.load {h_ptr} : !llvm.ptr<1> -> i64"
        ));
        (h_raw, cl_val.to_owned(), "!llvm.ptr<1>")
    } else {
        let c8 = st.fresh_val();
        let h_addr = st.fresh_val();
        let bp = st.fresh_val();
        st.lines
            .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
        st.lines
            .push(format!("    {h_addr} = llvm.sub {cl_i64}, {c8} : i64"));
        st.lines.push(format!(
            "    {h_ptr} = llvm.inttoptr {h_addr} : i64 to !llvm.ptr"
        ));
        st.lines.push(format!(
            "    {h_raw} = llvm.load {h_ptr} : !llvm.ptr -> i64"
        ));
        st.lines.push(format!(
            "    {bp} = llvm.inttoptr {cl_i64} : i64 to !llvm.ptr"
        ));
        (h_raw, bp, "!llvm.ptr")
    }
}

/// Emits the header (`Closure_tag` / `Infix_tag`), uniform `closinfo` arity, and non-null `code_ptr`
/// guard block for [`emit_inline_apply_fast_path`].
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cl_pair` - Pair `(cl_val, cl_i64)` holding the closure as `val_ty()` and `i64`.
/// * `consts` - Pair `(c0, c1)` of `0 : i64` and `1 : i64` SSA names.
/// * `expected_closinfo` - Expected uniform `closinfo` word `UNIFORM_CLOS_ABI_TAG_I64 | ((arity << 1) | 1)`.
/// * `labels` - Pair `(dispatch_lbl, slow_lbl)` block labels.
///
/// # Returns
/// Loaded `code_w` (`i64`) SSA name for single-branch uniform indirect dispatch.
pub(super) fn emit_apply_hdr_check_block(
    st: &mut FnEmitState,
    cl_pair: (&str, &str),
    consts: (&str, &str),
    expected_closinfo: i64,
    labels: (&str, &str),
) -> String {
    let (cl_val, cl_i64) = cl_pair;
    let (c0, c1) = consts;
    let (dispatch_lbl, slow_lbl) = labels;
    let (c255, c247, c_not2, c_ar, c_ar_mask) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (tag_b, tag_diff, tag_masked, tag_ok) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (info_ptr, info_w, info_masked, ar_ok, code_w) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (code_nz, tag_and_ar, fast_ok) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
    st.lines
        .push(format!("    {c255} = llvm.mlir.constant(255 : i64) : i64"));
    st.lines
        .push(format!("    {c247} = llvm.mlir.constant(247 : i64) : i64"));
    st.lines
        .push(format!("    {c_not2} = llvm.mlir.constant(-3 : i64) : i64"));
    st.lines.push(format!(
        "    {c_ar} = llvm.mlir.constant({expected_closinfo} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {c_ar_mask} = llvm.mlir.constant({UNIFORM_CLOS_ARITY_MASK_I64} : i64) : i64"
    ));
    let (h_raw, cl_ptr, ptr_ty) = load_closure_header_and_ptr(st, cl_val, cl_i64);
    st.lines
        .push(format!("    {tag_b} = llvm.and {h_raw}, {c255} : i64"));
    st.lines
        .push(format!("    {tag_diff} = llvm.sub {tag_b}, {c247} : i64"));
    st.lines.push(format!(
        "    {tag_masked} = llvm.and {tag_diff}, {c_not2} : i64"
    ));
    st.lines.push(format!(
        r#"    {tag_ok} = llvm.icmp "eq" {tag_masked}, {c0} : i64"#
    ));
    st.lines.push(format!(
        "    {info_ptr} = llvm.getelementptr {cl_ptr}[{c1}] : ({ptr_ty}, i64) -> {ptr_ty}, i64"
    ));
    st.lines.push(format!(
        "    {info_w} = llvm.load {info_ptr} : {ptr_ty} -> i64"
    ));
    st.lines.push(format!(
        "    {info_masked} = llvm.and {info_w}, {c_ar_mask} : i64"
    ));
    st.lines.push(format!(
        r#"    {ar_ok} = llvm.icmp "eq" {info_masked}, {c_ar} : i64"#
    ));
    st.lines.push(format!(
        "    {code_w} = llvm.load {cl_ptr} : {ptr_ty} -> i64"
    ));
    st.lines.push(format!(
        r#"    {code_nz} = llvm.icmp "ne" {code_w}, {c0} : i64"#
    ));
    st.lines.push(format!(
        "    {tag_and_ar} = llvm.and {tag_ok}, {ar_ok} : i1"
    ));
    st.lines.push(format!(
        "    {fast_ok} = llvm.and {tag_and_ar}, {code_nz} : i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {fast_ok}, {dispatch_lbl}, {slow_lbl}"
    ));
    code_w
}

/// Emits the single-branch uniform `(ds, clos_ptr, arg_0, ..., arg_{N-1})` indirect call block
/// for [`emit_inline_apply_fast_path`] (`1` `call_indirect` signature per arity on WebAssembly).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `labels` - Pair `(dispatch_lbl, done_lbl)` of fast and merge block labels.
/// * `code_w` - Loaded `code_ptr` (`i64`) SSA name from [`emit_apply_hdr_check_block`].
/// * `ds_and_cl` - Pair `(ds_v, cl_val)` of `!llvm.ptr` domain state and `val_ty()` closure pointer.
/// * `arg_vals` - Supplied argument `val_ty()` SSA names (`1..=4`).
/// * `is_tail` - Whether the call site is in tail position.
pub(super) fn emit_inline_uniform_apply_call(
    st: &mut FnEmitState,
    labels: (&str, &str),
    code_w: &str,
    ds_and_cl: (&str, &str),
    arg_vals: &[String],
    is_tail: AttrFlag,
) {
    let vt = st.val_ty();
    let (dispatch_lbl, done_lbl) = labels;
    let (ds_v, cl_val) = ds_and_cl;
    st.lines.push(format!("  {dispatch_lbl}:"));
    let code_fn = st.fresh_val();
    st.lines.push(format!(
        "    {code_fn} = llvm.inttoptr {code_w} : i64 to !llvm.ptr"
    ));
    let mut all_call_args = Vec::with_capacity(arg_vals.len().saturating_add(2));
    all_call_args.push(ds_v.to_owned());
    all_call_args.push(cl_val.to_owned());
    all_call_args.extend(arg_vals.iter().cloned());
    let mut param_tys = Vec::with_capacity(all_call_args.len());
    param_tys.push("!llvm.ptr");
    param_tys.resize(all_call_args.len(), vt);
    let arm_tail = format_tail_attr(
        st,
        LlvmCallingConv::Ccc,
        GcLeafStatus::MayTriggerGc,
        &param_tys,
        Some(vt),
        is_tail,
    );
    let fast_out = st.fresh_val();
    st.lines.push(format!(
        "    {fast_out} = llvm.call{arm_tail} {code_fn}({}) : !llvm.ptr, ({}) -> {vt}",
        all_call_args.join(", "),
        param_tys.join(", ")
    ));
    if arm_tail == " musttail" {
        st.lines.push(format!("    llvm.return {fast_out} : {vt}"));
    } else {
        st.lines
            .push(format!("    llvm.br {done_lbl}({fast_out} : {vt})"));
    }
}

/// Emits the single-branch uniform exact-arity (`1..=4`) closure fast path falling back to `@olang_rt_apply1..4`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `rt_sym` - Fallback runtime symbol (`"olang_rt_apply1"`..`"olang_rt_apply4"`).
/// * `call_names` - Tuple `(ds_v, cl_val, cl_i64, arg_vals, res_id)`.
/// * `is_tail` - Whether the call site is in tail position.
pub(super) fn emit_inline_apply_fast_path(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    rt_sym: &'static str,
    call_names: (&str, &str, &str, &[String], u32),
    is_tail: AttrFlag,
) {
    let vt = st.val_ty();
    let (ds_v, cl_val, cl_i64, arg_vals, res_id) = call_names;
    let mut sig = Vec::with_capacity(arg_vals.len().saturating_add(2));
    sig.push("!llvm.ptr");
    sig.resize(arg_vals.len().saturating_add(2), vt);
    mctx.require_rt_fn(rt_sym, &sig, Some(vt));
    let prev_elig = if is_tail == AttrFlag::Enabled {
        st.clear_all_active_roots();
        String::new()
    } else {
        st.pre_safepoint(mctx, plan, site_key);
        st.enter_non_tail_fiber_elig_with_ds(ds_v)
    };

    let (c0, c1, tag_bit, is_even, is_nz, is_ptr) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    let (chk_lbl, dispatch_lbl, slow_lbl, done_lbl) = (
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
        st.fresh_block(),
    );

    st.lines
        .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {tag_bit} = llvm.and {cl_i64}, {c1} : i64"));
    st.lines.push(format!(
        r#"    {is_even} = llvm.icmp "eq" {tag_bit}, {c0} : i64"#
    ));
    st.lines.push(format!(
        r#"    {is_nz} = llvm.icmp "ne" {cl_i64}, {c0} : i64"#
    ));
    st.lines
        .push(format!("    {is_ptr} = llvm.and {is_even}, {is_nz} : i1"));
    st.lines
        .push(format!("    llvm.cond_br {is_ptr}, {chk_lbl}, {slow_lbl}"));

    st.lines.push(format!("  {chk_lbl}:"));
    let expected_closinfo =
        UNIFORM_CLOS_ABI_TAG_I64 | ((i64::try_from(arg_vals.len()).unwrap_or(1) << 1) | 1);
    let code_w = emit_apply_hdr_check_block(
        st,
        (cl_val, cl_i64),
        (&c0, &c1),
        expected_closinfo,
        (&dispatch_lbl, &slow_lbl),
    );

    emit_inline_uniform_apply_call(
        st,
        (&dispatch_lbl, &done_lbl),
        &code_w,
        (ds_v, cl_val),
        arg_vals,
        is_tail,
    );

    st.lines.push(format!("  {slow_lbl}:"));
    let slow_tail = format_tail_attr(
        st,
        LlvmCallingConv::Ccc,
        GcLeafStatus::MayTriggerGc,
        &sig,
        Some(vt),
        is_tail,
    );
    let slow_out = st.fresh_val();
    let args_str = arg_vals.join(", ");
    let sig_str = sig.join(", ");
    st.lines.push(format!(
        "    {slow_out} = llvm.call{slow_tail} @{rt_sym}({ds_v}, {cl_val}, {args_str}) : ({sig_str}) -> {vt}"
    ));
    if slow_tail == " musttail" {
        st.lines.push(format!("    llvm.return {slow_out} : {vt}"));
    } else {
        st.lines
            .push(format!("    llvm.br {done_lbl}({slow_out} : {vt})"));
    }

    let merged_out = st.fresh_val();
    st.lines.push(format!("  {done_lbl}({merged_out} : {vt}):"));
    if is_tail == AttrFlag::Enabled {
        st.ssa_actual_tys.insert(res_id, vt);
        st.ssa_names.insert(res_id, merged_out);
    } else {
        st.exit_non_tail_fiber_elig_with_ds(ds_v, &prev_elig);
        st.post_safepoint(plan, site_key);
        st.define_typed(res_id, merged_out, vt, plan);
    }
}
