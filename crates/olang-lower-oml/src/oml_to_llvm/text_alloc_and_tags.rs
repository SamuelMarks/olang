// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Textual LLVM MLIR inline nursery bump allocation, float array GEPs, write barriers, and safepoints.

use super::gc_liveness::GcLivenessPlan;
use super::text_data_and_floats::{
    emit_alloc_small_llvm, emit_field_gep, emit_header_llvm_op, emit_runtime_and_atomic_llvm_op,
};
use super::{
    DOMAIN_YOUNG_END_WORD, DOMAIN_YOUNG_LIMIT_WORD, DOMAIN_YOUNG_START_WORD, FnEmitState,
    ModuleEmitCtx, NurseryCursorCache, lower_oml_type_to_llvm_str_with_mode,
};
use crate::hloml_passes::find_attr;
use crate::oml_passes::oml_op_at;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::BoundsCheckMode;
use olang_types::GcLeafStatus;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;
use olang_types::ocaml_abi::BlockTag;

/// Checks whether operation `op_idx` in `ops` is in exact OCaml tail-call position (`return %res` follows).
///
/// # Arguments
/// * `ops` - Basic block operation slice.
/// * `op_idx` - Candidate call operation index.
/// * `call_res` - Optional single result [`SsaVal`] of the call.
/// * `trap_depth` - Active exception trap depth (`0` required for tail call).
///
/// # Returns
/// [`AttrFlag::Enabled`] if the call result is returned directly without intervening side effects.
pub(super) fn check_tail_position(
    ops: &[OpKind],
    op_idx: usize,
    call_res: Option<SsaVal>,
    trap_depth: u32,
) -> AttrFlag {
    if trap_depth > 0 {
        return AttrFlag::Disabled;
    }
    match (call_res, ops.get(op_idx.saturating_add(1))) {
        (Some(r), Some(OpKind::FuncReturn { operands })) if matches!(operands.as_slice(), [o] if o.id == r.id) => {
            AttrFlag::Enabled
        }
        (None, Some(OpKind::FuncReturn { operands })) if operands.is_empty() => AttrFlag::Enabled,
        _ => AttrFlag::Disabled,
    }
}

/// Formats the ` musttail` / ` tail` prefix modifier for an `llvm.call` instruction.
///
/// Selects `musttail` when `is_tail == AttrFlag::Enabled`, caller/callee calling conventions,
/// parameter types, and return types match identically, and LLVM's `musttail` invariants hold
/// (always under `ShadowStackFallback`, or for `GcLeaf`-to-`GcLeaf` calls without local stack
/// `alloca`s under `StatepointStackmaps`), falling back to `tail` otherwise.
///
/// # Arguments
/// * `st` - Enclosing [`FnEmitState`].
/// * `callee_cc` - Callee [`LlvmCallingConv`].
/// * `callee_leaf` - Callee [`GcLeafStatus`].
/// * `arg_tys` - Call argument LLVM type strings.
/// * `ret_ty` - Call return LLVM type string (`None` for void).
/// * `is_tail` - Whether the call is in tail position.
///
/// # Returns
/// Tail-call modifier string (`" musttail"`, `" tail"`, or `""` for non-tail calls).
pub(super) fn format_tail_attr(
    st: &FnEmitState,
    callee_cc: LlvmCallingConv,
    callee_leaf: GcLeafStatus,
    arg_tys: &[&str],
    ret_ty: Option<&str>,
    is_tail: AttrFlag,
) -> &'static str {
    if is_tail == AttrFlag::Disabled {
        return "";
    }
    let can_musttail = st.fn_cconv == callee_cc
        && match st.gc_mode {
            GcRootLoweringMode::ShadowStackFallback => true,
            GcRootLoweringMode::WasmLinearShadowStack => st.stack_block_ptrs.is_empty(),
            GcRootLoweringMode::StatepointStackmaps => {
                callee_leaf == GcLeafStatus::GcLeaf
                    && st.gc_leaf_fns.contains(&st.fn_sym)
                    && st.stack_block_ptrs.is_empty()
            }
        };
    if can_musttail && st.fn_param_tys.as_slice() == arg_tys && st.fn_ret_ty == ret_ty {
        " musttail"
    } else {
        " tail"
    }
}

/// Resolves `(young_ptr, young_limit, had_dirty_prev)` from [`FnEmitState::nursery_cache`] or loads `ds[0..1]`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_name` - `%domain` `!llvm.ptr` SSA name.
///
/// # Returns
/// Triple `(young_ptr_ssa, young_limit_ssa, had_dirty_prev)`.
pub(super) fn load_or_reuse_nursery_cursor(
    st: &mut FnEmitState,
    ds_name: &str,
) -> (String, String, bool) {
    match st.nursery_cache.take() {
        Some(c) if c.ds_name == ds_name => return (c.young_ptr, c.young_limit, true),
        Some(other) => {
            st.lines.push(format!(
                "    llvm.store {}, {} : i64, !llvm.ptr",
                other.young_ptr, other.ds_name
            ));
        }
        None => {}
    }
    let loaded_yp = st.fresh_val();
    let c1 = st.fresh_val();
    let lim_gep = st.fresh_val();
    let loaded_ylim = st.fresh_val();
    st.lines.push(format!(
        "    {loaded_yp} = llvm.load {ds_name} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {lim_gep} = llvm.getelementptr {ds_name}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {loaded_ylim} = llvm.load {lim_gep} : !llvm.ptr -> i64"
    ));
    (loaded_yp, loaded_ylim, false)
}

/// Expands inline minor-heap bump allocation (`young_ptr - byte_size >= young_limit`) with cold
/// `@olang_rt_call_gc` slow-path and frametable spill/reload.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` key.
/// * `ds_name` - `%domain` `!llvm.ptr` SSA name.
/// * `byte_size_name` - Allocation byte count `i64` SSA name.
/// * `first_hdr_name` - 64-bit header word `i64` written at `[new_young_ptr]`.
///
/// # Returns
/// Allocated `!oml.value` (`i64` field-0 address `new_young_ptr + 8`).
pub(super) fn emit_inline_bump_alloc(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    ds_name: &str,
    byte_size_name: &str,
    first_hdr_name: &str,
) -> String {
    mctx.require_rt_fn("olang_rt_call_gc", &["!llvm.ptr", "i64"], None);
    let (yp, ylim, had_dirty_prev) = load_or_reuse_nursery_cursor(st, ds_name);

    let cand = st.fresh_val();
    let fits = st.fresh_val();
    let slow_lbl = st.fresh_block();
    let fast_lbl = st.fresh_block();
    let fast_yp = st.fresh_val();
    let fast_ylim = st.fresh_val();

    st.lines.push(format!(
        "    {cand} = llvm.sub {yp}, {byte_size_name} : i64"
    ));
    st.lines.push(format!(
        r#"    {fits} = llvm.icmp "uge" {cand}, {ylim} : i64"#
    ));
    st.lines.push(format!(
        "    llvm.cond_br {fits} weights([2000, 1]), {fast_lbl}({cand}, {ylim} : i64, i64), {slow_lbl}"
    ));

    // Cold minor-GC slow-path: commit any prior cluster updates to `ds[0]` before calling `@olang_rt_call_gc`!
    st.lines.push(format!("  {slow_lbl}:"));
    if had_dirty_prev {
        st.lines
            .push(format!("    llvm.store {yp}, {ds_name} : i64, !llvm.ptr"));
    }
    st.pre_safepoint_cold(mctx, plan, site_key);
    st.lines.push(format!(
        "    llvm.call @olang_rt_call_gc({ds_name}, {byte_size_name}) : (!llvm.ptr, i64) -> ()"
    ));
    let retry_yp = st.fresh_val();
    let retry_c1 = st.fresh_val();
    let retry_lim_gep = st.fresh_val();
    let retry_ylim = st.fresh_val();
    let retry_cand = st.fresh_val();
    st.lines.push(format!(
        "    {retry_yp} = llvm.load {ds_name} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {retry_c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {retry_lim_gep} = llvm.getelementptr {ds_name}[{retry_c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {retry_ylim} = llvm.load {retry_lim_gep} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {retry_cand} = llvm.sub {retry_yp}, {byte_size_name} : i64"
    ));
    st.lines.push(format!(
        "    llvm.br {fast_lbl}({retry_cand}, {retry_ylim} : i64, i64)"
    ));

    // Fast-path merge: keep `(fast_yp, fast_ylim)` pinned in SSA registers across consecutive allocations,
    // store header at `[fast_yp]`, reload GC roots if needed, and return `fast_yp + 8`.
    st.lines
        .push(format!("  {fast_lbl}({fast_yp}: i64, {fast_ylim}: i64):"));
    st.nursery_cache = Some(NurseryCursorCache {
        ds_name: ds_name.to_owned(),
        young_ptr: fast_yp.clone(),
        young_limit: fast_ylim,
    });
    let hdr_ptr = st.fresh_val();
    st.lines.push(format!(
        "    {hdr_ptr} = llvm.inttoptr {fast_yp} : i64 to !llvm.ptr"
    ));
    st.lines.push(format!(
        "    llvm.store {first_hdr_name}, {hdr_ptr} : i64, !llvm.ptr"
    ));
    st.post_safepoint(plan, site_key);

    let c8 = st.fresh_val();
    let blk_val = st.fresh_val();
    st.lines
        .push(format!("    {c8} = llvm.mlir.constant(8 : i64) : i64"));
    st.lines
        .push(format!("    {blk_val} = llvm.add {fast_yp}, {c8} : i64"));
    let vt = st.val_ty();
    st.coerce_ssa(blk_val, "i64", vt)
}

/// Borrowed view `(op_name, operands, results, attrs)` of a generic operation being lowered.
pub(super) type GenericOpView<'a> = (
    &'a str,
    &'a [SsaVal],
    &'a [SsaVal],
    &'a [(String, MlirAttr)],
);

/// Returns `true` if `op_name` is a pure/local/bump-allocation operation that safely keeps
/// [`FnEmitState::nursery_cache`] pinned in SSA registers without flushing `young_ptr` to `ds[0]`.
///
/// # Arguments
/// * `op_name` - Generic operation name.
///
/// # Returns
/// `true` when `op_name` cannot trigger non-bump GC, calls, exceptions, or `caml_modify` checks.
pub(super) fn preserves_pinned_nursery_cursor(op_name: &str) -> bool {
    matches!(
        op_name,
        "arith.constant"
            | "builtin.unrealized_conversion_cast"
            | "oml.tag_int"
            | "oml.untag_int"
            | "oml.make_header"
            | "oml.is_immediate"
            | "oml.is_block"
            | "oml.header_tag"
            | "oml.header_wosize"
            | "oml.load_field"
            | "oml.store_init"
            | "oml.box_float"
            | "oml.unbox_float"
            | "oml.alloc_small"
            | "oml.alloc_closure"
            | "oml.alloc_stack_block"
            | "oml.frametable_anchor"
            | "llvm.add"
            | "llvm.sub"
            | "llvm.mul"
            | "llvm.and"
            | "llvm.or"
            | "llvm.xor"
            | "llvm.shl"
            | "llvm.lshr"
            | "llvm.ashr"
            | "llvm.icmp"
            | "llvm.fcmp"
            | "llvm.fadd"
            | "llvm.fsub"
            | "llvm.fmul"
            | "llvm.fdiv"
            | "llvm.fneg"
            | "llvm.bitcast"
            | "llvm.sitofp"
            | "llvm.fptosi"
            | "llvm.zext"
            | "llvm.sext"
            | "llvm.trunc"
    )
}

/// Lowers constants, casts, immediate bit tagging, and GC header inspection ops to `llvm` dialect.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice (for tail-position detection).
/// * `op` - [`GenericOpView`] tuple.
pub(super) fn emit_generic_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, attrs) = op;
    if !preserves_pinned_nursery_cursor(op_name) {
        st.flush_nursery_cursor();
    }

    match op_name {
        "arith.constant" => emit_arith_const_llvm(st, results, attrs),
        "builtin.unrealized_conversion_cast" => {
            emit_conversion_cast_llvm(mctx, st, plan, operands, results, attrs);
        }
        "oml.tag_int" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let wide = st.use_as_i64(src);
            let c1 = st.fresh_val();
            let shl = st.fresh_val();
            let tagged = st.fresh_val();
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {shl} = llvm.shl {wide}, {c1} : i64"));
            st.lines
                .push(format!("    {tagged} = llvm.or {shl}, {c1} : i64"));
            st.define_typed(res.id, tagged, "i64", plan);
        }
        "oml.untag_int" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let sv = st.use_as_i64(src);
            let c1 = st.fresh_val();
            let ashr = st.fresh_val();
            st.lines
                .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
            st.lines
                .push(format!("    {ashr} = llvm.ashr {sv}, {c1} : i64"));
            let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
            let out_v = st.coerce_ssa(ashr, "i64", dst_ty);
            st.define_typed(res.id, out_v, dst_ty, plan);
        }
        "oml.is_immediate" | "oml.is_block" => {
            let src = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let cmp = if st.stack_block_ptrs.contains_key(&src.id) {
                let c_bool = st.fresh_val();
                let lit = if op_name == "oml.is_block" {
                    "true"
                } else {
                    "false"
                };
                st.lines
                    .push(format!("    {c_bool} = llvm.mlir.constant({lit}) : i1"));
                c_bool
            } else {
                let sv = st.use_as_i64(src);
                let c1 = st.fresh_val();
                let c0 = st.fresh_val();
                let bit = st.fresh_val();
                let cmp = st.fresh_val();
                let pred = if op_name == "oml.is_immediate" {
                    "ne"
                } else {
                    "eq"
                };
                st.lines
                    .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
                st.lines
                    .push(format!("    {c0} = llvm.mlir.constant(0 : i64) : i64"));
                st.lines
                    .push(format!("    {bit} = llvm.and {sv}, {c1} : i64"));
                st.lines.push(format!(
                    r#"    {cmp} = llvm.icmp "{pred}" {bit}, {c0} : i64"#
                ));
                cmp
            };
            let dst_ty = st.preferred_ssa_ty(res, plan);
            let out_v = st.coerce_ssa(cmp, "i1", dst_ty);
            st.define_typed(res.id, out_v, dst_ty, plan);
        }
        _ => emit_heap_and_barrier_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Emits `llvm.mlir.constant` for `arith.constant`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `results` - Single result slice.
/// * `attrs` - Constant attribute slice.
pub(super) fn emit_arith_const_llvm(
    st: &mut FnEmitState,
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let res = oml_op_at(results, 0);
    let tmp = st.fresh_val();
    let actual_ty = match find_attr(attrs, "value") {
        Some(MlirAttr::Flag(AttrFlag::Enabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(true) : i1"));
            "i1"
        }
        Some(MlirAttr::Flag(AttrFlag::Disabled)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(false) : i1"));
            "i1"
        }
        Some(MlirAttr::I8(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i8) : i8"));
            "i8"
        }
        Some(MlirAttr::I32(v)) => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i32) : i32"));
            "i32"
        }
        Some(MlirAttr::I64(v)) => {
            st.const_i64.insert(res.id, *v);
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant({v} : i64) : i64"));
            "i64"
        }
        Some(MlirAttr::F64Bits(bits)) => {
            st.lines.push(format!(
                "    {tmp} = llvm.mlir.constant(0x{bits:016X} : f64) : f64"
            ));
            "f64"
        }
        _ => {
            st.lines
                .push(format!("    {tmp} = llvm.mlir.constant(0 : i64) : i64"));
            "i64"
        }
    };
    st.ssa_actual_tys.insert(res.id, actual_ty);
    st.ssa_names.insert(res.id, tmp);
}

/// Lowers `builtin.unrealized_conversion_cast` (including `{sym_name = "..."}` symbol address casts).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `operands` - Single source operand slice.
/// * `results` - Single result slice.
/// * `attrs` - Optional `sym_name` attribute slice.
pub(super) fn emit_conversion_cast_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let src = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    if let Some(MlirAttr::Str(sym)) = find_attr(attrs, "sym_name") {
        st.orig_fn_syms.insert(res.id, sym.clone());
        let vt = st.val_ty();
        if let (Some(MlirAttr::I64(u_ar)), Some(MlirAttr::I64(u_caps)), Some(MlirAttr::I64(u_rel))) = (
            find_attr(attrs, "uniform_clos_arity"),
            find_attr(attrs, "uniform_clos_caps"),
            find_attr(attrs, "uniform_clos_rel_env"),
        ) && let Some(ushim) = mctx.try_ensure_uniform_closure_shim(
            sym,
            (*u_ar, usize::try_from(*u_caps).unwrap_or(0), *u_rel),
            vt,
            &st.gc_leaf_fns,
        ) {
            st.known_c_syms.insert(res.id, ushim.clone());
            let ptr_v = st.fresh_val();
            st.lines.push(format!(
                "    {ptr_v} = llvm.mlir.addressof @{ushim} : !llvm.ptr"
            ));
            let dst_ty = st.preferred_ssa_ty(res, plan);
            let coerced = st.coerce_ssa(ptr_v, "!llvm.ptr", dst_ty);
            st.define_typed(res.id, coerced, dst_ty, plan);
            return;
        }
        if st.closure_only_c_ptrs.contains(&res.id) {
            return;
        }
        let addr_sym = if mctx.module_fns.contains_key(sym)
            && mctx.fn_cconvs.get(sym) == Some(&LlvmCallingConv::TailCc)
        {
            mctx.ensure_ccc_shim_for_module_fn(sym, &st.gc_leaf_fns)
        } else {
            if !mctx.module_fns.contains_key(sym) && !mctx.extern_fns.contains_key(sym) {
                mctx.extern_globals.insert(sym.clone());
            }
            sym.clone()
        };
        st.known_c_syms.insert(res.id, addr_sym.clone());
        let ptr_v = st.fresh_val();
        st.lines.push(format!(
            "    {ptr_v} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
        ));
        let dst_ty = st.preferred_ssa_ty(res, plan);
        let coerced = st.coerce_ssa(ptr_v, "!llvm.ptr", dst_ty);
        st.define_typed(res.id, coerced, dst_ty, plan);
        return;
    }
    if let Some(&scope_idx) = st.alloc_alias_scopes.get(&src.id) {
        st.alloc_alias_scopes.insert(res.id, scope_idx);
    }
    let dst_ty = st.preferred_ssa_ty(res, plan);
    let out_v = st.use_as_ty(src, dst_ty);
    st.define_typed(res.id, out_v, dst_ty, plan);
}

/// Computes `(elem_ptr_ssa, ptr_ty)` for unboxed `f64` element `idx_v` of flat float array `arr_s`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `arr_s` - `!oml.value` flat float array [`SsaVal`].
/// * `idx_v` - Untagged `i64` element index SSA name.
///
/// # Returns
/// Pair `(elem_ptr_name, ptr_type_str)`.
pub(super) fn emit_float_elem_gep(
    st: &mut FnEmitState,
    arr_s: SsaVal,
    idx_v: &str,
) -> (String, &'static str) {
    if st.val_ty() == "!llvm.ptr<1>" && st.actual_ty(arr_s) != "!llvm.ptr" {
        let av = st.use_as_val_ty(arr_s);
        let ep = st.fresh_val();
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {av}[{idx_v}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64"
        ));
        (ep, "!llvm.ptr<1>")
    } else {
        let aptr = st.use_as_ty(arr_s, "!llvm.ptr");
        let ep = st.fresh_val();
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr inbounds {aptr}[{idx_v}] : (!llvm.ptr, i64) -> !llvm.ptr, f64"
        ));
        (ep, "!llvm.ptr")
    }
}

/// Emits a single unsigned `llvm.icmp "ult" %idx, %wosize` bounds check with `weights([2000, 1])`
/// branching to an out-of-line cold `@caml_array_bound_error` trap block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `arr_s` - `!oml.value` float array [`SsaVal`].
/// * `idx_v` - Untagged `i64` index SSA name.
pub(super) fn emit_single_ult_bounds_guard(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    arr_s: SsaVal,
    idx_v: &str,
) {
    mctx.require_leaf_rt_fn("caml_array_bound_error", &[], None);
    let hword = emit_load_block_header_word(st, arr_s);
    let c10 = st.fresh_val();
    let wosize = st.fresh_val();
    let in_b = st.fresh_val();
    let inb_lbl = st.fresh_block();
    let oob_lbl = st.fresh_block();

    st.lines
        .push(format!("    {c10} = llvm.mlir.constant(10 : i64) : i64"));
    st.lines
        .push(format!("    {wosize} = llvm.lshr {hword}, {c10} : i64"));
    st.lines.push(format!(
        r#"    {in_b} = llvm.icmp "ult" {idx_v}, {wosize} : i64"#
    ));
    st.lines.push(format!(
        "    llvm.cond_br {in_b} weights([2000, 1]), {inb_lbl}, {oob_lbl}"
    ));

    st.lines.push(format!("  {oob_lbl}:"));
    st.lines.push(String::from(
        "    llvm.call @caml_array_bound_error() : () -> ()",
    ));
    st.lines.push(String::from("    llvm.unreachable"));

    st.lines.push(format!("  {inb_lbl}:"));
}

/// Parses `bounds_mode` on `oml.float_array_get` / `oml.float_array_set`.
///
/// # Arguments
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// [`BoundsCheckMode`] (defaulting to [`BoundsCheckMode::Checked`]).
pub(super) fn parse_oml_bounds_mode(attrs: &[(String, MlirAttr)]) -> BoundsCheckMode {
    match find_attr(attrs, "bounds_mode") {
        Some(MlirAttr::Str(s)) => {
            BoundsCheckMode::from_attr_str(s).unwrap_or(BoundsCheckMode::Checked)
        }
        _ => BoundsCheckMode::Checked,
    }
}

/// Lowers `oml.alloc_stack_block`, `oml.float_array_get`, and `oml.float_array_set` into `st`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `true` if `op` was lowered as a stack-block or static float-array operation.
pub(super) fn emit_stack_and_float_array_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> bool {
    let (op_name, operands, results, attrs) = op;
    match op_name {
        "oml.alloc_stack_block" => {
            let hdr_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let (base_ptr, payload_ptr) = st
                .stack_block_ptrs
                .get(&res.id)
                .cloned()
                .unwrap_or_default();
            let static_pair = st.static_headers.get(&hdr_s.id).copied().or_else(|| {
                plan.stack_blocks
                    .get(&res.id)
                    .and_then(|&(wo_opt, tag_opt)| Some((wo_opt?, tag_opt?)))
            });
            let black_hdr = if let Some((wo_k, tag_k)) = static_pair {
                let packed = (wo_k << 10) | (3_i64 << 8) | (tag_k & 0xFF);
                let bh = st.fresh_val();
                st.lines.push(format!(
                    "    {bh} = llvm.mlir.constant({packed} : i64) : i64"
                ));
                bh
            } else {
                let hv = st.use_as_i64(hdr_s);
                let c_blk_color = st.fresh_val();
                let bh = st.fresh_val();
                st.lines.push(format!(
                    "    {c_blk_color} = llvm.mlir.constant(768 : i64) : i64"
                ));
                st.lines
                    .push(format!("    {bh} = llvm.or {hv}, {c_blk_color} : i64"));
                bh
            };
            st.lines.push(format!(
                "    llvm.store {black_hdr}, {base_ptr} {{alignment = 8 : i64}} : i64, !llvm.ptr"
            ));
            st.define_typed(res.id, payload_ptr, "!llvm.ptr", plan);
            true
        }
        "oml.float_array_get" => {
            let arr_s = oml_op_at(operands, 0);
            let idx_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let idx_v = st.use_as_i64(idx_s);
            match parse_oml_bounds_mode(attrs) {
                BoundsCheckMode::ProvablyInBounds | BoundsCheckMode::ExplicitUnsafe => {}
                BoundsCheckMode::Checked => {
                    emit_single_ult_bounds_guard(mctx, st, arr_s, &idx_v);
                }
            }
            let (ep, ptr_ty) = emit_float_elem_gep(st, arr_s, &idx_v);
            let mem_attrs = st.format_float_mem_attrs(arr_s.id);
            let fv = st.fresh_val();
            st.lines.push(format!(
                "    {fv} = llvm.load {ep} {mem_attrs} : {ptr_ty} -> f64"
            ));
            st.define_typed(res.id, fv, "f64", plan);
            true
        }
        "oml.float_array_set" => {
            let arr_s = oml_op_at(operands, 0);
            let idx_s = oml_op_at(operands, 1);
            let val_s = oml_op_at(operands, 2);
            let idx_v = st.use_as_i64(idx_s);
            let val_v = st.use_as_ty(val_s, "f64");
            match parse_oml_bounds_mode(attrs) {
                BoundsCheckMode::ProvablyInBounds | BoundsCheckMode::ExplicitUnsafe => {}
                BoundsCheckMode::Checked => {
                    emit_single_ult_bounds_guard(mctx, st, arr_s, &idx_v);
                }
            }
            let (ep, ptr_ty) = emit_float_elem_gep(st, arr_s, &idx_v);
            let mem_attrs = st.format_float_mem_attrs(arr_s.id);
            st.lines.push(format!(
                "    llvm.store {val_v}, {ep} {mem_attrs} : f64, {ptr_ty}"
            ));
            true
        }
        _ => false,
    }
}

/// Lowers `oml.box_float` and `oml.unbox_float` into `st`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `op_name` - `"oml.box_float"` or `"oml.unbox_float"`.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
pub(super) fn emit_box_and_unbox_float_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    if op_name == "oml.box_float" {
        let ds_s = oml_op_at(operands, 0);
        let f_s = oml_op_at(operands, 1);
        let res = oml_op_at(results, 0);
        let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
        let fv = st.use_as_ty(f_s, "f64");
        let dbl_hdr_word = (1_i64 << 10) | i64::from(BlockTag::Double.to_byte());
        let bsz = st.fresh_val();
        let fhdr = st.fresh_val();
        st.lines
            .push(format!("    {bsz} = llvm.mlir.constant(16 : i64) : i64"));
        st.lines.push(format!(
            "    {fhdr} = llvm.mlir.constant({dbl_hdr_word} : i64) : i64"
        ));
        let blk_v = emit_inline_bump_alloc(mctx, st, plan, site_key, &ds_v, &bsz, &fhdr);
        let vt = st.val_ty();
        if vt == "!llvm.ptr<1>" {
            st.lines
                .push(format!("    llvm.store {fv}, {blk_v} : f64, !llvm.ptr<1>"));
        } else {
            let fptr = st.fresh_val();
            st.lines.push(format!(
                "    {fptr} = llvm.inttoptr {blk_v} : i64 to !llvm.ptr"
            ));
            st.lines
                .push(format!("    llvm.store {fv}, {fptr} : f64, !llvm.ptr"));
        }
        st.define_typed(res.id, blk_v, vt, plan);
    } else {
        let b_s = oml_op_at(operands, 0);
        let res = oml_op_at(results, 0);
        let vt = st.val_ty();
        let fv = st.fresh_val();
        if vt == "!llvm.ptr<1>" {
            let bv = st.use_as_val_ty(b_s);
            st.lines
                .push(format!("    {fv} = llvm.load {bv} : !llvm.ptr<1> -> f64"));
        } else {
            let bv = st.use_as_i64(b_s);
            let fptr = st.fresh_val();
            st.lines.push(format!(
                "    {fptr} = llvm.inttoptr {bv} : i64 to !llvm.ptr"
            ));
            st.lines
                .push(format!("    {fv} = llvm.load {fptr} : !llvm.ptr -> f64"));
        }
        st.define_typed(res.id, fv, "f64", plan);
    }
}

/// Lowers header construction/extraction, minor-heap bump allocs, field loads/stores, write barriers, and safepoints.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
pub(super) fn emit_heap_and_barrier_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    if emit_stack_and_float_array_llvm_op(mctx, st, plan, op) {
        return;
    }
    let (op_name, operands, results, attrs) = op;
    match op_name {
        "oml.make_header" | "oml.header_tag" | "oml.header_wosize" => {
            emit_header_llvm_op(st, op_name, operands, results);
        }
        "oml.alloc_small" => {
            emit_alloc_small_llvm(mctx, st, plan, site_key, operands, results, attrs);
        }
        "oml.box_float" | "oml.unbox_float" => {
            emit_box_and_unbox_float_llvm(mctx, st, plan, site_key, op_name, operands, results);
        }
        "oml.load_field" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let vt = st.preferred_ssa_ty(res, plan);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {fptr} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.store_init" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let v_s = oml_op_at(operands, 2);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let vt = if plan.immediates.contains(&v_s.id)
                || (ptr_ty == "!llvm.ptr" && st.stack_block_ptrs.contains_key(&b_s.id))
            {
                st.preferred_ssa_ty(v_s, plan)
            } else {
                st.val_ty()
            };
            let vv = st.use_as_ty(v_s, vt);
            st.lines
                .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
        }
        "oml.caml_modify" => {
            if plan.immediates.contains(&oml_op_at(operands, 3).id) {
                emit_caml_modify_imm_llvm(mctx, st, operands);
            } else {
                emit_caml_modify_llvm(mctx, st, plan, site_key, operands);
            }
        }
        "oml.poll_safepoint" => {
            emit_poll_safepoint_llvm(mctx, st, plan, site_key, operands);
        }
        _ => emit_runtime_and_atomic_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Expands `oml.caml_modify(%ds, %blk, %idx, %val)` into an inline nursery / double-immediate
/// fast-path store, calling `@caml_modify` whenever `fptr` is outside the young nursery and either
/// `old_val` (for Yuasa SATB deletion shading) or `new_val` (for `DomainRefTable`) is a heap block.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain, blk, idx, val]`.
pub(super) fn emit_caml_modify_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let b_s = oml_op_at(operands, 1);
    let i_s = oml_op_at(operands, 2);
    let v_s = oml_op_at(operands, 3);
    let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
    let vt = st.val_ty();
    mctx.require_rt_fn("caml_modify", &[ptr_ty, vt], None);
    let ds_v = st.use_val(ds_s);
    let vv = st.use_as_val_ty(v_s);
    let new_i = st.coerce_ssa(vv.clone(), vt, "i64");
    let check_imm_b = st.fresh_block();
    let fast_b = st.fresh_block();
    let slow_b = st.fresh_block();
    let cont_b = st.fresh_block();

    let dst_y = emit_caml_modify_nursery_check_llvm(st, &ds_v, (&fptr, ptr_ty));
    st.lines.push(format!(
        "    llvm.cond_br {dst_y} weights([2000, 1]), {fast_b}, {check_imm_b}"
    ));

    st.lines.push(format!("  {check_imm_b}:"));
    let old_v = st.fresh_val();
    st.lines
        .push(format!("    {old_v} = llvm.load {fptr} : {ptr_ty} -> {vt}"));
    let old_i = st.coerce_ssa(old_v, vt, "i64");
    let both_and = st.fresh_val();
    let both_imm = st.fresh_val();
    st.lines
        .push(format!("    {both_and} = llvm.and {old_i}, {new_i} : i64"));
    st.lines.push(format!(
        "    {both_imm} = llvm.trunc {both_and} : i64 to i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {both_imm} weights([2000, 1]), {fast_b}, {slow_b}"
    ));

    st.lines.push(format!("  {fast_b}:"));
    st.lines
        .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {slow_b}:"));
    st.pre_safepoint_cold(mctx, plan, site_key);
    st.lines.push(format!(
        "    llvm.call @caml_modify({fptr}, {vv}) : ({ptr_ty}, {vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {cont_b}:"));
    st.post_safepoint(plan, site_key);
}

/// Expands `oml.caml_modify_imm(%ds, %blk, %idx, %imm_val)` for provably immediate `new_val`:
/// shades `old_val` via leaf `@olang_rt_shade_old_if_marking` when overwriting a major-heap pointer
/// slot during concurrent SATB marking, then performs a direct `llvm.store`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `operands` - `[domain, blk, idx, imm_val]`.
pub(super) fn emit_caml_modify_imm_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    operands: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let b_s = oml_op_at(operands, 1);
    let i_s = oml_op_at(operands, 2);
    let v_s = oml_op_at(operands, 3);
    let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
    let vt = st.val_ty();
    mctx.require_rt_fn("olang_rt_shade_old_if_marking", &[vt], None);
    let ds_v = st.use_val(ds_s);
    let vv = st.use_as_val_ty(v_s);
    let old_v = st.fresh_val();
    st.lines
        .push(format!("    {old_v} = llvm.load {fptr} : {ptr_ty} -> {vt}"));
    let old_i = st.coerce_ssa(old_v.clone(), vt, "i64");
    let old_imm = st.fresh_val();
    let nursery_b = st.fresh_block();
    let shade_b = st.fresh_block();
    let store_b = st.fresh_block();
    st.lines
        .push(format!("    {old_imm} = llvm.trunc {old_i} : i64 to i1"));
    st.lines.push(format!(
        "    llvm.cond_br {old_imm} weights([2000, 1]), {store_b}, {nursery_b}"
    ));

    st.lines.push(format!("  {nursery_b}:"));
    let dst_y = emit_caml_modify_nursery_check_llvm(st, &ds_v, (&fptr, ptr_ty));
    st.lines.push(format!(
        "    llvm.cond_br {dst_y} weights([2000, 1]), {store_b}, {shade_b}"
    ));

    st.lines.push(format!("  {shade_b}:"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_shade_old_if_marking({old_v}) : ({vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {store_b}"));

    st.lines.push(format!("  {store_b}:"));
    st.lines
        .push(format!("    llvm.store {vv}, {fptr} : {vt}, {ptr_ty}"));
}

/// Emits `[young_start, young_end)` residency check on `fptr` inside `young_b`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `ds_v` - `!llvm.ptr` domain state SSA name.
/// * `slot` - `(fptr, ptr_ty)` field address SSA name and type.
///
/// # Returns
/// `i1` SSA name that is `true` when `fptr` lies inside `[young_start, young_end)`.
pub(super) fn emit_caml_modify_nursery_check_llvm(
    st: &mut FnEmitState,
    ds_v: &str,
    slot: (&str, &str),
) -> String {
    let (fptr, ptr_ty) = slot;
    let fptr_i = st.fresh_val();
    let start_idx = st.fresh_val();
    let start_gep = st.fresh_val();
    let ystart = st.fresh_val();
    let end_idx = st.fresh_val();
    let end_gep = st.fresh_val();
    let yend = st.fresh_val();
    let ysz = st.fresh_val();
    let dst_off = st.fresh_val();
    let dst_y = st.fresh_val();

    st.lines.push(format!(
        "    {fptr_i} = llvm.ptrtoint {fptr} : {ptr_ty} to i64"
    ));
    st.lines.push(format!(
        "    {start_idx} = llvm.mlir.constant({DOMAIN_YOUNG_START_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {start_gep} = llvm.getelementptr {ds_v}[{start_idx}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {ystart} = llvm.load {start_gep} : !llvm.ptr -> i64"
    ));
    st.lines.push(format!(
        "    {end_idx} = llvm.mlir.constant({DOMAIN_YOUNG_END_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {end_gep} = llvm.getelementptr {ds_v}[{end_idx}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines.push(format!(
        "    {yend} = llvm.load {end_gep} : !llvm.ptr -> i64"
    ));
    st.lines
        .push(format!("    {ysz} = llvm.sub {yend}, {ystart} : i64"));
    st.lines
        .push(format!("    {dst_off} = llvm.sub {fptr_i}, {ystart} : i64"));
    st.lines.push(format!(
        "    {dst_y} = llvm.icmp \"ult\" {dst_off}, {ysz} : i64"
    ));
    dst_y
}

/// Expands `oml.poll_safepoint(%ds)` into inline `young_ptr >= young_limit` check + cold `@olang_rt_call_gc`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[domain]`.
pub(super) fn emit_poll_safepoint_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    mctx.require_rt_fn("olang_rt_call_gc", &["!llvm.ptr", "i64"], None);
    let ds_v = st.use_val(ds_s);
    let yp = st.fresh_val();
    let c1 = st.fresh_val();
    let lgep = st.fresh_val();
    let ylim = st.fresh_val();
    let ok = st.fresh_val();
    let slow_b = st.fresh_block();
    let cont_b = st.fresh_block();
    st.lines
        .push(format!("    {yp} = llvm.load {ds_v} : !llvm.ptr -> i64"));
    st.lines.push(format!(
        "    {c1} = llvm.mlir.constant({DOMAIN_YOUNG_LIMIT_WORD} : i64) : i64"
    ));
    st.lines.push(format!(
        "    {lgep} = llvm.getelementptr {ds_v}[{c1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
    ));
    st.lines
        .push(format!("    {ylim} = llvm.load {lgep} : !llvm.ptr -> i64"));
    st.lines
        .push(format!(r#"    {ok} = llvm.icmp "uge" {yp}, {ylim} : i64"#));
    st.lines.push(format!(
        "    llvm.cond_br {ok} weights([2000, 1]), {cont_b}, {slow_b}"
    ));

    st.lines.push(format!("  {slow_b}:"));
    st.pre_safepoint_cold(mctx, plan, site_key);
    let z0 = st.fresh_val();
    st.lines
        .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_call_gc({ds_v}, {z0}) : (!llvm.ptr, i64) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));

    st.lines.push(format!("  {cont_b}:"));
    st.post_safepoint(plan, site_key);
}

/// Loads the 64-bit GC header word `ptr[-1]` of `blk_s` (reading `alloca_base[0]` directly for stack blocks).
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `blk_s` - `!oml.value` block [`SsaVal`].
///
/// # Returns
/// Loaded `i64` header word SSA name.
pub(super) fn emit_load_block_header_word(st: &mut FnEmitState, blk_s: SsaVal) -> String {
    let hword = st.fresh_val();
    if let Some((base_ptr, _)) = st.stack_block_ptrs.get(&blk_s.id).cloned() {
        st.lines.push(format!(
            "    {hword} = llvm.load {base_ptr} : !llvm.ptr -> i64"
        ));
    } else if st.val_ty() == "!llvm.ptr<1>" && st.actual_ty(blk_s) != "!llvm.ptr" {
        let bv = st.use_as_val_ty(blk_s);
        let cm1 = st.fresh_val();
        let hptr = st.fresh_val();
        st.lines
            .push(format!("    {cm1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {hptr} = llvm.getelementptr {bv}[{cm1}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64"
        ));
        st.lines.push(format!(
            "    {hword} = llvm.load {hptr} : !llvm.ptr<1> -> i64"
        ));
    } else {
        let bptr = st.use_as_ty(blk_s, "!llvm.ptr");
        let cm1 = st.fresh_val();
        let hptr = st.fresh_val();
        st.lines
            .push(format!("    {cm1} = llvm.mlir.constant(-1 : i64) : i64"));
        st.lines.push(format!(
            "    {hptr} = llvm.getelementptr {bptr}[{cm1}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        st.lines
            .push(format!("    {hword} = llvm.load {hptr} : !llvm.ptr -> i64"));
    }
    hword
}
