// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Textual closure application, fibers, atomics, `[@@noalloc]`/GC C FFI calls, and inline exception traps.

use super::gc_liveness::GcLivenessPlan;
use super::text_alloc_and_tags::{GenericOpView, check_tail_position};
use super::text_data_and_floats::{
    emit_field_gep, emit_global_block_field0_ref, emit_inline_apply_fast_path,
    resolve_static_closure_global_sym,
};
use super::{FnEmitState, GcLeafAttr, ModuleEmitCtx, lower_oml_type_to_llvm_str_with_mode};
use crate::hloml_passes::find_attr;
use crate::oml_passes::oml_op_at;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;

/// Lowers `oml.apply_closure` to inline exact-arity fast paths, `@olang_rt_apply1..4`, or `@olang_rt_apply_n`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `operands` - `[domain, closure, args...]`.
/// * `results` - `[result_val]`.
pub(super) fn emit_apply_closure_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let cl_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let call_args = operands.get(2..).unwrap_or_default();
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let vt = st.val_ty();
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let cl_val = st.use_as_val_ty(cl_s);
    if (1..=4).contains(&call_args.len()) {
        let cl_i64 = if vt == "i64" {
            cl_val.clone()
        } else {
            st.coerce_ssa(cl_val.clone(), vt, "i64")
        };
        let arg_vals: Vec<String> = call_args.iter().map(|&a| st.use_as_val_ty(a)).collect();
        let rt_sym = match call_args.len() {
            1 => "olang_rt_apply1",
            2 => "olang_rt_apply2",
            3 => "olang_rt_apply3",
            _ => "olang_rt_apply4",
        };
        emit_inline_apply_fast_path(
            mctx,
            st,
            plan,
            site_key,
            rt_sym,
            (&ds_v, &cl_val, &cl_i64, &arg_vals, res.id),
            is_tail,
        );
        return;
    }
    mctx.require_rt_fn(
        "olang_rt_apply_n",
        &["!llvm.ptr", vt, "i64", "!llvm.ptr"],
        Some(vt),
    );
    let param_cnt = i64::try_from(call_args.len()).unwrap_or(0);
    let cnt_v = st.fresh_val();
    st.lines.push(format!(
        "    {cnt_v} = llvm.mlir.constant({param_cnt} : i64) : i64"
    ));
    let buf_ptr = st.scratch_arg_buf.clone().unwrap_or_default();
    for (idx, &a_s) in call_args.iter().enumerate() {
        let ic = st.fresh_val();
        let ep = st.fresh_val();
        st.lines
            .push(format!("    {ic} = llvm.mlir.constant({idx} : i64) : i64"));
        st.lines.push(format!(
            "    {ep} = llvm.getelementptr {buf_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
        ));
        if st.actual_ty(a_s) == "!llvm.ptr<1>" {
            let av = st.use_val(a_s);
            st.lines.push(format!(
                "    llvm.store {av}, {ep} : !llvm.ptr<1>, !llvm.ptr"
            ));
        } else {
            let av = st.use_as_i64(a_s);
            st.lines
                .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
        }
    }
    st.pre_safepoint(mctx, plan, site_key);
    let prev_elig =
        (is_tail == AttrFlag::Disabled).then(|| st.enter_non_tail_fiber_elig_with_ds(&ds_v));
    let out = st.fresh_val();
    st.lines.push(format!(
        "    {out} = llvm.call @olang_rt_apply_n({ds_v}, {cl_val}, {cnt_v}, {buf_ptr}) : (!llvm.ptr, {vt}, i64, !llvm.ptr) -> {vt}"
    ));
    if let Some(ref saved_elig) = prev_elig {
        st.exit_non_tail_fiber_elig_with_ds(&ds_v, saved_elig);
    }
    st.post_safepoint(plan, site_key);
    st.define_typed(res.id, out, vt, plan);
}

/// Lowers OCaml 5 fiber stack-switching ops and `[@atomic]` / `Atomic.t` ops into `st.lines`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
pub(super) fn emit_fibers_and_atomics_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;
    let vt = st.val_ty();
    match op_name {
        "oml.alloc_fiber" => {
            let retc_op = oml_op_at(operands, 0);
            let exnc_op = oml_op_at(operands, 1);
            let effc_op = oml_op_at(operands, 2);
            let res = oml_op_at(results, 0);
            mctx.require_rt_fn("olang_rt_alloc_stack", &[vt, vt, vt], Some("!llvm.ptr"));
            let ret_handler = st.use_as_val_ty(retc_op);
            let exn_handler = st.use_as_val_ty(exnc_op);
            let eff_handler = st.use_as_val_ty(effc_op);
            st.pre_safepoint(mctx, plan, site_key);
            let fib = st.fresh_val();
            st.lines.push(format!(
                "    {fib} = llvm.call @olang_rt_alloc_stack({ret_handler}, {exn_handler}, {eff_handler}) : ({vt}, {vt}, {vt}) -> !llvm.ptr"
            ));
            st.post_safepoint(plan, site_key);
            let res_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
            let fib_coerced = st.coerce_ssa(fib, "!llvm.ptr", res_ty);
            st.define_typed(res.id, fib_coerced, res_ty, plan);
        }
        "oml.runstack" | "oml.resume_fiber" => {
            let fiber_op = oml_op_at(operands, 0);
            let callee_op = oml_op_at(operands, 1);
            let arg_op = oml_op_at(operands, 2);
            let res = oml_op_at(results, 0);
            let is_tail =
                check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
            let rt_sym = if op_name == "oml.runstack" {
                "olang_rt_runstack"
            } else {
                "olang_rt_resume"
            };
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", vt, vt], Some(vt));
            let fv = st.use_as_ty(fiber_op, "!llvm.ptr");
            let fnv = st.use_as_val_ty(callee_op);
            let av = st.use_as_val_ty(arg_op);
            st.pre_safepoint(mctx, plan, site_key);
            let prev_elig =
                (is_tail == AttrFlag::Disabled).then(|| st.enter_non_tail_fiber_elig(mctx));
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({fv}, {fnv}, {av}) : (!llvm.ptr, {vt}, {vt}) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.refresh_domain_state_after_fiber_switch(mctx);
            if let Some(ref saved_elig) = prev_elig {
                st.exit_non_tail_fiber_elig(mctx, saved_elig);
            }
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.perform_switch" | "oml.discontinue_fiber" | "oml.reperform_unhandled" => {
            let p0_s = oml_op_at(operands, 0);
            let p1_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let is_tail =
                check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
            let rt_sym = match op_name {
                "oml.perform_switch" => "olang_rt_perform",
                "oml.discontinue_fiber" => "olang_rt_discontinue",
                _ => "olang_rt_reperform",
            };
            mctx.require_rt_fn(rt_sym, &["!llvm.ptr", vt], Some(vt));
            let p0v = st.use_as_ty(p0_s, "!llvm.ptr");
            let p1v = st.use_as_val_ty(p1_s);
            st.pre_safepoint(mctx, plan, site_key);
            let prev_elig =
                (is_tail == AttrFlag::Disabled).then(|| st.enter_non_tail_fiber_elig(mctx));
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @{rt_sym}({p0v}, {p1v}) : (!llvm.ptr, {vt}) -> {vt}"
            ));
            st.post_safepoint(plan, site_key);
            st.refresh_domain_state_after_fiber_switch(mctx);
            if let Some(ref saved_elig) = prev_elig {
                st.exit_non_tail_fiber_elig(mctx, saved_elig);
            }
            st.define_typed(res.id, out, vt, plan);
        }
        _ => emit_atomics_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Resolves a standalone `Atomic.t` cell (`word 0` pointer) as `(ptr_ssa, ptr_ty)`.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `cell_s` - `Atomic.t` `!oml.value` [`SsaVal`].
///
/// # Returns
/// Pair `(ptr_name, ptr_ty_str)`.
pub(super) fn emit_atomic_cell_ptr(st: &mut FnEmitState, cell_s: SsaVal) -> (String, &'static str) {
    if st.val_ty() == "!llvm.ptr<1>" {
        (st.use_as_val_ty(cell_s), "!llvm.ptr<1>")
    } else {
        let cv = st.use_as_i64(cell_s);
        let p = st.fresh_val();
        st.lines
            .push(format!("    {p} = llvm.inttoptr {cv} : i64 to !llvm.ptr"));
        (p, "!llvm.ptr")
    }
}

/// Lowers `Atomic.t` and OCaml 5.4/5.5.2 `[@atomic]` interior field ops into `llvm` atomic instructions.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - [`GenericOpView`] tuple.
pub(super) fn emit_atomics_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, _attrs) = op;
    let vt = st.val_ty();
    match op_name {
        // Standalone `Atomic.t` + OCaml 5.4/5.5.2 `[@atomic]` interior field ops (Bugfix #1 acquire load!).
        "oml.atomic_load_acq" => {
            let cell_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let (ptr, ptr_ty) = emit_atomic_cell_ptr(st, cell_s);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {ptr} atomic acquire {{alignment = 8 : i64}} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.atomic_field_load_acq" => {
            let b_s = oml_op_at(operands, 0);
            let i_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let loaded = st.fresh_val();
            st.lines.push(format!(
                "    {loaded} = llvm.load {fptr} atomic acquire {{alignment = 8 : i64}} : {ptr_ty} -> {vt}"
            ));
            st.define_typed(res.id, loaded, vt, plan);
        }
        "oml.atomic_store_rel" => {
            let cell_s = oml_op_at(operands, 1);
            let des_s = oml_op_at(operands, 2);
            let (ptr, ptr_ty) = emit_atomic_cell_ptr(st, cell_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {ptr}, {dv} acq_rel : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&ptr, ptr_ty), &prev, &dv);
        }
        "oml.atomic_field_store_rel" => {
            let b_s = oml_op_at(operands, 1);
            let i_s = oml_op_at(operands, 2);
            let des_s = oml_op_at(operands, 3);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {fptr}, {dv} acq_rel : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&fptr, ptr_ty), &prev, &dv);
        }
        "oml.atomic_field_xchg_seqcst" => {
            let b_s = oml_op_at(operands, 1);
            let i_s = oml_op_at(operands, 2);
            let des_s = oml_op_at(operands, 3);
            let res = oml_op_at(results, 0);
            let (fptr, ptr_ty) = emit_field_gep(st, b_s, i_s);
            let dv = st.use_as_val_ty(des_s);
            let prev = st.fresh_val();
            st.lines.push(format!(
                "    {prev} = llvm.atomicrmw xchg {fptr}, {dv} seq_cst : {ptr_ty}, {vt}"
            ));
            emit_post_atomic_write_barrier_llvm(mctx, st, (&fptr, ptr_ty), &prev, &dv);
            st.define_typed(res.id, prev, vt, plan);
        }
        "oml.atomic_cas_seqcst" | "oml.atomic_field_cas_seqcst" => {
            emit_atomic_cas_llvm(mctx, st, op_name, operands, results);
        }
        "oml.atomic_faa_seqcst" | "oml.atomic_field_faa_seqcst" => {
            emit_atomic_faa_llvm(st, plan, op_name, operands, results);
        }
        _ => emit_ffi_exn_and_scalar_llvm_op(mctx, st, plan, site_key, block_ops, op),
    }
}

/// Emits an inline double-immediate check (`((old_val & new_val) & 1) != 0`) after an atomic RMW,
/// calling leaf `@olang_rt_atomic_write_barrier(slot_ptr, old_val, new_val)` only when at least one
/// of `old_val` or `new_val` is a heap block pointer.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `slot` - `(slot_ptr_ssa, ptr_ty)` pair.
/// * `old_v` - Replaced value SSA name (of `st.val_ty()`).
/// * `new_v` - Stored value SSA name (of `st.val_ty()`).
pub(super) fn emit_post_atomic_write_barrier_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    slot: (&str, &'static str),
    old_v: &str,
    new_v: &str,
) {
    let (ptr_v, ptr_ty) = slot;
    let vt = st.val_ty();
    mctx.require_rt_fn("olang_rt_atomic_write_barrier", &[ptr_ty, vt, vt], None);
    let old_i = st.coerce_ssa(old_v.to_owned(), vt, "i64");
    let new_i = st.coerce_ssa(new_v.to_owned(), vt, "i64");
    let both_and = st.fresh_val();
    let both_imm = st.fresh_val();
    let bar_b = st.fresh_block();
    let cont_b = st.fresh_block();
    st.lines
        .push(format!("    {both_and} = llvm.and {old_i}, {new_i} : i64"));
    st.lines.push(format!(
        "    {both_imm} = llvm.trunc {both_and} : i64 to i1"
    ));
    st.lines.push(format!(
        "    llvm.cond_br {both_imm} weights([2000, 1]), {cont_b}, {bar_b}"
    ));
    st.lines.push(format!("  {bar_b}:"));
    st.lines.push(format!(
        "    llvm.call @olang_rt_atomic_write_barrier({ptr_v}, {old_v}, {new_v}) : ({ptr_ty}, {vt}, {vt}) -> ()"
    ));
    st.lines.push(format!("    llvm.br {cont_b}"));
    st.lines.push(format!("  {cont_b}:"));
}

/// Emits `llvm.cmpxchg ... seq_cst seq_cst` + post-success `@olang_rt_atomic_write_barrier` for
/// `oml.atomic_cas_seqcst` and `oml.atomic_field_cas_seqcst`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - Atomic CAS operation name.
/// * `operands` - Operation operands.
/// * `results` - Single boolean result slice.
pub(super) fn emit_atomic_cas_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let res = oml_op_at(results, 0);
    let ((ptr_v, ptr_ty), exp_s, des_s) = if op_name == "oml.atomic_cas_seqcst" {
        let c_s = oml_op_at(operands, 1);
        let e_s = oml_op_at(operands, 2);
        let d_s = oml_op_at(operands, 3);
        (emit_atomic_cell_ptr(st, c_s), e_s, d_s)
    } else {
        let b_s = oml_op_at(operands, 1);
        let i_s = oml_op_at(operands, 2);
        let e_s = oml_op_at(operands, 3);
        let d_s = oml_op_at(operands, 4);
        (emit_field_gep(st, b_s, i_s), e_s, d_s)
    };
    let vt = st.val_ty();
    let ev = st.use_as_val_ty(exp_s);
    let dv = st.use_as_val_ty(des_s);
    let pair = st.fresh_val();
    let ok = st.fresh_val();
    let chk_b = st.fresh_block();
    let after_b = st.fresh_block();
    st.lines.push(format!(
        "    {pair} = llvm.cmpxchg {ptr_v}, {ev}, {dv} seq_cst seq_cst : {ptr_ty}, {vt}"
    ));
    st.lines.push(format!(
        "    {ok} = llvm.extractvalue {pair}[1] : !llvm.struct<({vt}, i1)>"
    ));
    st.lines
        .push(format!("    llvm.cond_br {ok}, {chk_b}, {after_b}"));
    st.lines.push(format!("  {chk_b}:"));
    emit_post_atomic_write_barrier_llvm(mctx, st, (&ptr_v, ptr_ty), &ev, &dv);
    st.lines.push(format!("    llvm.br {after_b}"));
    st.lines.push(format!("  {after_b}:"));
    let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
    let out_v = st.coerce_ssa(ok, "i1", dst_ty);
    st.ssa_actual_tys.insert(res.id, dst_ty);
    st.ssa_names.insert(res.id, out_v);
}

/// Emits single-instruction tagged `llvm.atomicrmw add ptr, (tagged_delta - 1) seq_cst` for atomic fetch-and-add.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op_name` - Atomic FAA operation name.
/// * `operands` - Operation operands.
/// * `results` - Single `!oml.value` result slice.
pub(super) fn emit_atomic_faa_llvm(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let res = oml_op_at(results, 0);
    let ((ptr_v, ptr_ty), delta_s) = if op_name == "oml.atomic_faa_seqcst" {
        let c_s = oml_op_at(operands, 0);
        let d_s = oml_op_at(operands, 1);
        (emit_atomic_cell_ptr(st, c_s), d_s)
    } else {
        let b_s = oml_op_at(operands, 0);
        let i_s = oml_op_at(operands, 1);
        let d_s = oml_op_at(operands, 2);
        (emit_field_gep(st, b_s, i_s), d_s)
    };
    let dv = st.use_as_i64(delta_s);
    let c1 = st.fresh_val();
    let scaled_delta = st.fresh_val();
    let prev = st.fresh_val();
    st.lines
        .push(format!("    {c1} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines
        .push(format!("    {scaled_delta} = llvm.sub {dv}, {c1} : i64"));
    st.lines.push(format!(
        "    {prev} = llvm.atomicrmw add {ptr_v}, {scaled_delta} seq_cst : {ptr_ty}, i64"
    ));
    st.define_typed(res.id, prev, "i64", plan);
}

/// Resolves formal LLVM C-ABI argument types and coerced SSA names for `oml.c_call_noalloc`,
/// unpacking `c_arg_tys` when heterogeneous arguments were packed into `i64` for IRDL verification.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `args` - Variadic `oml.c_call_noalloc` argument [`SsaVal`] slice (excluding `callee_ptr`).
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// Pair `(arg_llvm_types, coerced_arg_ssa_names)`.
pub(super) fn resolve_c_call_noalloc_args(
    st: &mut FnEmitState,
    args: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> (Vec<&'static str>, Vec<String>) {
    let packed_tys: Vec<&str> = match find_attr(attrs, "c_arg_tys") {
        Some(MlirAttr::Str(s)) => s.split(',').collect(),
        _ => Vec::new(),
    };
    let mut arg_tys = Vec::with_capacity(args.len());
    let mut arg_names = Vec::with_capacity(args.len());
    for (idx, &a_s) in args.iter().enumerate() {
        let aty = match packed_tys.get(idx).copied() {
            Some("f64") => "f64",
            Some("i32") => "i32",
            _ => lower_oml_type_to_llvm_str_with_mode(
                a_s.ty,
                GcRootLoweringMode::ShadowStackFallback,
            ),
        };
        arg_tys.push(aty);
        arg_names.push(st.use_as_ty(a_s, aty));
    }
    (arg_tys, arg_names)
}

/// Lowers `oml.c_call_noalloc` (including `c_ret_void`, `wasm_may_gc`, and `[@@wasm_import]` passthroughs).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `operands` - `[callee_ptr, args...]`.
/// * `results` - `[res]`.
/// * `attrs` - Operation attributes (`c_ret_void`, `wasm_may_gc`, `wasm_import_module`, `wasm_import_name`).
pub(super) fn emit_c_call_noalloc_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let c_s = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    let args = operands.get(1..).unwrap_or_default();
    if args.is_empty()
        && st.known_c_syms.get(&c_s.id).map(String::as_str) == Some("caml_domain_state_ptr")
        && let Some(cached_ds) = st.cached_domain_state_ptr.clone()
    {
        st.define_typed(res.id, cached_ds, "!llvm.ptr", plan);
        return;
    }
    let (arg_tys, arg_names) = resolve_c_call_noalloc_args(st, args, attrs);
    let is_void = matches!(
        find_attr(attrs, "c_ret_void"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let may_gc = matches!(
        find_attr(attrs, "wasm_may_gc"),
        Some(MlirAttr::Flag(AttrFlag::Enabled))
    );
    let wasm_imp = match (
        find_attr(attrs, "wasm_import_module"),
        find_attr(attrs, "wasm_import_name"),
    ) {
        (Some(MlirAttr::Str(m)), Some(MlirAttr::Str(n))) => Some((m.clone(), n.clone())),
        _ => None,
    };
    let leaf = if may_gc {
        GcLeafAttr::MayCollect
    } else {
        GcLeafAttr::LeafNoGc
    };
    if may_gc {
        st.pre_safepoint(mctx, plan, site_key);
    }
    let join_args = arg_names.join(", ");
    let join_tys = arg_tys.join(", ");
    if is_void {
        if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned() {
            mctx.register_extern_fn_full(
                &sym,
                &arg_tys,
                None,
                leaf,
                LlvmCallingConv::Ccc,
                wasm_imp,
            );
            st.lines.push(format!(
                "    llvm.call @{sym}({join_args}) : ({join_tys}) -> ()"
            ));
        } else {
            let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
            st.lines.push(format!(
                "    llvm.call {fn_ptr}({join_args}) : !llvm.ptr, ({join_tys}) -> ()"
            ));
        }
        if may_gc {
            st.post_safepoint(plan, site_key);
        }
        let unit_v = st.fresh_val();
        st.lines
            .push(format!("    {unit_v} = llvm.mlir.constant(1 : i64) : i64"));
        let dst_ty = st.preferred_ssa_ty(res, plan);
        let coerced = st.coerce_ssa(unit_v, "i64", dst_ty);
        st.define_typed(res.id, coerced, dst_ty, plan);
        return;
    }
    let ret_ty =
        lower_oml_type_to_llvm_str_with_mode(res.ty, GcRootLoweringMode::ShadowStackFallback);
    let out = st.fresh_val();
    if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned() {
        mctx.register_extern_fn_full(
            &sym,
            &arg_tys,
            Some(ret_ty),
            leaf,
            LlvmCallingConv::Ccc,
            wasm_imp,
        );
        st.lines.push(format!(
            "    {out} = llvm.call @{sym}({join_args}) : ({join_tys}) -> {ret_ty}"
        ));
    } else {
        let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
        st.lines.push(format!(
            "    {out} = llvm.call {fn_ptr}({join_args}) : !llvm.ptr, ({join_tys}) -> {ret_ty}"
        ));
    }
    if may_gc {
        st.post_safepoint(plan, site_key);
    }
    let dst_ty = st.preferred_ssa_ty(res, plan);
    let coerced = st.coerce_ssa(out, ret_ty, dst_ty);
    st.define_typed(res.id, coerced, dst_ty, plan);
}

/// Lowers `c_call_noalloc`, `c_call_gc`, exception traps, `const_block_global`, `frametable_anchor`,
/// and embedded `llvm.*` scalar/float ops.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `op` - Generic operation components `(op_name, operands, results, attrs)`.
pub(super) fn emit_ffi_exn_and_scalar_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    op: GenericOpView<'_>,
) {
    let (op_name, operands, results, attrs) = op;

    match op_name {
        "oml.c_call_noalloc" => {
            emit_c_call_noalloc_llvm(mctx, st, plan, site_key, operands, results, attrs);
        }
        "oml.c_call_gc" => {
            emit_c_call_gc_llvm(mctx, st, plan, site_key, block_ops, operands, results);
        }
        _ => emit_exn_and_scalar_llvm_op(
            mctx,
            st,
            (plan, site_key),
            op_name,
            operands,
            results,
            attrs,
        ),
    }
}

/// Lowers `oml.c_call_gc`, emitting direct `llvm.call @olang_global_*()` / `llvm.call @olang_prim_*(i64)`
/// calls on the active OCaml fiber stack for cross-unit slot accessors and routing true C FFI functions
/// through `@olang_rt_c_call_gc`.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Function [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `site_key` - `(block_idx, op_idx)` coordinate.
/// * `block_ops` - Enclosing basic block's operation slice.
/// * `operands` - Operation operands `[domain_state, callee_ptr, args...]`.
/// * `results` - Single `!oml.value` result slice.
pub(super) fn emit_c_call_gc_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    site_key: (usize, usize),
    block_ops: &[OpKind],
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let ds_s = oml_op_at(operands, 0);
    let c_s = oml_op_at(operands, 1);
    let res = oml_op_at(results, 0);
    let is_tail = check_tail_position(block_ops, site_key.1, Some(res), st.active_trap_depth);
    let vt = st.val_ty();
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let prev_elig =
        (is_tail == AttrFlag::Disabled).then(|| st.enter_non_tail_fiber_elig_with_ds(&ds_v));
    let ffi_operands = operands.get(2..).unwrap_or_default();
    let out = if let Some(sym) = st.known_c_syms.get(&c_s.id).cloned()
        && ((sym.starts_with("olang_global_") && ffi_operands.is_empty())
            || (sym.starts_with("olang_prim_") && ffi_operands.len() == 1))
    {
        mctx.extern_globals.remove(&sym);
        let out_i64 = st.fresh_val();
        if ffi_operands.is_empty() {
            mctx.register_extern_fn_full(
                &sym,
                &[],
                Some("i64"),
                GcLeafAttr::MayCollect,
                LlvmCallingConv::Ccc,
                None,
            );
            st.pre_safepoint(mctx, plan, site_key);
            st.lines
                .push(format!("    {out_i64} = llvm.call @{sym}() : () -> i64"));
        } else {
            let arg0 = st.use_as_i64(oml_op_at(ffi_operands, 0));
            mctx.register_extern_fn_full(
                &sym,
                &["i64"],
                Some("i64"),
                GcLeafAttr::MayCollect,
                LlvmCallingConv::Ccc,
                None,
            );
            st.pre_safepoint(mctx, plan, site_key);
            st.lines.push(format!(
                "    {out_i64} = llvm.call @{sym}({arg0}) : (i64) -> i64"
            ));
        }
        st.coerce_ssa(out_i64, "i64", vt)
    } else {
        mctx.require_rt_fn(
            "olang_rt_c_call_gc",
            &["!llvm.ptr", "!llvm.ptr", "i64", "!llvm.ptr"],
            Some(vt),
        );
        let fn_ptr = st.use_as_ty(c_s, "!llvm.ptr");
        let param_count = i64::try_from(ffi_operands.len()).unwrap_or(0);
        let count_ssa = st.fresh_val();
        st.lines.push(format!(
            "    {count_ssa} = llvm.mlir.constant({param_count} : i64) : i64"
        ));
        let stack_buf = st.scratch_arg_buf.clone().unwrap_or_default();
        for (i, &a_s) in ffi_operands.iter().enumerate() {
            let ic = st.fresh_val();
            let ep = st.fresh_val();
            st.lines
                .push(format!("    {ic} = llvm.mlir.constant({i} : i64) : i64"));
            st.lines.push(format!(
                "    {ep} = llvm.getelementptr {stack_buf}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            if st.actual_ty(a_s) == "!llvm.ptr<1>" {
                let av = st.use_val(a_s);
                st.lines.push(format!(
                    "    llvm.store {av}, {ep} : !llvm.ptr<1>, !llvm.ptr"
                ));
            } else {
                let av = st.use_as_i64(a_s);
                st.lines
                    .push(format!("    llvm.store {av}, {ep} : i64, !llvm.ptr"));
            }
        }
        st.pre_safepoint(mctx, plan, site_key);
        let call_out = st.fresh_val();
        st.lines.push(format!(
            "    {call_out} = llvm.call @olang_rt_c_call_gc({ds_v}, {fn_ptr}, {count_ssa}, {stack_buf}) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> {vt}"
        ));
        call_out
    };
    if let Some(ref saved_elig) = prev_elig {
        st.exit_non_tail_fiber_elig_with_ds(&ds_v, saved_elig);
    }
    st.post_safepoint(plan, site_key);
    st.define_typed(res.id, out, vt, plan);
}

/// Emits zero-allocation inline CFG `oml.push_exn_trap {inline_cfg = true}` (`@olang_rt_push_inline_exn_trap` + `@olang_rt_arch_setjmp`).
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - `(plan, site_key)` pair.
/// * `ds_s` - `!oml.domain_state` [`SsaVal`].
/// * `res` - Trap-token `i64` result [`SsaVal`].
pub(super) fn emit_inline_cfg_push_trap_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    ds_s: SsaVal,
    res: SsaVal,
) {
    let (plan, site_key) = plan_site;
    st.flush_nursery_cursor();
    st.pre_safepoint(mctx, plan, site_key);
    mctx.require_leaf_rt_fn(
        "olang_rt_push_inline_exn_trap",
        &["!llvm.ptr"],
        Some("!llvm.ptr"),
    );
    mctx.require_leaf_rt_fn("olang_rt_arch_setjmp", &["!llvm.ptr"], Some("i64"));
    let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
    let (jmp_ptr, sj_rc, trap_i64, z0, is_unwind, one_v, tok) = (
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
        st.fresh_val(),
    );
    st.lines.push(format!(
        "    {jmp_ptr} = llvm.call @olang_rt_push_inline_exn_trap({ds_v}) : (!llvm.ptr) -> !llvm.ptr"
    ));
    st.lines.push(format!(
        "    {sj_rc} = llvm.call @olang_rt_arch_setjmp({jmp_ptr}) : (!llvm.ptr) -> i64"
    ));
    st.lines.push(format!(
        "    {trap_i64} = llvm.ptrtoint {jmp_ptr} : !llvm.ptr to i64"
    ));
    st.lines
        .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
    st.lines.push(format!(
        "    {is_unwind} = llvm.icmp \"ne\" {sj_rc}, {z0} : i64"
    ));
    st.lines
        .push(format!("    {one_v} = llvm.mlir.constant(1 : i64) : i64"));
    st.lines.push(format!(
        "    {tok} = llvm.select {is_unwind}, {one_v}, {trap_i64} : i1, i64"
    ));
    st.active_trap_depth = st.active_trap_depth.saturating_add(1);
    st.ssa_actual_tys.insert(res.id, "i64");
    st.ssa_names.insert(res.id, tok);
}

/// Emits outlined `WebAssembly` `oml.wasm_{try_call,try_res,env_load,env_store}` operations.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - `(plan, site_key)` pair.
/// * `op_name` - `"oml.wasm_*"` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
pub(super) fn emit_wasm_inline_try_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let (plan, site_key) = plan_site;
    let slot_i64 = match find_attr(attrs, "slot") {
        Some(MlirAttr::I64(s)) => *s,
        _ => 0,
    };
    let call_id = match find_attr(attrs, "call_id") {
        Some(MlirAttr::I64(c)) => *c,
        _ => 0,
    };
    match op_name {
        "oml.wasm_try_call" => {
            st.flush_nursery_cursor();
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.clone(),
                _ => String::new(),
            };
            let env_ptr = st
                .wasm_try_env_ptrs
                .get(&call_id)
                .cloned()
                .unwrap_or_default();
            for (idx, &op_s) in operands.iter().enumerate() {
                let word = st.use_as_i64(op_s);
                let (ic, ep) = (st.fresh_val(), st.fresh_val());
                st.lines
                    .push(format!("    {ic} = llvm.mlir.constant({idx} : i64) : i64"));
                st.lines.push(format!(
                    "    {ep} = llvm.getelementptr inbounds {env_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
                ));
                st.lines
                    .push(format!("    llvm.store {word}, {ep} : i64, !llvm.ptr"));
            }
            mctx.require_rt_fn(
                "olang_rt_wasm_try_inline",
                &["!llvm.ptr", "!llvm.ptr", "!llvm.ptr", "!llvm.ptr"],
                Some("i64"),
            );
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let fn_ptr = st.fresh_val();
            let null_p = st.fresh_val();
            st.lines.push(format!(
                "    {fn_ptr} = llvm.mlir.addressof @{callee} : !llvm.ptr"
            ));
            st.lines
                .push(format!("    {null_p} = llvm.mlir.zero : !llvm.ptr"));
            st.pre_safepoint(mctx, plan, site_key);
            let (rc, z0, caught) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {rc} = llvm.call @olang_rt_wasm_try_inline({ds_v}, {fn_ptr}, {env_ptr}, {null_p}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64"
            ));
            st.post_safepoint(plan, site_key);
            st.lines
                .push(format!("    {z0} = llvm.mlir.constant(0 : i64) : i64"));
            st.lines
                .push(format!("    {caught} = llvm.icmp \"ne\" {rc}, {z0} : i64"));
            st.define_typed(res.id, caught, "i1", plan);
        }
        "oml.wasm_try_res" | "oml.wasm_env_load" => {
            let res = oml_op_at(results, 0);
            let base_ptr = if op_name == "oml.wasm_try_res" {
                st.wasm_try_env_ptrs
                    .get(&call_id)
                    .cloned()
                    .unwrap_or_default()
            } else {
                st.use_as_ty(oml_op_at(operands, 0), "!llvm.ptr")
            };
            let (ic, ep, raw_w) = (st.fresh_val(), st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {ic} = llvm.mlir.constant({slot_i64} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {ep} = llvm.getelementptr inbounds {base_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            st.lines
                .push(format!("    {raw_w} = llvm.load {ep} : !llvm.ptr -> i64"));
            let dst_ty = lower_oml_type_to_llvm_str_with_mode(res.ty, st.gc_mode);
            let out = st.coerce_ssa(raw_w, "i64", dst_ty);
            st.define_typed(res.id, out, dst_ty, plan);
        }
        _ => {
            let base_ptr = st.use_as_ty(oml_op_at(operands, 0), "!llvm.ptr");
            let val_w = st.use_as_i64(oml_op_at(operands, 1));
            let (ic, ep) = (st.fresh_val(), st.fresh_val());
            st.lines.push(format!(
                "    {ic} = llvm.mlir.constant({slot_i64} : i64) : i64"
            ));
            st.lines.push(format!(
                "    {ep} = llvm.getelementptr inbounds {base_ptr}[{ic}] : (!llvm.ptr, i64) -> !llvm.ptr, i64"
            ));
            st.lines
                .push(format!("    llvm.store {val_w}, {ep} : i64, !llvm.ptr"));
        }
    }
}

/// Lowers exception traps/raises, static block globals, and embedded `llvm.*` scalar/float ops.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan_site` - Function `(&GcLivenessPlan, (block_idx, op_idx))` pair.
/// * `op_name` - Operation name string.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
pub(super) fn emit_exn_and_scalar_llvm_op(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan_site: (&GcLivenessPlan, (usize, usize)),
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let (plan, _) = plan_site;
    let vt = st.val_ty();
    match op_name {
        "oml.push_exn_trap" => {
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            if crate::inline_try::is_inline_cfg_trap_attrs(attrs) {
                emit_inline_cfg_push_trap_llvm(mctx, st, plan_site, ds_s, res);
            } else {
                mctx.require_leaf_rt_fn("olang_rt_push_exn_trap", &["!llvm.ptr"], Some("i64"));
                let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
                let tok = st.fresh_val();
                st.lines.push(format!(
                    "    {tok} = llvm.call @olang_rt_push_exn_trap({ds_v}) : (!llvm.ptr) -> i64"
                ));
                st.active_trap_depth = st.active_trap_depth.saturating_add(1);
                st.ssa_actual_tys.insert(res.id, "i64");
                st.ssa_names.insert(res.id, tok);
            }
        }
        "oml.pop_exn_trap" => {
            let ds_s = oml_op_at(operands, 0);
            let tok_s = oml_op_at(operands, 1);
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let tok_v = st.use_as_i64(tok_s);
            if crate::inline_try::is_inline_cfg_trap_attrs(attrs) {
                mctx.require_leaf_rt_fn(
                    "olang_rt_release_inline_exn_trap",
                    &["!llvm.ptr", "i64"],
                    None,
                );
                st.lines.push(format!(
                    "    llvm.call @olang_rt_release_inline_exn_trap({ds_v}, {tok_v}) : (!llvm.ptr, i64) -> ()"
                ));
            } else {
                mctx.require_leaf_rt_fn("olang_rt_pop_exn_trap", &["!llvm.ptr", "i64"], None);
                st.lines.push(format!(
                    "    llvm.call @olang_rt_pop_exn_trap({ds_v}, {tok_v}) : (!llvm.ptr, i64) -> ()"
                ));
            }
            st.active_trap_depth = st.active_trap_depth.saturating_sub(1);
        }
        "oml.caught_exn" => {
            let ds_s = oml_op_at(operands, 0);
            let res = oml_op_at(results, 0);
            mctx.require_leaf_rt_fn("olang_rt_take_caught_exn", &["!llvm.ptr"], Some(vt));
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = llvm.call @olang_rt_take_caught_exn({ds_v}) : (!llvm.ptr) -> {vt}"
            ));
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.wasm_try_call" | "oml.wasm_try_res" | "oml.wasm_env_load" | "oml.wasm_env_store" => {
            emit_wasm_inline_try_llvm_op(mctx, st, plan_site, op_name, operands, results, attrs);
        }
        "oml.raise_value" => {
            let ds_s = oml_op_at(operands, 0);
            let exn_s = oml_op_at(operands, 1);
            let res = oml_op_at(results, 0);
            mctx.require_rt_fn("olang_rt_raise", &["!llvm.ptr", vt], None);
            let ds_v = st.use_as_ty(ds_s, "!llvm.ptr");
            let exn_v = st.use_as_val_ty(exn_s);
            st.lines.push(format!(
                "    llvm.call @olang_rt_raise({ds_v}, {exn_v}) : (!llvm.ptr, {vt}) -> ()"
            ));
            let unit_i64 = st.fresh_val();
            st.lines.push(format!(
                "    {unit_i64} = llvm.mlir.constant(1 : i64) : i64"
            ));
            let out = st.coerce_ssa(unit_i64, "i64", vt);
            st.define_typed(res.id, out, vt, plan);
        }
        "oml.const_block_global" => {
            emit_const_block_global_llvm(mctx, st, plan, oml_op_at(results, 0), attrs);
        }
        _ => emit_scalar_llvm_passthrough(st, op_name, operands, results, attrs),
    }
}

/// Lowers `oml.const_block_global` for static strings, shared per-class `@__olang_vtable_*` globals,
/// and raw symbol/function address blocks.
///
/// # Arguments
/// * `mctx` - Module [`ModuleEmitCtx`].
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `res` - Result [`SsaVal`].
/// * `attrs` - Operation attributes.
pub(super) fn emit_const_block_global_llvm(
    mctx: &mut ModuleEmitCtx,
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    res: SsaVal,
    attrs: &[(String, MlirAttr)],
) {
    let vt = st.val_ty();
    let sym = match find_attr(attrs, "sym_name") {
        Some(MlirAttr::Str(s)) => s.clone(),
        _ => String::from("olang_const_global"),
    };
    if let Some(MlirAttr::Str(text)) = find_attr(attrs, "string_value") {
        mctx.string_globals.insert(sym.clone(), text.clone());
        emit_global_block_field0_ref(st, plan, res.id, &sym);
        return;
    }
    if let Some(MlirAttr::DenseI64Array(hashes)) = find_attr(attrs, "vtable_hashes") {
        if !mctx.vtable_globals.contains_key(&sym) {
            let syms_csv = match find_attr(attrs, "callees") {
                Some(MlirAttr::Str(s)) => s.as_str(),
                _ => "",
            };
            let arities: &[i64] = match find_attr(attrs, "vtable_arities") {
                Some(MlirAttr::DenseI64Array(a)) => a.as_slice(),
                _ => &[],
            };
            let code_syms: Vec<&str> = syms_csv.split(',').filter(|s| !s.is_empty()).collect();
            let mut entries = Vec::with_capacity(hashes.len());
            for (idx, &tag_hash) in hashes.iter().enumerate() {
                if let Some(&csym) = code_syms.get(idx) {
                    let ar = arities.get(idx).copied().unwrap_or(1);
                    let clos_sym = resolve_static_closure_global_sym(mctx, st, csym, ar);
                    entries.push((clos_sym, tag_hash));
                }
            }
            mctx.vtable_globals.insert(sym.clone(), entries);
        }
        emit_global_block_field0_ref(st, plan, res.id, &sym);
        return;
    }
    st.orig_fn_syms.insert(res.id, sym.clone());
    let addr_sym = if mctx.fn_cconvs.get(&sym) == Some(&LlvmCallingConv::TailCc) {
        mctx.ensure_ccc_shim_for_module_fn(&sym, &st.gc_leaf_fns)
    } else {
        if !mctx.module_fns.contains_key(&sym) && !mctx.extern_fns.contains_key(&sym) {
            mctx.extern_globals.insert(sym.clone());
        }
        sym
    };
    let p = st.fresh_val();
    let iv = st.fresh_val();
    st.lines.push(format!(
        "    {p} = llvm.mlir.addressof @{addr_sym} : !llvm.ptr"
    ));
    st.lines
        .push(format!("    {iv} = llvm.ptrtoint {p} : !llvm.ptr to i64"));
    let coerced = st.coerce_ssa(iv, "i64", vt);
    st.define_typed(res.id, coerced, vt, plan);
}

/// Maps an `llvm.icmp` integer predicate code (`0..=9`) to its MLIR 23 mnemonic string.
///
/// # Arguments
/// * `attrs` - Operation attribute slice carrying `predicate`.
///
/// # Returns
/// Canonical `llvm.icmp` predicate string (`"eq"`, `"ne"`, `"slt"`, `"sle"`, etc.).
pub(super) fn llvm_icmp_pred_mnemonic(attrs: &[(String, MlirAttr)]) -> &'static str {
    match find_attr(attrs, "predicate") {
        Some(MlirAttr::I64(1)) => "ne",
        Some(MlirAttr::I64(2)) => "slt",
        Some(MlirAttr::I64(3)) => "sle",
        Some(MlirAttr::I64(4)) => "sgt",
        Some(MlirAttr::I64(5)) => "sge",
        Some(MlirAttr::I64(6)) => "ult",
        Some(MlirAttr::I64(7)) => "ule",
        Some(MlirAttr::I64(8)) => "ugt",
        Some(MlirAttr::I64(9)) => "uge",
        _ => "eq",
    }
}

/// Emits embedded `llvm.*` unary/binary scalar, float, comparison, and cast instructions.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `op_name` - `llvm.*` operation name.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
/// * `attrs` - Operation attributes.
pub(super) fn emit_scalar_llvm_passthrough(
    st: &mut FnEmitState,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let src = oml_op_at(operands, 0);
    let res = oml_op_at(results, 0);
    match op_name {
        "llvm.bitcast" | "llvm.trunc" | "llvm.sext" | "llvm.zext" | "llvm.sitofp"
        | "llvm.fptosi" => {
            let sty = lower_oml_type_to_llvm_str_with_mode(
                src.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let dty = lower_oml_type_to_llvm_str_with_mode(
                res.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let sv = st.use_as_ty(src, sty);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = {op_name} {sv} : {sty} to {dty}"));
            st.ssa_actual_tys.insert(res.id, dty);
            st.ssa_names.insert(res.id, out);
        }
        "llvm.inttoptr" => {
            let sv = st.use_as_i64(src);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = llvm.inttoptr {sv} : i64 to !llvm.ptr"));
            st.ssa_actual_tys.insert(res.id, "!llvm.ptr");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.ptrtoint" => {
            let sv = st.use_as_ty(src, "!llvm.ptr");
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = llvm.ptrtoint {sv} : !llvm.ptr to i64"));
            st.ssa_actual_tys.insert(res.id, "i64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.fneg" => {
            let sv = st.use_as_ty(src, "f64");
            let out = st.fresh_val();
            st.lines.push(format!("    {out} = llvm.fneg {sv} : f64"));
            st.ssa_actual_tys.insert(res.id, "f64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.fadd" | "llvm.fsub" | "llvm.fmul" => {
            let r_s = oml_op_at(operands, 1);
            let lv = st.use_as_ty(src, "f64");
            let rv = st.use_as_ty(r_s, "f64");
            let out = st.fresh_val();
            st.lines.push(format!(
                "    {out} = {op_name} {lv}, {rv} {{fastmathFlags = #llvm.fastmath<contract>}} : f64"
            ));
            st.ssa_actual_tys.insert(res.id, "f64");
            st.ssa_names.insert(res.id, out);
        }
        "llvm.add" | "llvm.sub" | "llvm.mul" | "llvm.sdiv" | "llvm.srem" | "llvm.and"
        | "llvm.or" | "llvm.xor" | "llvm.shl" | "llvm.lshr" | "llvm.ashr" | "llvm.fdiv" => {
            let r_s = oml_op_at(operands, 1);
            let ty = lower_oml_type_to_llvm_str_with_mode(
                res.ty,
                GcRootLoweringMode::ShadowStackFallback,
            );
            let lv = st.use_as_ty(src, ty);
            let rv = st.use_as_ty(r_s, ty);
            let out = st.fresh_val();
            st.lines
                .push(format!("    {out} = {op_name} {lv}, {rv} : {ty}"));
            st.ssa_actual_tys.insert(res.id, ty);
            st.ssa_names.insert(res.id, out);
        }
        "llvm.icmp" if operands.len() >= 2 => {
            let r_s = oml_op_at(operands, 1);
            let lv = st.use_as_i64(src);
            let rv = st.use_as_i64(r_s);
            let pred_s = llvm_icmp_pred_mnemonic(attrs);
            let out = st.fresh_val();
            st.lines.push(format!(
                r#"    {out} = llvm.icmp "{pred_s}" {lv}, {rv} : i64"#
            ));
            st.ssa_actual_tys.insert(res.id, "i1");
            st.ssa_names.insert(res.id, out);
        }
        _ => {}
    }
}

/// Formats branch arguments `(%v0, %v1 : t0, t1)` for `llvm.br` / `llvm.cond_br`, coercing
/// forwarded values to match the target block's preferred parameter types.
///
/// # Arguments
/// * `st` - Active [`FnEmitState`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `args` - Forwarded [`SsaVal`] slice.
/// * `dest_params` - Target block's formal parameter [`SsaVal`] slice.
///
/// # Returns
/// Formatted suffix string (`""` when `args` is empty).
pub(super) fn format_br_args(
    st: &mut FnEmitState,
    plan: &GcLivenessPlan,
    args: &[SsaVal],
    dest_params: &[SsaVal],
) -> String {
    if args.is_empty() {
        return String::new();
    }
    let mut names = Vec::with_capacity(args.len());
    let mut tys = Vec::with_capacity(args.len());
    for (idx, &a) in args.iter().enumerate() {
        let target_param = dest_params.get(idx).copied().unwrap_or(a);
        let target_ty = st.preferred_ssa_ty(target_param, plan);
        names.push(st.use_as_ty(a, target_ty));
        tys.push(target_ty);
    }
    format!("({} : {})", names.join(", "), tys.join(", "))
}
