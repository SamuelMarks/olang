// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mutually recursive closures, direct calls, OOP method lookup, fibers/effects, lazy, and atomics.

use super::arrays_and_floats::resolve_atomic_loc;
use super::blocks_and_globals::{
    emit_alloc_and_init_block, emit_copy_block_fields, emit_exn_or_eff_packet,
    emit_fresh_runtime_id_tagged, emit_i64_ne, emit_llvm_icmp,
};
use super::effects_exns_wasm::lower_external_call_op;
use super::scalars_and_cf::lower_switch_and_passthrough_op;
use super::{
    FnLowerState, cast_type, emit_const_block_global, emit_header_wosize, emit_llvm_i64_binop,
    emit_symbol_c_ptr, emit_val_unit, ensure_oml_value, parse_unboxed_abi_token_oml_ty,
};
use crate::hloml_passes::find_attr;
use olang_error::OlangResult;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::SsaVal;
use olang_mlir::llvm_builder::LlvmIcmpPred;
use olang_types::ocaml_abi::BlockTag;

/// Emits an `Infix_tag`-interleaved mutual closure block for `hloml.make_rec_closures`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Captured environment [`SsaVal`]s.
/// * `results` - Peer closure result [`SsaVal`]s.
/// * `attrs` - Operation attributes (`callees`).
pub(super) fn emit_make_rec_closures_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let domain = state.domain;
    let joined = match find_attr(attrs, "callees") {
        Some(MlirAttr::Str(s)) => s.as_str(),
        _ => "olang_rec_closure",
    };
    let syms: Vec<&str> = joined.split(',').filter(|s| !s.is_empty()).collect();
    let first_sym = syms.first().copied().unwrap_or("olang_rec_closure");
    let mut env = Vec::with_capacity(operands.len());
    for &o in operands {
        env.push(state.get_oml_val(fb, o));
    }
    let num_fns = results.len().max(1);
    let env_prefix_len = env.len().saturating_add(num_fns);
    let env_start = num_fns.saturating_mul(3).saturating_sub(1);
    let infix_extra = num_fns.saturating_sub(1).saturating_mul(3);
    let unit_val = emit_val_unit(fb);
    let mut tail_words = vec![unit_val; infix_extra];
    tail_words.extend_from_slice(&env);
    tail_words.resize(infix_extra.saturating_add(env_prefix_len), unit_val);
    let wosize_words = i64::try_from(env_start.saturating_add(env_prefix_len)).unwrap_or(3);
    let wosize = fb.arith_const_i64(wosize_words);
    let cl_tag = fb.arith_const_i64(i64::from(BlockTag::Closure.to_byte()));
    let hdr = fb.oml().make_header(wosize, cl_tag);

    let first_arity = state
        .fn_hloml_arities
        .get(first_sym)
        .copied()
        .map_or(1, |cnt| cnt.saturating_sub(env_prefix_len).max(1));
    let env_start_i64 = i64::try_from(env_start).unwrap_or(2);
    let packed_info0 = (env_start_i64 << 32) | i64::try_from(first_arity).unwrap_or(1);
    let code_ptr0 = emit_symbol_c_ptr(fb, first_sym);
    let info0_v = fb.arith_const_i64(packed_info0);
    let root_cl = fb
        .oml()
        .alloc_closure(domain, hdr, code_ptr0, info0_v, &tail_words);

    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let root_i64 = cast_type(fb, root_cl, i64_ty);
    let mut peer_cls = Vec::with_capacity(num_fns);
    peer_cls.push(root_cl);
    for idx in 1..num_fns {
        let sym_i = syms.get(idx).copied().unwrap_or(first_sym);
        let peer_arity = state
            .fn_hloml_arities
            .get(sym_i)
            .copied()
            .map_or(1, |cnt| cnt.saturating_sub(env_prefix_len).max(1));
        let off_words = i64::try_from(idx.saturating_mul(3)).unwrap_or(3);
        let infix_hdr_raw = (off_words << 10) | i64::from(BlockTag::Infix.to_byte());
        let infix_hdr_c = fb.arith_const_i64(infix_hdr_raw);
        let infix_hdr_v = cast_type(fb, infix_hdr_c, val_ty);
        let hdr_slot = fb.arith_const_i64(off_words.saturating_sub(1));
        fb.oml().store_init(root_cl, hdr_slot, infix_hdr_v);

        let rel_env_i64 = env_start_i64.saturating_sub(off_words);
        let peer_arity_i64 = i64::try_from(peer_arity).unwrap_or(1);
        let caps_i64 = i64::try_from(env_prefix_len).unwrap_or(0);
        let blk_sym = emit_const_block_global(fb, sym_i);
        let code_ptr_i = fb.emit_op1(
            "builtin.unrealized_conversion_cast",
            &[blk_sym],
            vec![
                (String::from("sym_name"), MlirAttr::Str(sym_i.to_owned())),
                (
                    String::from("uniform_clos_arity"),
                    MlirAttr::I64(peer_arity_i64),
                ),
                (String::from("uniform_clos_caps"), MlirAttr::I64(caps_i64)),
                (
                    String::from("uniform_clos_rel_env"),
                    MlirAttr::I64(rel_env_i64),
                ),
            ],
            MlirType::Oml(OmlType::CPtr),
        );
        let code_val = cast_type(fb, code_ptr_i, val_ty);
        let code_slot = fb.arith_const_i64(off_words);
        fb.oml().store_init(root_cl, code_slot, code_val);

        let packed_info_i = (1_i64 << 61) | (env_start_i64 << 32) | peer_arity_i64;
        let packed_info_c = fb.arith_const_i64(packed_info_i);
        let info_val = fb.oml().tag_int(packed_info_c);
        let info_slot = fb.arith_const_i64(off_words.saturating_add(1));
        fb.oml().store_init(root_cl, info_slot, info_val);

        let byte_off = fb.arith_const_i64(off_words.saturating_mul(8));
        let infix_i64 = fb.emit_op1("llvm.add", &[root_i64, byte_off], Vec::new(), i64_ty);
        peer_cls.push(cast_type(fb, infix_i64, val_ty));
    }
    let peer_base_slot = env_start.saturating_add(operands.len());
    for (p_idx, &peer_cl) in peer_cls.iter().enumerate() {
        let slot_v =
            fb.arith_const_i64(i64::try_from(peer_base_slot.saturating_add(p_idx)).unwrap_or(2));
        fb.oml().caml_modify(domain, root_cl, slot_v, peer_cl);
    }
    for (res_s, &cl_i) in results.iter().zip(peer_cls.iter()) {
        state.val_map.insert(res_s.id, cl_i);
    }
}

/// Lowers closure, effect/fiber, domain, atomic, lazy, and object `hloml` operations.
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
pub(super) fn lower_advanced_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.make_closure" => {
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.as_str(),
                _ => "olang_anon_closure",
            };
            let arity = match find_attr(attrs, "arity") {
                Some(MlirAttr::I64(n)) => *n,
                _ => 1,
            };
            let mut env = Vec::with_capacity(operands.len());
            for &o in operands {
                env.push(state.get_oml_val(fb, o));
            }
            let wosize =
                fb.arith_const_i64(i64::try_from(env.len()).unwrap_or(0).saturating_add(2));
            let cl_tag = fb.arith_const_i64(i64::from(BlockTag::Closure.to_byte()));
            let hdr = fb.oml().make_header(wosize, cl_tag);
            let code_ptr = emit_symbol_c_ptr(fb, callee);
            let arity_v = fb.arith_const_i64(arity);
            let cl = fb.oml().alloc_closure(domain, hdr, code_ptr, arity_v, &env);
            bind1(state, cl);
        }
        "hloml.make_rec_closures" => {
            emit_make_rec_closures_op(state, fb, operands, results, attrs);
        }
        "hloml.apply" => {
            let cl = state.op_oml(fb, operands, 0);
            let mut args = Vec::new();
            for &o in operands.get(1..).unwrap_or_default() {
                args.push(state.get_oml_val(fb, o));
            }
            let app = fb.oml().apply_closure(domain, cl, &args);
            state.bind_res_typed(fb, results, app);
        }
        "hloml.direct_call" => {
            lower_hloml_direct_call_op(state, fb, operands, results, attrs);
        }
        "hloml.apply_functor" => {
            let f_mod = state.op_oml(fb, operands, 0);
            let zero = fb.arith_const_i64(0);
            let f_cl = fb.oml().load_field(f_mod, zero);
            let mut args = Vec::new();
            for &o in operands.get(1..).unwrap_or_default() {
                args.push(state.get_oml_val(fb, o));
            }
            let app = fb.oml().apply_closure(domain, f_cl, &args);
            state.bind_res_typed(fb, results, app);
        }
        "hloml.make_lazy" => {
            let thunk = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_make_lazy");
            let blk = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, thunk],
                Vec::new(),
                MlirType::Oml(OmlType::Value),
            );
            bind1(state, blk);
        }
        "hloml.force_lazy" => {
            let lz = state.op_oml(fb, operands, 0);
            let forced = emit_force_lazy(fb, domain, lz);
            state.bind_res_typed(fb, results, forced);
        }
        _ => lower_object_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.direct_call` (both boxed `oml.direct_call` and unboxed `func.call` carrying `unboxed_abi`).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Call operand slice.
/// * `results` - Call result slice.
/// * `attrs` - Operation attributes (`callee`, optional `unboxed_abi`).
pub(super) fn lower_hloml_direct_call_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let domain = state.domain;
    let callee = match find_attr(attrs, "callee") {
        Some(MlirAttr::SymRef(s)) => s.as_str(),
        _ => "olang_direct_callee",
    };
    if let Some(MlirAttr::Str(abi_sig)) = find_attr(attrs, "unboxed_abi") {
        let (p_str, r_str) = abi_sig.split_once("->").unwrap_or(("", "val"));
        let p_oml_tys: Vec<MlirType> = if p_str.is_empty() {
            Vec::new()
        } else {
            p_str
                .split(',')
                .map(parse_unboxed_abi_token_oml_ty)
                .collect()
        };
        let r_oml_ty = parse_unboxed_abi_token_oml_ty(r_str);
        let mut call_args = Vec::with_capacity(operands.len().saturating_add(1));
        let mut decl_arg_tys = Vec::with_capacity(operands.len().saturating_add(1));
        call_args.push(domain);
        decl_arg_tys.push(MlirType::Oml(OmlType::DomainState));
        for (idx, &o) in operands.iter().enumerate() {
            let p_ty = p_oml_tys
                .get(idx)
                .copied()
                .unwrap_or(MlirType::Oml(OmlType::Value));
            call_args.push(state.get_unboxed_boundary_val(fb, o, p_ty));
            decl_arg_tys.push(p_ty);
        }
        if !state.fn_hloml_arities.contains_key(callee) {
            state
                .extra_extern_decls
                .entry(callee.to_owned())
                .or_insert_with(|| (decl_arg_tys, vec![r_oml_ty]));
        }
        let out = fb.func_call(callee, &call_args, r_oml_ty);
        state.bind_unboxed_worker_call_res(fb, results, out);
    } else {
        let mut args = Vec::with_capacity(operands.len());
        for &o in operands {
            args.push(state.get_oml_val(fb, o));
        }
        let call_res = fb.oml().direct_call(domain, callee, &args);
        state.bind_res_typed(fb, results, call_res);
    }
}

/// Lowers object allocation, cached `CamlinternalOO` method lookup/send, and object cloning.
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
pub(super) fn lower_object_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.make_object" => {
            let mut slots = Vec::with_capacity(operands.len().saturating_add(2));
            if let Some(MlirAttr::Str(vsym)) = find_attr(attrs, "vtable_sym") {
                let mut vt_attrs = vec![(String::from("sym_name"), MlirAttr::Str(vsym.clone()))];
                for key in ["callees", "vtable_hashes", "vtable_arities"] {
                    if let Some(av) = find_attr(attrs, key) {
                        vt_attrs.push((String::from(key), av.clone()));
                    }
                }
                let vt_val = fb.emit_op1("oml.const_block_global", &[], vt_attrs, val_ty);
                slots.push(vt_val);
                slots.push(emit_val_unit(fb));
                for &o in operands {
                    slots.push(state.get_oml_val(fb, o));
                }
            } else {
                for &o in operands {
                    slots.push(state.get_oml_val(fb, o));
                }
                while slots.len() < 2 {
                    slots.push(emit_val_unit(fb));
                }
            }
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let obj = emit_alloc_and_init_block(fb, domain, obj_tag, &slots);
            let c1 = fb.arith_const_i64(1);
            let oid = emit_fresh_runtime_id_tagged(fb);
            fb.oml().store_init(obj, c1, oid);
            bind1(state, obj);
        }
        "hloml.method_lookup" => {
            let recv = state.op_oml(fb, operands, 0);
            let tag_t = state.op_oml(fb, operands, 1);
            let tag_hash = fb.oml().untag_int(tag_t);
            let cache_slot = fb.arith_const_i64(state.inline_slot_counter);
            state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
            let mfn = fb.emit_op1(
                "oml.lookup_method_cached",
                &[recv, tag_hash, cache_slot],
                Vec::new(),
                val_ty,
            );
            let bound_mfn = fb.oml().apply_closure(domain, mfn, &[recv]);
            bind1(state, bound_mfn);
        }
        "hloml.send_method" => {
            let recv = state.op_oml(fb, operands, 0);
            let tag_t = state.op_oml(fb, operands, 1);
            let tag_hash = fb.oml().untag_int(tag_t);
            let cache_slot = fb.arith_const_i64(state.inline_slot_counter);
            state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
            let mfn = fb.emit_op1(
                "oml.lookup_method_cached",
                &[recv, tag_hash, cache_slot],
                Vec::new(),
                val_ty,
            );
            let mut call_args = vec![recv];
            for &extra in operands.get(2..).unwrap_or_default() {
                call_args.push(state.get_oml_val(fb, extra));
            }
            let res_v = fb.oml().apply_closure(domain, mfn, &call_args);
            state.bind_res_typed(fb, results, res_v);
        }
        "hloml.clone_object" => {
            let src_obj = state.op_oml(fb, operands, 0);
            let wo = emit_header_wosize(fb, src_obj);
            let obj_tag = fb.arith_const_i64(i64::from(BlockTag::Object.to_byte()));
            let hdr = fb.oml().make_header(wo, obj_tag);
            let cloned = fb.oml().alloc_small(domain, hdr);
            emit_copy_block_fields(fb, src_obj, cloned, wo)?;
            let c1 = fb.arith_const_i64(1);
            let oid = emit_fresh_runtime_id_tagged(fb);
            fb.oml().store_init(cloned, c1, oid);
            bind1(state, cloned);
        }
        _ => lower_effect_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers deep and shallow OCaml 5 algebraic effect operations into `oml` fiber operations.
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
pub(super) fn lower_effect_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let fib_ty = MlirType::Oml(OmlType::Fiber);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.effect_new" => {
            let mut payload = Vec::with_capacity(operands.len());
            for &o in operands {
                payload.push(state.get_oml_val(fb, o));
            }
            let eff_name = match find_attr(attrs, "effect") {
                Some(MlirAttr::Str(s)) => s.clone(),
                _ => String::from("Effect"),
            };
            let eff = emit_exn_or_eff_packet(state, fb, &eff_name, &payload);
            bind1(state, eff);
        }
        "hloml.perform" => {
            let eff = state.op_oml(fb, operands, 0);
            let resumed = fb.emit_op1("oml.perform_switch", &[domain, eff], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, resumed);
        }
        "hloml.match_with_deep" => {
            let body = state.op_oml(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let retc = state.op_oml(fb, operands, 2);
            let exnc = state.op_oml(fb, operands, 3);
            let effc = state.op_oml(fb, operands, 4);
            let fib = fb.emit_op1("oml.alloc_fiber", &[retc, exnc, effc], Vec::new(), fib_ty);
            let out = fb.emit_op1("oml.runstack", &[fib, body, arg], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.fiber_shallow" => {
            let body = state.op_oml(fb, operands, 0);
            let u = emit_val_unit(fb);
            let fib = fb.emit_op1("oml.alloc_fiber", &[u, u, body], Vec::new(), fib_ty);
            bind1(state, fib);
        }
        "hloml.continue_deep" => {
            let fib = state.op_fiber(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let id_sentinel = emit_val_unit(fb);
            let out = fb.emit_op1(
                "oml.resume_fiber",
                &[fib, id_sentinel, arg],
                Vec::new(),
                val_ty,
            );
            state.bind_res_typed(fb, results, out);
        }
        "hloml.discontinue_deep" => {
            let fib = state.op_fiber(fb, operands, 0);
            let exn = state.op_oml(fb, operands, 1);
            let out = fb.emit_op1("oml.discontinue_fiber", &[fib, exn], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.continue_with_shallow" => {
            let fib = state.op_fiber(fb, operands, 0);
            let arg = state.op_oml(fb, operands, 1);
            let effc = state.op_oml(fb, operands, 4);
            let out = fb.emit_op1("oml.resume_fiber", &[fib, effc, arg], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.reperform" => {
            let fib = state.op_fiber(fb, operands, 0);
            let eff = state.op_oml(fb, operands, 1);
            let out = fb.emit_op1("oml.reperform_unhandled", &[fib, eff], Vec::new(), val_ty);
            bind1(state, out);
        }
        _ => lower_atomics_domains_exn_and_ffi(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Emits `@olang_rt_force_lazy(%lz)` via `oml.c_call_gc` for full `Forward_tag` / `Undefined` semantics.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `lz` - `!oml.value` lazy block or already-evaluated value.
///
/// # Returns
/// Forced `!oml.value`.
pub(super) fn emit_force_lazy(fb: &mut FunctionBuilder, domain: SsaVal, lz: SsaVal) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let c_fn = emit_symbol_c_ptr(fb, "olang_rt_force_lazy");
    fb.emit_op1("oml.c_call_gc", &[domain, c_fn, lz], Vec::new(), val_ty)
}

/// Allocates a non-moving `MajorHeap` block via `oml.alloc_shr` and initializes `fields`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `tag_val` - `i64` structured block tag.
/// * `fields` - Payload `!oml.value` slice.
///
/// # Returns
/// Initialized `!oml.value` `MajorHeap` block.
pub(super) fn emit_alloc_shr_block(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize_v = fb.arith_const_i64(i64::try_from(fields.len()).unwrap_or(0));
    let hdr = fb.oml().make_header(wosize_v, tag_val);
    let blk = fb.emit_op1(
        "oml.alloc_shr",
        &[domain, hdr],
        Vec::new(),
        MlirType::Oml(OmlType::Value),
    );
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        let ensured = ensure_oml_value(fb, f_val);
        fb.oml().store_init(blk, idx_v, ensured);
    }
    blk
}

/// Lowers `Atomic`, OCaml 5.4/5.5.2 `[@atomic]` interior fields, domains, DLS, exceptions, switches,
/// `box_val`/`unbox_val`, and `external` C FFI calls.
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
pub(super) fn lower_atomics_domains_exn_and_ffi(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.atomic_make" => {
            let init = state.op_oml(fb, operands, 0);
            let tag0 = fb.arith_const_i64(0);
            let unit_v = emit_val_unit(fb);
            let cell = emit_alloc_shr_block(fb, domain, tag0, &[unit_v]);
            fb.emit_op0("oml.atomic_store_rel", &[domain, cell, init], Vec::new());
            bind1(state, cell);
        }
        "hloml.atomic_get" => {
            let cell = state.op_oml(fb, operands, 0);
            let loaded = fb.emit_op1("oml.atomic_load_acq", &[cell], Vec::new(), val_ty);
            bind1(state, loaded);
        }
        "hloml.atomic_set" => {
            let cell = state.op_oml(fb, operands, 0);
            let des = state.op_oml(fb, operands, 1);
            fb.emit_op0("oml.atomic_store_rel", &[domain, cell, des], Vec::new());
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_exchange" => {
            let cell = state.op_oml(fb, operands, 0);
            let des = state.op_oml(fb, operands, 1);
            let c0 = fb.arith_const_i64(0);
            let prev = fb.emit_op1(
                "oml.atomic_field_xchg_seqcst",
                &[domain, cell, c0, des],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        "hloml.atomic_cas" => {
            let cell = state.op_oml(fb, operands, 0);
            let exp = state.op_oml(fb, operands, 1);
            let des = state.op_oml(fb, operands, 2);
            let ok = fb.emit_op1(
                "oml.atomic_cas_seqcst",
                &[domain, cell, exp, des],
                Vec::new(),
                i1_ty,
            );
            bind1(state, fb.oml().tag_int(ok));
        }
        "hloml.atomic_fetch_add" => {
            let cell = state.op_oml(fb, operands, 0);
            let delta = state.op_oml(fb, operands, 1);
            let prev = fb.emit_op1("oml.atomic_faa_seqcst", &[cell, delta], Vec::new(), val_ty);
            bind1(state, prev);
        }
        _ => lower_interior_atomic_loc_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers OCaml 5.4 `[@atomic]` interior record field ops (enforcing OCaml 5.5.2 Bugfix #1).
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
pub(super) fn lower_interior_atomic_loc_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let i1_ty = MlirType::Builtin(BuiltinScalarType::I1);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.atomic_field_loc" => {
            let rec = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let tag0 = fb.arith_const_i64(0);
            let loc_blk = emit_alloc_and_init_block(fb, domain, tag0, &[rec, idx_t]);
            let _ = results.first().map(|r0| {
                state.atomic_locs.insert(r0.id, (rec, idx));
                state.val_map.insert(r0.id, loc_blk)
            });
        }
        "hloml.atomic_loc_get" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let loaded = fb.oml().atomic_field_load_acq(rec, idx);
            bind1(state, loaded);
        }
        "hloml.atomic_loc_set" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let des = state.op_oml(fb, operands, 1);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            fb.oml().atomic_field_store_rel(domain, rec, idx, des);
            bind1(state, emit_val_unit(fb));
        }
        "hloml.atomic_loc_exchange" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let des = state.op_oml(fb, operands, 1);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let prev = fb.emit_op1(
                "oml.atomic_field_xchg_seqcst",
                &[domain, rec, idx, des],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        "hloml.atomic_loc_cas" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let exp = state.op_oml(fb, operands, 1);
            let des = state.op_oml(fb, operands, 2);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let ok = fb.emit_op1(
                "oml.atomic_field_cas_seqcst",
                &[domain, rec, idx, exp, des],
                Vec::new(),
                i1_ty,
            );
            bind1(state, fb.oml().tag_int(ok));
        }
        "hloml.atomic_loc_faa" => {
            let src_loc = operands
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: val_ty });
            let delta = state.op_oml(fb, operands, 1);
            let (rec, idx) = resolve_atomic_loc(state, fb, src_loc);
            let prev = fb.emit_op1(
                "oml.atomic_field_faa_seqcst",
                &[rec, idx, delta],
                Vec::new(),
                val_ty,
            );
            bind1(state, prev);
        }
        _ => lower_domains_exn_and_ffi(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers domains, DLS, exceptions, switches, `box_val`/`unbox_val`, and `external` C FFI calls.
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
pub(super) fn lower_domains_exn_and_ffi(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let domain = state.domain;
    let val_ty = MlirType::Oml(OmlType::Value);
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.domain_spawn" => {
            let cl = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_domain_spawn");
            let handle = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, cl], Vec::new(), val_ty);
            bind1(state, handle);
        }
        "hloml.domain_join" => {
            let dh = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_domain_join");
            let res_v = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, dh], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, res_v);
        }
        "hloml.dls_get" => {
            let key = state.op_oml(fb, operands, 0);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_dls_get");
            let v = fb.emit_op1("oml.c_call_gc", &[domain, c_fn, key], Vec::new(), val_ty);
            state.bind_res_typed(fb, results, v);
        }
        "hloml.dls_set" => {
            let key = state.op_oml(fb, operands, 0);
            let val = state.op_oml(fb, operands, 1);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_dls_set");
            let _ = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, key, val],
                Vec::new(),
                val_ty,
            );
            bind1(state, emit_val_unit(fb));
        }
        "hloml.raise" => {
            let exn = state.op_oml(fb, operands, 0);
            let raised = fb.oml().raise_value(domain, exn);
            state.bind_res_typed(fb, results, raised);
        }
        "hloml.try_region" => {
            let body = state.op_oml(fb, operands, 0);
            let handler = state.op_oml(fb, operands, 1);
            fb.oml().frametable_anchor(&[body, handler]);
            let tok = fb.oml().push_exn_trap(domain);
            let c_fn = emit_symbol_c_ptr(fb, "olang_rt_try_region");
            let out = fb.emit_op1(
                "oml.c_call_gc",
                &[domain, c_fn, body, handler],
                Vec::new(),
                val_ty,
            );
            fb.oml().pop_exn_trap(domain, tok);
            state.bind_res_typed(fb, results, out);
        }
        "hloml.external_call" => {
            lower_external_call_op(state, fb, operands, results, attrs);
        }
        "hloml.push_try_trap"
        | "hloml.try_trap_caught"
        | "hloml.pop_try_trap"
        | "hloml.caught_exn" => {
            lower_inline_try_trap_op(state, fb, op_name, operands, results);
        }
        _ => lower_switch_and_passthrough_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers zero-allocation inline CFG `hloml.{push_try_trap,try_trap_caught,pop_try_trap,caught_exn}` ops.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
pub(super) fn lower_inline_try_trap_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) {
    let domain = state.domain;
    match op_name {
        "hloml.push_try_trap" => {
            let tok = fb.oml().push_inline_exn_trap(domain);
            state.bind_res(results, tok);
        }
        "hloml.try_trap_caught" => {
            let tok = state.op_val(fb, operands, 0);
            let tok_i64 = cast_type(fb, tok, MlirType::Builtin(BuiltinScalarType::I64));
            let c1 = fb.arith_const_i64(1);
            let low_bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, tok_i64, c1);
            let z0 = fb.arith_const_i64(0);
            let flag = emit_i64_ne(fb, low_bit, z0);
            state.bind_res(results, flag);
        }
        "hloml.pop_try_trap" => {
            let tok = state.op_val(fb, operands, 0);
            let tok_i64 = cast_type(fb, tok, MlirType::Builtin(BuiltinScalarType::I64));
            fb.oml().pop_inline_exn_trap(domain, tok_i64);
        }
        _ => {
            let exn_v = fb.oml().caught_exn(domain);
            state.bind_res_typed(fb, results, exn_v);
        }
    }
}

/// Lowers `%wasm_*` inline scalar/value marshaling primitives emitted by `[@@wasm_export]` wrappers.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prim` - Normalized `%wasm_*` primitive name.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Returns
/// `true` if `prim` was handled as a `WebAssembly` FFI marshaling intrinsic.
pub(super) fn try_lower_wasm_ffi_prim(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    prim: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> bool {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let i32_ty = MlirType::Builtin(BuiltinScalarType::I32);
    match prim {
        "%wasm_export_marker" => {
            let out = emit_val_unit(fb);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%wasm_box_bool_i32" => {
            let raw_i32 = state.op_val(fb, operands, 0);
            let wide = fb.emit_op1("llvm.zext", &[raw_i32], Vec::new(), i64_ty);
            let z0 = fb.arith_const_i64(0);
            let flag_i1 = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, wide, z0);
            let out = fb.oml().tag_int(flag_i1);
            state.bind_res_typed(fb, results, out);
            true
        }
        "%wasm_box_i32" => {
            let raw_i32 = state.op_val(fb, operands, 0);
            let sext_i64 = fb.emit_op1("llvm.sext", &[raw_i32], Vec::new(), i64_ty);
            let payload = cast_type(fb, sext_i64, val_ty);
            let sym_addr = emit_symbol_c_ptr(fb, "olang_custom_int32_ops");
            let ops_val = cast_type(fb, sym_addr, val_ty);
            let ctag = fb.arith_const_i64(i64::from(BlockTag::Custom.to_byte()));
            let blk = emit_alloc_and_init_block(fb, state.domain, ctag, &[ops_val, payload]);
            state.bind_res_typed(fb, results, blk);
            true
        }
        "%wasm_unbox_int63" => {
            let v = state.op_oml(fb, operands, 0);
            let raw = fb.oml().untag_int(v);
            state.bind_res(results, raw);
            true
        }
        "%wasm_unbox_f64" => {
            let fv = state.op_f64(fb, operands, 0);
            state.bind_float_res(fb, results, fv);
            true
        }
        "%wasm_unbox_bool_i32" => {
            let v = state.op_oml(fb, operands, 0);
            let raw64 = fb.oml().untag_int(v);
            let c1 = fb.arith_const_i64(1);
            let bit64 = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw64, c1);
            let out = fb.emit_op1("llvm.trunc", &[bit64], Vec::new(), i32_ty);
            state.bind_res(results, out);
            true
        }
        "%wasm_unbox_i32" | "%wasm_unbox_i64" => {
            let v = state.op_oml(fb, operands, 0);
            let c1 = fb.arith_const_i64(1);
            let fld = fb.oml().load_field(v, c1);
            let w = cast_type(fb, fld, i64_ty);
            let out = if prim == "%wasm_unbox_i32" {
                fb.emit_op1("llvm.trunc", &[w], Vec::new(), i32_ty)
            } else {
                w
            };
            state.bind_res(results, out);
            true
        }
        "%wasm_unbox_raw_val" => {
            let v = state.op_oml(fb, operands, 0);
            let w = cast_type(fb, v, i64_ty);
            state.bind_res(results, w);
            true
        }
        "%wasm_box_raw_val" => {
            let raw_i64 = state.op_val(fb, operands, 0);
            let v = cast_type(fb, raw_i64, val_ty);
            state.bind_res_typed(fb, results, v);
            true
        }
        _ => false,
    }
}
