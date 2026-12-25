// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Generic & flat `floatarray` allocation/access loops, stack blocks, scalar/cmp ops, and record updates.

use super::blocks_and_globals::{
    emit_alloc_and_init_block, emit_array_get, emit_array_set, emit_checked_div_or_rem,
    emit_copy_block_fields, emit_exn_or_eff_packet_ext, emit_float_array_alloc_loop, emit_i64_eq,
    emit_llvm_icmp, emit_string_literal_global,
};
use super::closures_and_calls::lower_advanced_generic_op;
use super::{
    CustomIntKind, FnLowerState, OBJECT_SLOT_TAG, cast_type, emit_const_block_global,
    emit_header_tag, emit_header_wosize, emit_llvm_i64_binop, emit_symbol_c_ptr, emit_unbox_float,
    emit_val_unit, is_direct_scalar_cmp, is_provably_immediate_hloml_ty, parse_bounds_mode_attr,
};
use crate::hloml_passes::find_attr;
use olang_error::OlangResult;
use olang_lower_hloml::compute_tag_hash_i64;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::SsaVal;
use olang_mlir::llvm_builder::LlvmIcmpPred;
use olang_types::BoundsCheckMode;
use olang_types::ocaml_abi::BlockTag;

/// Allocates a non-escaping stack-frame block via `oml.make_header` + `oml.alloc_stack_block`
/// and initializes its payload slots with `oml.store_init`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_val` - `i64` block tag byte [`SsaVal`].
/// * `fields` - Ordered `!oml.value` payload [`SsaVal`] slice.
///
/// # Returns
/// Initialized stack-frame `!oml.value` block.
pub(super) fn emit_stack_alloc_and_init_block(
    fb: &mut FunctionBuilder,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize = fb.arith_const_i64(i64::try_from(fields.len()).unwrap_or(0));
    let hdr = fb.oml().make_header(wosize, tag_val);
    let blk = fb.oml().alloc_stack_block(hdr);
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        fb.oml().store_init(blk, idx_v, f_val);
    }
    blk
}

/// Emits dynamic `Double_array_tag = 254` vs tag-`0` dispatch for polymorphic `[| e0; ... |]`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `elems` - Lowered `!oml.value` element slice.
///
/// # Returns
/// Allocated `!oml.value` array block.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
pub(super) fn emit_dynamic_construct_array(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    elems: &[SsaVal],
) -> OlangResult<SsaVal> {
    let Some(&first) = elems.first() else {
        let tag0 = fb.arith_const_i64(0);
        return Ok(emit_alloc_and_init_block(fb, domain, tag0, &[]));
    };

    let is_blk = fb.oml().is_block(first);
    let (check_tag_blk, _) = fb.create_block(&[]);
    let (flat_blk, _) = fb.create_block(&[]);
    let (boxed_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(is_blk, check_tag_blk, &[], boxed_blk, &[]);

    fb.switch_to_block(check_tag_blk)?;
    let htag = emit_header_tag(fb, first);
    let c253 = fb.arith_const_i64(i64::from(BlockTag::Double.to_byte()));
    let is_double = emit_i64_eq(fb, htag, c253);
    fb.cf_cond_br(is_double, flat_blk, &[], boxed_blk, &[]);

    fb.switch_to_block(flat_blk)?;
    let count_v = fb.arith_const_i64(i64::try_from(elems.len()).unwrap_or(0));
    let farr = fb.emit_op1(
        "oml.alloc_double_array",
        &[domain, count_v],
        Vec::new(),
        MlirType::Oml(OmlType::Value),
    );
    for (i, &el) in elems.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(i).unwrap_or(0));
        let uf = emit_unbox_float(fb, el);
        let bits = fb.emit_op1(
            "llvm.bitcast",
            &[uf],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        );
        let w = cast_type(fb, bits, MlirType::Oml(OmlType::Value));
        fb.oml().store_init(farr, idx_v, w);
    }
    fb.cf_br(join_blk, &[farr]);

    fb.switch_to_block(boxed_blk)?;
    let tag0 = fb.arith_const_i64(0);
    let uarr = emit_alloc_and_init_block(fb, domain, tag0, elems);
    fb.cf_br(join_blk, &[uarr]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(uarr))
}

/// Resolves an interior atomic field location operand into `(record_block, untagged_field_idx)`.
///
/// # Arguments
/// * `state` - Active [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_loc` - Source `!hloml.atomic_loc` [`SsaVal`].
///
/// # Returns
/// Pair `(record_val, field_idx_i64)`.
pub(super) fn resolve_atomic_loc(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    src_loc: SsaVal,
) -> (SsaVal, SsaVal) {
    if let Some(&pair) = state.atomic_locs.get(&src_loc.id) {
        return pair;
    }
    let loc_v = state.get_oml_val(fb, src_loc);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);
    let rec = fb.oml().load_field(loc_v, c0);
    let tagged_idx = fb.oml().load_field(loc_v, c1);
    let idx = fb.oml().untag_int(tagged_idx);
    (rec, idx)
}

/// Lowers a single `OpKind::Generic` operation from `hloml` into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand [`SsaVal`] slice.
/// * `results` - Source result [`SsaVal`] slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "arith.constant" => {
            let _ = results.first().map(|r0| {
                if let Some(MlirAttr::I64(v)) = find_attr(attrs, "value") {
                    state.const_i64.insert(r0.id, *v);
                }
                let out = fb.emit_op1("arith.constant", &[], attrs.to_vec(), r0.ty);
                state.val_map.insert(r0.id, out)
            });
        }
        "hloml.const_unit" => {
            let u = emit_val_unit(fb);
            bind1(state, u);
        }
        "hloml.const_bool" | "hloml.const_char" => {
            let raw = state.op_val(fb, operands, 0);
            let tagged = fb.oml().tag_int(raw);
            bind1(state, tagged);
        }
        "hloml.const_int" => {
            let o0_id = operands.first().map_or(u32::MAX, |o| o.id);
            if let Some(&k) = state.const_i64.get(&o0_id) {
                let _ = results
                    .first()
                    .map(|r0| state.const_hloml_int.insert(r0.id, k));
            }
            let raw = state.op_val(fb, operands, 0);
            let tagged = fb.oml().tag_int(raw);
            bind1(state, tagged);
        }
        "hloml.const_float" => {
            let raw_f = state.op_val(fb, operands, 0);
            state.bind_float_res(fb, results, raw_f);
        }
        "hloml.const_string" => {
            let sblk = if let Some(MlirAttr::Str(s)) = find_attr(attrs, "sym_name") {
                emit_const_block_global(fb, s)
            } else {
                let text = match find_attr(attrs, "value") {
                    Some(MlirAttr::Str(s)) => s.as_str(),
                    _ => "",
                };
                emit_string_literal_global(state, fb, text)
            };
            bind1(state, sblk);
        }
        "hloml.box_int32" | "hloml.box_int64" | "hloml.box_nativeint" => {
            let raw_v = state.op_val(fb, operands, 0);
            let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
            let (kind, raw_i64) = match op_name {
                "hloml.box_int32" => {
                    let sext_v = if raw_v.ty == MlirType::Builtin(BuiltinScalarType::I32) {
                        fb.emit_op1("llvm.sext", &[raw_v], Vec::new(), i64_ty)
                    } else {
                        let w = cast_type(fb, raw_v, i64_ty);
                        let c32 = fb.arith_const_i64(32);
                        let sh = emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, w, c32);
                        emit_llvm_i64_binop(fb, LlvmIntBinOp::Ashr, sh, c32)
                    };
                    (CustomIntKind::Int32, sext_v)
                }
                "hloml.box_int64" => (CustomIntKind::Int64, cast_type(fb, raw_v, i64_ty)),
                _ => (CustomIntKind::Nativeint, cast_type(fb, raw_v, i64_ty)),
            };
            state.bind_custom_int_res(fb, results, kind, raw_i64);
        }
        _ => lower_arith_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers 63-bit tagged integer arithmetic, float arithmetic, and comparisons into `fb`.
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
pub(super) fn lower_arith_generic_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.int_neg" => {
            let a = state.op_oml(fb, operands, 0);
            let a_w = cast_type(fb, a, i64_ty);
            let c2 = fb.arith_const_i64(2);
            let neg_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, c2, a_w);
            bind1(state, cast_type(fb, neg_w, val_ty));
        }
        "hloml.int_add" => {
            // (a + b) - 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let sum = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, aw, bw);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, sum, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_sub" => {
            // (a - b) + 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let diff = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, aw, bw);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, diff, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_mul" => {
            // ((a >> 1) * (b - 1)) + 1
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let a_shr = fb.oml().untag_int(a);
            let bw = cast_type(fb, b, i64_ty);
            let c1 = fb.arith_const_i64(1);
            let b_m1 = emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, bw, c1);
            let prod = emit_llvm_i64_binop(fb, LlvmIntBinOp::Mul, a_shr, b_m1);
            let res_w = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, prod, c1);
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_div" | "hloml.int_rem" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let rem_flag = if op_name == "hloml.int_rem" {
                AttrFlag::Enabled
            } else {
                AttrFlag::Disabled
            };
            let out = emit_checked_div_or_rem(state, fb, domain, a, b, rem_flag)?;
            bind1(state, out);
        }
        "hloml.int_and" | "hloml.int_or" | "hloml.int_xor" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let aw = cast_type(fb, a, i64_ty);
            let bw = cast_type(fb, b, i64_ty);
            let res_w = match op_name {
                "hloml.int_and" => emit_llvm_i64_binop(fb, LlvmIntBinOp::And, aw, bw),
                "hloml.int_or" => emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, aw, bw),
                _ => {
                    let x = emit_llvm_i64_binop(fb, LlvmIntBinOp::Xor, aw, bw);
                    let c1 = fb.arith_const_i64(1);
                    emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, x, c1)
                }
            };
            bind1(state, cast_type(fb, res_w, val_ty));
        }
        "hloml.int_shl" | "hloml.int_lshr" | "hloml.int_ashr" => {
            let a = state.op_oml(fb, operands, 0);
            let b = state.op_oml(fb, operands, 1);
            let x = fb.oml().untag_int(a);
            let raw_sh = fb.oml().untag_int(b);
            let mask63 = fb.arith_const_i64(63);
            let sh = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, raw_sh, mask63);
            let shifted = match op_name {
                "hloml.int_shl" => emit_llvm_i64_binop(fb, LlvmIntBinOp::Shl, x, sh),
                "hloml.int_lshr" => {
                    let u63_mask = fb.arith_const_i64(i64::MAX);
                    let masked_x = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, x, u63_mask);
                    emit_llvm_i64_binop(fb, LlvmIntBinOp::Lshr, masked_x, sh)
                }
                _ => emit_llvm_i64_binop(fb, LlvmIntBinOp::Ashr, x, sh),
            };
            bind1(state, fb.oml().tag_int(shifted));
        }
        _ => lower_float_and_cmp_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.float_*` operations and `hloml.cmp` into `fb`.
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
pub(super) fn lower_float_and_cmp_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    match op_name {
        "hloml.float_neg" => {
            let uf = state.op_f64(fb, operands, 0);
            let nf = fb.emit_op1(
                "llvm.fneg",
                &[uf],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, nf);
        }
        "hloml.float_add" | "hloml.float_sub" | "hloml.float_mul" | "hloml.float_div" => {
            let fa = state.op_f64(fb, operands, 0);
            let fb_val = state.op_f64(fb, operands, 1);
            let fop = match op_name {
                "hloml.float_add" => "llvm.fadd",
                "hloml.float_sub" => "llvm.fsub",
                "hloml.float_mul" => "llvm.fmul",
                _ => "llvm.fdiv",
            };
            let fres = fb.emit_op1(
                fop,
                &[fa, fb_val],
                Vec::new(),
                MlirType::Builtin(BuiltinScalarType::F64),
            );
            state.bind_float_res(fb, results, fres);
        }
        "hloml.cmp" => emit_hloml_cmp_op(state, fb, operands, results, attrs)?,
        _ => lower_aggregate_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.cmp` into direct integer `llvm.icmp`, fast-path immediate `eq`/`ne`, or `@caml_*`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[lhs, rhs]` operand slice.
/// * `results` - Single boolean result slice.
/// * `attrs` - Operation attributes (`predicate`, `scalar_eq`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn emit_hloml_cmp_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let a = state.op_oml(fb, operands, 0);
    let b = state.op_oml(fb, operands, 1);
    let pred = match find_attr(attrs, "predicate") {
        Some(MlirAttr::Str(s)) => s.as_str(),
        _ => "eq",
    };
    if is_direct_scalar_cmp(operands, attrs) {
        let aw = cast_type(fb, a, i64_ty);
        let bw = cast_type(fb, b, i64_ty);
        let icmp_pred = match pred {
            "ne" | "phys_ne" => LlvmIcmpPred::Ne,
            "lt" => LlvmIcmpPred::Slt,
            "le" => LlvmIcmpPred::Sle,
            "gt" => LlvmIcmpPred::Sgt,
            "ge" => LlvmIcmpPred::Sge,
            _ => LlvmIcmpPred::Eq,
        };
        let flag_i1 = emit_llvm_icmp(fb, icmp_pred, aw, bw);
        state.bind_bool_i1_res(fb, results, flag_i1);
    } else if matches!(pred, "eq" | "ne") {
        let aw = cast_type(fb, a, i64_ty);
        let bw = cast_type(fb, b, i64_ty);
        let either_bits = emit_llvm_i64_binop(fb, LlvmIntBinOp::Or, aw, bw);
        let c1 = fb.arith_const_i64(1);
        let c0 = fb.arith_const_i64(0);
        let low_bit = emit_llvm_i64_binop(fb, LlvmIntBinOp::And, either_bits, c1);
        let any_imm = emit_llvm_icmp(fb, LlvmIcmpPred::Ne, low_bit, c0);
        let (imm_blk, _) = fb.create_block(&[]);
        let (blk_blk, _) = fb.create_block(&[]);
        let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);
        fb.cf_cond_br(any_imm, imm_blk, &[], blk_blk, &[]);

        fb.switch_to_block(imm_blk)?;
        let icmp_p = if pred == "ne" {
            LlvmIcmpPred::Ne
        } else {
            LlvmIcmpPred::Eq
        };
        let flag_i1 = emit_llvm_icmp(fb, icmp_p, aw, bw);
        let flag_i64 = fb.emit_op1("llvm.zext", &[flag_i1], Vec::new(), i64_ty);
        let imm_res = fb.oml().tag_int(flag_i64);
        fb.cf_br(join_blk, &[imm_res]);

        fb.switch_to_block(blk_blk)?;
        let c_sym = if pred == "ne" {
            "caml_notequal"
        } else {
            "caml_equal"
        };
        let c_ptr = emit_symbol_c_ptr(fb, c_sym);
        let slow_res = fb.emit_op1(
            "oml.c_call_noalloc",
            &[c_ptr, a, b],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        );
        fb.cf_br(join_blk, &[slow_res]);

        fb.switch_to_block(join_blk)?;
        state.bind_res(results, join_args.first().copied().unwrap_or(imm_res));
    } else {
        let c_sym = match pred {
            "lt" => "caml_lessthan",
            "le" => "caml_lessequal",
            "gt" => "caml_greaterthan",
            _ => "caml_greaterequal",
        };
        let c_ptr = emit_symbol_c_ptr(fb, c_sym);
        let out = fb.emit_op1(
            "oml.c_call_noalloc",
            &[c_ptr, a, b],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        );
        state.bind_res(results, out);
    }
    Ok(())
}

/// Emits `hloml.read_tag` CFG branching across immediate vs structured ADT block tags.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn emit_read_tag_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let adt_v = state.op_oml(fb, operands, 0);
    let is_imm = fb.oml().is_immediate(adt_v);
    let (imm_blk, _) = fb.create_block(&[]);
    let (std_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);
    fb.cf_cond_br(is_imm, imm_blk, &[], std_blk, &[]);
    fb.switch_to_block(imm_blk)?;
    fb.cf_br(join_blk, &[adt_v]);
    fb.switch_to_block(std_blk)?;
    let htag = emit_header_tag(fb, adt_v);
    let blk_bias = fb.arith_const_i64(4096);
    let biased = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, htag, blk_bias);
    let ttag = fb.oml().tag_int(biased);
    fb.cf_br(join_blk, &[ttag]);
    fb.switch_to_block(join_blk)?;
    state.bind_res(results, join_args.first().copied().unwrap_or(adt_v));
    Ok(())
}

/// Emits `hloml.read_exn_tag` extracting `slot[1]` (`oo_id`) from a nullary `Object_tag (248)` slot
/// or a parameterized tag-`0` `[slot, ...]` exception/effect packet.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn emit_read_exn_tag_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> OlangResult<()> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let pkt_v = state.op_oml(fb, operands, 0);
    let is_imm = fb.oml().is_immediate(pkt_v);
    let (imm_blk, _) = fb.create_block(&[]);
    let (blk_blk, _) = fb.create_block(&[]);
    let (nullary_blk, _) = fb.create_block(&[]);
    let (param_blk, _) = fb.create_block(&[]);
    let (slot_blk, slot_args) = fb.create_block(&[val_ty]);
    let (slot_load_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[val_ty]);
    fb.cf_cond_br(is_imm, imm_blk, &[], blk_blk, &[]);
    fb.switch_to_block(imm_blk)?;
    fb.cf_br(join_blk, &[pkt_v]);
    fb.switch_to_block(blk_blk)?;
    let htag = emit_header_tag(fb, pkt_v);
    let obj_c = fb.arith_const_i64(OBJECT_SLOT_TAG);
    let is_obj = emit_i64_eq(fb, htag, obj_c);
    fb.cf_cond_br(is_obj, nullary_blk, &[], param_blk, &[]);
    fb.switch_to_block(nullary_blk)?;
    fb.cf_br(slot_blk, &[pkt_v]);
    fb.switch_to_block(param_blk)?;
    let c0 = fb.arith_const_i64(0);
    let f0 = fb.oml().load_field(pkt_v, c0);
    fb.cf_br(slot_blk, &[f0]);
    fb.switch_to_block(slot_blk)?;
    let slot_v = slot_args.first().copied().unwrap_or(pkt_v);
    let slot_imm = fb.oml().is_immediate(slot_v);
    fb.cf_cond_br(slot_imm, imm_blk, &[], slot_load_blk, &[]);
    fb.switch_to_block(slot_load_blk)?;
    let c1 = fb.arith_const_i64(1);
    let oid_v = fb.oml().load_field(slot_v, c1);
    fb.cf_br(join_blk, &[oid_v]);
    fb.switch_to_block(join_blk)?;
    state.bind_res(results, join_args.first().copied().unwrap_or(pkt_v));
    Ok(())
}

/// Lowers tuple, record, ADT, polymorphic variant, and array `hloml` operations into `fb`.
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
pub(super) fn lower_aggregate_generic_op(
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
        "hloml.construct_tuple"
        | "hloml.construct_record"
        | "hloml.construct_iarray"
        | "hloml.pack_module" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let tag0 = fb.arith_const_i64(0);
            let blk = emit_alloc_and_init_block(fb, domain, tag0, &fields);
            bind1(state, blk);
        }
        "hloml.stack_construct_tuple" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let tag0 = fb.arith_const_i64(0);
            let blk = emit_stack_alloc_and_init_block(fb, tag0, &fields);
            bind1(state, blk);
        }
        "hloml.make_exn" => {
            let mut fields = Vec::with_capacity(operands.len());
            for &o in operands {
                fields.push(state.get_oml_val(fb, o));
            }
            let exn_name = match find_attr(attrs, "exn") {
                Some(MlirAttr::Str(s)) => s.clone(),
                _ => String::from("Exn"),
            };
            let explicit_tag = if matches!(
                find_attr(attrs, "dynamic_tag"),
                Some(MlirAttr::Flag(AttrFlag::Enabled))
            ) {
                fields.pop()
            } else {
                None
            };
            let blk = emit_exn_or_eff_packet_ext(state, fb, &exn_name, &fields, explicit_tag);
            bind1(state, blk);
        }
        "hloml.record_with_update" => {
            lower_record_with_update(state, fb, operands, results, attrs)?;
        }
        "hloml.construct_adt" | "hloml.stack_construct_adt" => {
            let tag_op = state.op_oml(fb, operands, 0);
            let payload_ops = operands.get(1..).unwrap_or_default();
            if payload_ops.is_empty() {
                bind1(state, tag_op);
            } else {
                let mut fields = Vec::with_capacity(payload_ops.len());
                for &o in payload_ops {
                    fields.push(state.get_oml_val(fb, o));
                }
                let raw_tag = fb.oml().untag_int(tag_op);
                let blk = if op_name == "hloml.stack_construct_adt" {
                    emit_stack_alloc_and_init_block(fb, raw_tag, &fields)
                } else {
                    emit_alloc_and_init_block(fb, domain, raw_tag, &fields)
                };
                bind1(state, blk);
            }
        }
        "hloml.read_tag" => {
            emit_read_tag_op(state, fb, operands, results)?;
        }
        "hloml.read_exn_tag" => {
            emit_read_exn_tag_op(state, fb, operands, results)?;
        }
        "hloml.project_field" | "hloml.unpack_module" => {
            let agg = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let loaded = fb.oml().load_field(agg, idx);
            state.bind_res_typed(fb, results, loaded);
        }
        "hloml.mutate_field" => {
            lower_mutate_field_op(state, fb, operands, results, attrs);
        }
        _ => lower_polyvar_and_array_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.mutate_field` into `oml.store_init` (on provable immediates) or `oml.caml_modify` (preserving `tmc_init`).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[aggregate, index, value]` operand slice.
/// * `results` - Single `!hloml.unit` result slice.
/// * `attrs` - Operation attributes (`tmc_init` when emitted by TMC hole initialization).
pub(super) fn lower_mutate_field_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) {
    let agg = state.op_oml(fb, operands, 0);
    let idx_t = state.op_oml(fb, operands, 1);
    let val = state.op_oml(fb, operands, 2);
    let idx = fb.oml().untag_int(idx_t);
    if operands
        .get(2)
        .is_some_and(|op| is_provably_immediate_hloml_ty(op.ty))
    {
        fb.oml().store_init(agg, idx, val);
    } else if find_attr(attrs, "tmc_init").is_some() {
        fb.emit_op0(
            "oml.caml_modify",
            &[state.domain, agg, idx, val],
            vec![(String::from("tmc_init"), MlirAttr::Flag(AttrFlag::Enabled))],
        );
    } else {
        fb.oml().caml_modify(state.domain, agg, idx, val);
    }
    state.bind_res(results, emit_val_unit(fb));
}

/// Allocates and initializes a flat `Double_array_tag` (`254`) block for `hloml.construct_float_array`.
///
/// # Arguments
/// * `state` - Enclosing [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - Domain state [`SsaVal`].
/// * `operands` - Float element [`SsaVal`] slice.
///
/// # Returns
/// Initialized flat float array [`SsaVal`].
pub(super) fn emit_construct_float_array(
    state: &FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    operands: &[SsaVal],
) -> SsaVal {
    let count_v = fb.arith_const_i64(i64::try_from(operands.len()).unwrap_or(0));
    let farr = fb.oml().alloc_double_array(domain, count_v);
    for (i, &op_s) in operands.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(i).unwrap_or(0));
        let uf = state.get_f64_val(fb, op_s);
        fb.oml()
            .float_array_set(farr, idx_v, uf, BoundsCheckMode::ProvablyInBounds);
    }
    farr
}

/// Lowers static `hloml.float_array_*` and `hloml.construct_float_array` operations into `fb`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operation name string.
/// * `operands` - Source operand slice.
/// * `results` - Source result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Returns
/// `true` if `op_name` was handled as a static float-array operation.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_static_float_array_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<bool> {
    let domain = state.domain;
    match op_name {
        "hloml.construct_float_array" => {
            let farr = emit_construct_float_array(state, fb, domain, operands);
            state.bind_res(results, farr);
        }
        "hloml.float_array_alloc" => {
            let count_t = state.op_oml(fb, operands, 0);
            let count_i64 = fb.oml().untag_int(count_t);
            let init_f = state.op_f64(fb, operands, 1);
            let farr = emit_float_array_alloc_loop(fb, domain, count_i64, init_f)?;
            state.bind_res(results, farr);
        }
        "hloml.float_array_len" | "hloml.array_len" => {
            let seq = state.op_oml(fb, operands, 0);
            let wo = emit_header_wosize(fb, seq);
            state.bind_res(results, fb.oml().tag_int(wo));
        }
        "hloml.float_array_get" => {
            let bounds_mode = parse_bounds_mode_attr(attrs);
            let arr = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let got_f = fb.oml().float_array_get(arr, idx, bounds_mode);
            state.bind_float_res(fb, results, got_f);
        }
        "hloml.float_array_set" => {
            let bounds_mode = parse_bounds_mode_attr(attrs);
            let arr = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            let idx = fb.oml().untag_int(idx_t);
            let val_f = state.op_f64(fb, operands, 2);
            fb.oml().float_array_set(arr, idx, val_f, bounds_mode);
            state.bind_res(results, emit_val_unit(fb));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Lowers polymorphic variants and uniform/flat-float arrays into `fb`.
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
pub(super) fn lower_polyvar_and_array_op(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    if lower_static_float_array_op(state, fb, op_name, operands, results, attrs)? {
        return Ok(());
    }
    let val_ty = MlirType::Oml(OmlType::Value);
    let domain = state.domain;
    let bind1 = |st: &mut FnLowerState, out: SsaVal| st.bind_res(results, out);

    match op_name {
        "hloml.poly_var_make" => {
            let hash_v = if let Some(&h_op) = operands.first() {
                state.get_oml_val(fb, h_op)
            } else {
                let tag_name = match find_attr(attrs, "tag_name") {
                    Some(MlirAttr::Str(s)) => s.as_str(),
                    _ => "Tag",
                };
                let hc = fb.arith_const_i64(compute_tag_hash_i64(tag_name));
                fb.oml().tag_int(hc)
            };
            if let Some(&payload_src) = operands.get(1) {
                let payload_v = state.get_oml_val(fb, payload_src);
                let tag0 = fb.arith_const_i64(0);
                let blk = emit_alloc_and_init_block(fb, domain, tag0, &[hash_v, payload_v]);
                bind1(state, blk);
            } else {
                bind1(state, hash_v);
            }
        }
        "hloml.poly_var_hash" => {
            let pv = state.op_oml(fb, operands, 0);
            let is_imm = fb.oml().is_immediate(pv);
            let (imm_blk, _) = fb.create_block(&[]);
            let (blk_blk, _) = fb.create_block(&[]);
            let (join_blk, join_args) = fb.create_block(&[val_ty]);
            fb.cf_cond_br(is_imm, imm_blk, &[], blk_blk, &[]);
            fb.switch_to_block(imm_blk)?;
            fb.cf_br(join_blk, &[pv]);
            fb.switch_to_block(blk_blk)?;
            let c0 = fb.arith_const_i64(0);
            let h = fb.oml().load_field(pv, c0);
            fb.cf_br(join_blk, &[h]);
            fb.switch_to_block(join_blk)?;
            bind1(state, join_args.first().copied().unwrap_or(pv));
        }
        "hloml.construct_array" => {
            let mut elems = Vec::with_capacity(operands.len());
            for &o in operands {
                elems.push(state.get_oml_val(fb, o));
            }
            let arr = emit_dynamic_construct_array(fb, domain, &elems)?;
            bind1(state, arr);
        }
        "hloml.array_get" => {
            let is_static_float_arr =
                operands.first().map(|v| v.ty) == Some(MlirType::Hloml(HlomlType::FloatArray));
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            if is_static_float_arr {
                let idx = fb.oml().untag_int(idx_t);
                let got_f = fb.oml().float_array_get(seq, idx, BoundsCheckMode::Checked);
                state.bind_float_res(fb, results, got_f);
            } else {
                let res_ty = results.first().map(|r| r.ty);
                let got = emit_array_get(state, fb, domain, seq, idx_t, res_ty)?;
                bind1(state, got);
            }
        }
        "hloml.array_set" => {
            let is_static_float_arr =
                operands.first().map(|v| v.ty) == Some(MlirType::Hloml(HlomlType::FloatArray));
            let seq = state.op_oml(fb, operands, 0);
            let idx_t = state.op_oml(fb, operands, 1);
            if is_static_float_arr {
                let idx = fb.oml().untag_int(idx_t);
                let val_f = state.op_f64(fb, operands, 2);
                fb.oml()
                    .float_array_set(seq, idx, val_f, BoundsCheckMode::Checked);
                bind1(state, emit_val_unit(fb));
            } else {
                let elem_ty = operands.get(2).map(|v| v.ty);
                let val = state.op_oml(fb, operands, 2);
                let unit_v = emit_array_set(state, fb, domain, seq, (idx_t, val), elem_ty)?;
                bind1(state, unit_v);
            }
        }
        _ => lower_advanced_generic_op(state, fb, op_name, operands, results, attrs)?,
    }
    Ok(())
}

/// Lowers `hloml.record_with_update` by cloning fields of the base record and overriding updated slots.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `operands` - `[base, update0, ...]` (with `slots` attribute) or `[base, idx0, val0, ...]`.
/// * `results` - Single `!hloml.record` result slice.
/// * `attrs` - Operation attribute slice.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn lower_record_with_update(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    operands: &[SsaVal],
    results: &[SsaVal],
    attrs: &[(String, MlirAttr)],
) -> OlangResult<()> {
    let base = state.op_oml(fb, operands, 0);
    let wo = emit_header_wosize(fb, base);
    let tag = emit_header_tag(fb, base);
    let hdr = fb.oml().make_header(wo, tag);
    let copy_blk = fb.oml().alloc_small(state.domain, hdr);
    emit_copy_block_fields(fb, base, copy_blk, wo)?;

    let rest = operands.get(1..).unwrap_or_default();
    if let Some(MlirAttr::DenseI64Array(slots)) = find_attr(attrs, "slots") {
        for (&slot_idx, &val_s) in slots.iter().zip(rest.iter()) {
            let v = state.get_oml_val(fb, val_s);
            let raw_i = fb.arith_const_i64(slot_idx);
            fb.oml().store_init(copy_blk, raw_i, v);
        }
    } else {
        let mut i = 0;
        while let (Some(&idx_s), Some(&val_s)) = (rest.get(i), rest.get(i.saturating_add(1))) {
            let v = state.get_oml_val(fb, val_s);
            let raw_i = if let Some(&k) = state.const_hloml_int.get(&idx_s.id) {
                fb.arith_const_i64(k)
            } else {
                let idx_t = state.get_oml_val(fb, idx_s);
                fb.oml().untag_int(idx_t)
            };
            fb.oml().store_init(copy_blk, raw_i, v);
            i = i.saturating_add(2);
        }
    }

    state.bind_res(results, copy_blk);
    Ok(())
}
