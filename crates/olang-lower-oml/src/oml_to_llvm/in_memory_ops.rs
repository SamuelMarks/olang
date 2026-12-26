// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Direct in-memory `LlvmDialectBuilder` instruction lowering for constants, memory, calls, and statepoints.

use super::gc_liveness::{GcLivenessPlan, analyze_gc_liveness};
use super::in_memory_module::{
    emit_builder_cond_br, emit_builder_func_call_op, emit_builder_switch,
};
use super::text_alloc_and_tags::{GenericOpView, check_tail_position, parse_oml_bounds_mode};
use super::wasm_shadow_roots::function_has_self_musttail;
use super::{lower_oml_type_to_llvm_str_with_mode, resolve_callee_cconv};
use crate::hloml_passes::find_attr;
use crate::oml_passes::compute_gc_leaf_set;
use crate::oml_passes::oml_op_at;
use melior::ir::ValueLike as _;
use olang_error::OlangResult;
use olang_mlir::LlvmDialectBuilder;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::LlvmIntBinOp as BuilderIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::llvm_builder::FastMathMode;
use olang_mlir::llvm_builder::LlvmFloatBinOp;
use olang_mlir::llvm_builder::LlvmGepBounds;
use olang_mlir::llvm_builder::LlvmIcmpPred;
use olang_mlir::llvm_builder::LlvmTailKind;
use olang_types::BoundsCheckMode;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Checks whether every operation in `module` is supported by the zero-text [`LlvmDialectBuilder`]
/// fast path (scalar/int63, unboxed `f64` SIMD, stack `alloca` blocks, `GcLeaf` functions, CFG, and calls).
///
/// # Arguments
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// `true` when `module` can be constructed directly via [`LlvmDialectBuilder`] without text emission.
pub(super) fn is_direct_llvm_builder_module(
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
) -> bool {
    if !matches!(
        gc_mode,
        GcRootLoweringMode::StatepointStackmaps | GcRootLoweringMode::WasmLinearShadowStack
    ) {
        return false;
    }
    let wasm_leaf_set =
        (gc_mode == GcRootLoweringMode::WasmLinearShadowStack).then(|| compute_gc_leaf_set(module));
    for f in &module.functions {
        if f.blocks.is_empty() {
            continue;
        }
        if f.debug.fn_loc.is_some()
            || !f.debug.op_locs.is_empty()
            || !f.debug.ssa_locs.is_empty()
            || !f.debug.variables.is_empty()
        {
            return false;
        }
        if let Some(leaf_fns) = &wasm_leaf_set
            && !leaf_fns.contains(&f.sym_name)
            && !analyze_gc_liveness(f, gc_mode, leaf_fns)
                .root_slots
                .is_empty()
        {
            return false;
        }
        let param_tys: Vec<&'static str> = f
            .arg_types
            .iter()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode))
            .collect();
        let ret_ty = f
            .ret_types
            .first()
            .map(|&t| lower_oml_type_to_llvm_str_with_mode(t, gc_mode));
        if function_has_self_musttail(f, &param_tys, ret_ty, gc_mode) {
            return false;
        }
        for blk in &f.blocks {
            for op in &blk.ops {
                if let OpKind::Generic {
                    op_name,
                    operands,
                    attrs,
                    ..
                } = op
                {
                    let supported = match op_name.as_str() {
                        "arith.constant"
                        | "oml.tag_int"
                        | "oml.untag_int"
                        | "oml.make_header"
                        | "oml.header_tag"
                        | "oml.header_wosize"
                        | "oml.alloc_stack_block"
                        | "oml.load_field"
                        | "oml.store_init"
                        | "oml.direct_call"
                        | "llvm.fneg"
                        | "llvm.fadd"
                        | "llvm.fsub"
                        | "llvm.fmul"
                        | "llvm.fdiv"
                        | "llvm.add"
                        | "llvm.sub"
                        | "llvm.mul"
                        | "llvm.and"
                        | "llvm.or"
                        | "llvm.xor"
                        | "llvm.shl"
                        | "llvm.lshr"
                        | "llvm.ashr" => true,
                        "oml.float_array_get" | "oml.float_array_set" => {
                            parse_oml_bounds_mode(attrs) != BoundsCheckMode::Checked
                        }
                        "llvm.icmp" => operands.len() >= 2,
                        _ => false,
                    };
                    if !supported {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Map of hoisted entry-block stack `alloca` `(base_ptr, payload_ptr)` SSA values.
pub(super) type BuilderStackPtrMap<'c, 'r> =
    BTreeMap<u32, (melior::ir::Value<'c, 'r>, melior::ir::Value<'c, 'r>)>;

/// Map of defined in-memory SSA values (`ssa_id -> Value`).
pub(super) type BuilderValMap<'c, 'r> = BTreeMap<u32, melior::ir::Value<'c, 'r>>;

/// Returns the heap-block address pointer type (`!llvm.ptr<1>` under statepoints, `!llvm.ptr` otherwise).
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
///
/// # Returns
/// Address-space-1 or address-space-0 pointer [`melior::ir::Type`].
pub(super) const fn builder_heap_ptr_type<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
) -> melior::ir::Type<'c> {
    match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => b.gc_ptr_type(),
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
            b.ptr_type()
        }
    }
}

/// Maps an [`MlirType`] directly to a `melior::ir::Type<'c>` on `b` under `gc_mode`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `ty` - Source [`MlirType`].
/// * `is_stack_or_imm` - `(is_stack_blk, is_imm)` overrides for `!oml.value` SSA slots.
///
/// # Returns
/// Corresponding LLVM dialect [`melior::ir::Type`].
pub(super) const fn builder_llvm_type<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    ty: MlirType,
    is_stack_or_imm: (bool, bool),
) -> melior::ir::Type<'c> {
    let (is_stack, is_imm) = is_stack_or_imm;
    if is_stack {
        return b.ptr_type();
    }
    if is_imm && matches!(ty, MlirType::Oml(OmlType::Value) | MlirType::Hloml(_)) {
        return b.i64_type();
    }
    match ty {
        MlirType::Builtin(BuiltinScalarType::I1) => b.i1_type(),
        MlirType::Builtin(BuiltinScalarType::I8) => b.i8_type(),
        MlirType::Builtin(BuiltinScalarType::I32) => b.i32_type(),
        MlirType::Builtin(BuiltinScalarType::I64) | MlirType::Oml(OmlType::Header) => b.i64_type(),
        MlirType::Builtin(BuiltinScalarType::F64) => b.f64_type(),
        MlirType::Builtin(BuiltinScalarType::LlvmPtr)
        | MlirType::Oml(OmlType::DomainState | OmlType::CPtr) => b.ptr_type(),
        MlirType::Oml(OmlType::Fiber) => builder_heap_ptr_type(b, gc_mode),
        MlirType::Oml(OmlType::Value) | MlirType::Hloml(_) => match gc_mode {
            GcRootLoweringMode::StatepointStackmaps => b.gc_ptr_type(),
            GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => {
                b.i64_type()
            }
        },
    }
}

/// Coerces an in-memory `melior::ir::Value<'c, 'b>` from `val.r#type()` to `dst_ty` without `addrspacecast`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `val` - Source SSA [`melior::ir::Value`].
/// * `dst_ty` - Target [`melior::ir::Type`].
///
/// # Returns
/// Coerced [`melior::ir::Value`].
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if conversion instruction emission fails.
pub(super) fn coerce_builder_val<'c, 'b>(
    b: &LlvmDialectBuilder<'c>,
    block: &'b melior::ir::Block<'c>,
    val: melior::ir::Value<'c, 'b>,
    dst_ty: melior::ir::Type<'c>,
) -> OlangResult<melior::ir::Value<'c, 'b>> {
    let src_ty = val.r#type();
    if src_ty == dst_ty {
        return Ok(val);
    }
    let i1_t = b.i1_type();
    let i8_t = b.i8_type();
    let i32_t = b.i32_type();
    let i64_t = b.i64_type();
    let f64_t = b.f64_type();
    if src_ty != i64_t {
        let as_i64 = if src_ty == i1_t || src_ty == i8_t || src_ty == i32_t {
            b.zext(block, val, i64_t)
        } else if src_ty == f64_t {
            b.bitcast(block, val, i64_t)
        } else {
            b.ptrtoint(block, val, i64_t)
        };
        return as_i64.and_then(|v64| coerce_builder_val(b, block, v64, dst_ty));
    }
    if dst_ty == i1_t || dst_ty == i8_t || dst_ty == i32_t {
        b.trunc(block, val, dst_ty)
    } else if dst_ty == f64_t {
        b.bitcast(block, val, f64_t)
    } else {
        b.inttoptr(block, val, dst_ty)
    }
}

/// Looks up `s` in `vals` (falling back to tagged `Val_unit = 1 : i64`) and coerces to `dst_ty`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Active [`BuilderValMap`].
/// * `s` - Requested [`SsaVal`].
/// * `dst_ty` - Target [`melior::ir::Type`].
///
/// # Returns
/// Coerced [`melior::ir::Value`].
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn lookup_coerced_builder_val<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    block: &'r melior::ir::Block<'c>,
    vals: &BuilderValMap<'c, 'r>,
    s: SsaVal,
    dst_ty: melior::ir::Type<'c>,
) -> OlangResult<melior::ir::Value<'c, 'r>> {
    vals.get(&s.id)
        .copied()
        .ok_or(())
        .or_else(|()| b.const_i64(block, 1))
        .and_then(|v| coerce_builder_val(b, block, v, dst_ty))
}

/// Emits constant, immediate-tagging, and `oml.make_header` ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `Ok(true)` if handled, `Ok(false)` to delegate to header-extract / memory / ALU builder helpers.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_const_and_tag_op<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> OlangResult<bool> {
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let i64_t = b.i64_type();
    match op_name {
        "arith.constant" => {
            let v_res = match find_attr(attrs, "value") {
                Some(MlirAttr::Flag(fl)) => b.const_i1(block, *fl),
                Some(MlirAttr::I8(n)) => {
                    b.const_i64(block, i64::from(u8::from_ne_bytes(n.to_ne_bytes())))
                }
                Some(MlirAttr::I32(n)) => b.const_i32(block, *n),
                Some(MlirAttr::F64Bits(bits)) => b.const_f64(block, f64::from_bits(*bits)),
                Some(MlirAttr::I64(n)) => b.const_i64(block, *n),
                _ => b.const_i64(block, 0),
            };
            v_res.map(|v| {
                vals.insert(res.id, v);
                true
            })
        }
        "oml.tag_int" => {
            let src = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, vals, src, i64_t)
                .and_then(|sv| {
                    b.const_i64(block, 1).and_then(|c1| {
                        b.int_binop(block, BuilderIntBinOp::Shl, sv, c1)
                            .and_then(|sh| b.int_binop(block, BuilderIntBinOp::Or, sh, c1))
                    })
                })
                .and_then(|tagged| {
                    let dst_t = builder_llvm_type(
                        b,
                        gc_mode,
                        res.ty,
                        (false, plan.immediates.contains(&res.id)),
                    );
                    coerce_builder_val(b, block, tagged, dst_t)
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        "oml.untag_int" => {
            let src = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, vals, src, i64_t)
                .and_then(|sv| {
                    b.const_i64(block, 1)
                        .and_then(|c1| b.int_binop(block, BuilderIntBinOp::Ashr, sv, c1))
                })
                .and_then(|u| {
                    coerce_builder_val(
                        b,
                        block,
                        u,
                        builder_llvm_type(b, gc_mode, res.ty, (false, false)),
                    )
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        "oml.make_header" => {
            let wo = oml_op_at(operands, 0);
            let tg = oml_op_at(operands, 1);
            lookup_coerced_builder_val(b, block, vals, wo, i64_t)
                .and_then(|wv| {
                    lookup_coerced_builder_val(b, block, vals, tg, i64_t).and_then(|tv| {
                        b.const_i64(block, 10).and_then(|c10| {
                            b.const_i64(block, 255).and_then(|cff| {
                                b.int_binop(block, BuilderIntBinOp::Shl, wv, c10)
                                    .and_then(|hi| {
                                        b.int_binop(block, BuilderIntBinOp::And, tv, cff).and_then(
                                            |lo| b.int_binop(block, BuilderIntBinOp::Or, hi, lo),
                                        )
                                    })
                            })
                        })
                    })
                })
                .map(|v| {
                    vals.insert(res.id, v);
                    true
                })
        }
        _ => Ok(false),
    }
}

/// Emits `oml.header_tag`, `oml.header_wosize`, and `oml.alloc_stack_block` ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `stack_ptrs` - Hoisted [`BuilderStackPtrMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Returns
/// `Ok(true)` if handled, `Ok(false)` otherwise.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_mem_and_hdr_op<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    stack_ptrs: &BuilderStackPtrMap<'c, 'r>,
    plan: &GcLivenessPlan,
    op: GenericOpView<'_>,
) -> OlangResult<bool> {
    emit_builder_const_and_tag_op(b, gc_mode, block, vals, plan, op).and_then(|handled| {
        if handled {
            return Ok(true);
        }
        let (op_name, operands, results, _attrs) = op;
        let res = oml_op_at(results, 0);
        let i64_t = b.i64_type();
        let heap_p = builder_heap_ptr_type(b, gc_mode);
        match op_name {
            "oml.header_tag" | "oml.header_wosize" => {
                let blk_s = oml_op_at(operands, 0);
                let load_hdr = if let Some(&(base_p, _)) = stack_ptrs.get(&blk_s.id) {
                    b.load_typed(block, base_p, i64_t, 8)
                } else {
                    lookup_coerced_builder_val(b, block, vals, blk_s, heap_p).and_then(|gp| {
                        b.const_i64(block, -1).and_then(|cm1| {
                            b.gep_i64(block, gp, &[cm1], LlvmGepBounds::Unchecked)
                                .and_then(|hp| b.load_typed(block, hp, i64_t, 8))
                        })
                    })
                };
                load_hdr
                    .and_then(|hw| {
                        if op_name == "oml.header_tag" {
                            b.const_i64(block, 255)
                                .and_then(|cff| b.int_binop(block, BuilderIntBinOp::And, hw, cff))
                        } else {
                            b.const_i64(block, 10)
                                .and_then(|c10| b.int_binop(block, BuilderIntBinOp::Lshr, hw, c10))
                        }
                    })
                    .map(|v| {
                        vals.insert(res.id, v);
                        true
                    })
            }
            "oml.alloc_stack_block" => {
                let hdr_s = oml_op_at(operands, 0);
                stack_ptrs
                    .get(&res.id)
                    .copied()
                    .map_or(Ok(true), |(base_p, payload_p)| {
                        let static_pair = plan
                            .stack_blocks
                            .get(&res.id)
                            .and_then(|&(wo_opt, tag_opt)| Some((wo_opt?, tag_opt?)));
                        let hdr_val = if let Some((wo_k, tag_k)) = static_pair {
                            let packed = (wo_k << 10) | (3_i64 << 8) | (tag_k & 0xFF);
                            b.const_i64(block, packed)
                        } else {
                            lookup_coerced_builder_val(b, block, vals, hdr_s, i64_t).and_then(
                                |hv| {
                                    b.const_i64(block, 768).and_then(|c768| {
                                        b.int_binop(block, BuilderIntBinOp::Or, hv, c768)
                                    })
                                },
                            )
                        };
                        hdr_val
                            .and_then(|bh| b.store_typed(block, bh, base_p, 8))
                            .map(|()| {
                                vals.insert(res.id, payload_p);
                                true
                            })
                    })
            }
            _ => Ok(false),
        }
    })
}

/// Selects [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`) for a direct [`LlvmDialectBuilder`] call.
///
/// # Arguments
/// * `fctx` - Enclosing [`BuilderFnCtx`].
/// * `callee` - Callee symbol name.
/// * `callee_cc` - Callee [`LlvmCallingConv`].
/// * `arg_tys` - Lowered call argument types.
/// * `call_rt` - Lowered call return type.
/// * `is_tail` - Whether the call is immediately followed by `FuncReturn` of its result.
///
/// # Returns
/// [`LlvmTailKind`] for `call_direct_with_cconv`.
pub(super) fn select_builder_tail_kind<'c>(
    fctx: &BuilderFnCtx<'_, 'c, '_>,
    callee: &str,
    callee_cc: LlvmCallingConv,
    arg_tys: &[melior::ir::Type<'c>],
    call_rt: Option<melior::ir::Type<'c>>,
    is_tail: AttrFlag,
) -> LlvmTailKind {
    if is_tail == AttrFlag::Disabled {
        return LlvmTailKind::None;
    }
    let can_musttail = fctx.fn_cconv == callee_cc
        && fctx.stack_ptrs.is_empty()
        && fctx.param_tys == arg_tys
        && fctx.ret_ty == call_rt
        && (fctx.gc_mode == GcRootLoweringMode::WasmLinearShadowStack
            || (fctx.gc_leaf_fns.contains(callee) && fctx.is_leaf));
    if can_musttail {
        LlvmTailKind::MustTail
    } else {
        LlvmTailKind::Tail
    }
}

/// Emits field/float-array load/store, direct call, float, comparison, and integer ALU ops on `b`.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_generic_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    emit_builder_mem_and_hdr_op(
        b,
        gc_mode,
        block,
        &mut fctx.vals,
        &fctx.stack_ptrs,
        plan,
        op,
    )
    .and_then(|done| {
        if done {
            return Ok(());
        }
        let (op_name, operands, results, _attrs) = op;
        let res = oml_op_at(results, 0);
        let i64_t = b.i64_type();
        let heap_p = builder_heap_ptr_type(b, gc_mode);
        let val_w = builder_llvm_type(b, gc_mode, MlirType::Oml(OmlType::Value), (false, false));
        match op_name {
            "oml.load_field" => {
                let blk_s = oml_op_at(operands, 0);
                let idx_s = oml_op_at(operands, 1);
                let dst_t = builder_llvm_type(
                    b,
                    gc_mode,
                    res.ty,
                    (
                        plan.stack_blocks.contains_key(&res.id),
                        plan.immediates.contains(&res.id),
                    ),
                );
                lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t)
                    .and_then(|iv| {
                        if let Some(&(_, payload_p)) = fctx.stack_ptrs.get(&blk_s.id) {
                            b.gep_i64(block, payload_p, &[iv], LlvmGepBounds::InBounds)
                        } else {
                            lookup_coerced_builder_val(b, block, &fctx.vals, blk_s, heap_p)
                                .and_then(|gp| {
                                    b.gep_i64(block, gp, &[iv], LlvmGepBounds::Unchecked)
                                })
                        }
                    })
                    .and_then(|fp| b.load_typed(block, fp, dst_t, 8))
                    .map(|v| {
                        fctx.vals.insert(res.id, v);
                    })
            }
            "oml.store_init" => {
                let blk_s = oml_op_at(operands, 0);
                let idx_s = oml_op_at(operands, 1);
                let elem_s = oml_op_at(operands, 2);
                lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t).and_then(|iv| {
                    if let Some(&(_, payload_p)) = fctx.stack_ptrs.get(&blk_s.id) {
                        let vt = builder_llvm_type(
                            b,
                            gc_mode,
                            elem_s.ty,
                            (
                                plan.stack_blocks.contains_key(&elem_s.id),
                                plan.immediates.contains(&elem_s.id),
                            ),
                        );
                        lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, vt).and_then(
                            |vv| {
                                b.gep_i64(block, payload_p, &[iv], LlvmGepBounds::InBounds)
                                    .and_then(|fp| b.store_typed(block, vv, fp, 8))
                            },
                        )
                    } else {
                        lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, val_w).and_then(
                            |vv| {
                                lookup_coerced_builder_val(b, block, &fctx.vals, blk_s, heap_p)
                                    .and_then(|gp| {
                                        b.gep_i64(block, gp, &[iv], LlvmGepBounds::Unchecked)
                                    })
                                    .and_then(|fp| b.store_typed(block, vv, fp, 8))
                            },
                        )
                    }
                })
            }
            "oml.float_array_get" | "oml.float_array_set" => {
                emit_builder_float_array_op(fctx, block, op_name, operands, results)
            }
            _ => emit_builder_call_and_alu_op(fctx, block, site, op),
        }
    })
}

/// Emits unboxed `oml.float_array_get` and `oml.float_array_set` ops on `b`.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `op_name` - `"oml.float_array_get"` or `"oml.float_array_set"`.
/// * `operands` - Operation operands.
/// * `results` - Operation results.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_float_array_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    op_name: &str,
    operands: &[SsaVal],
    results: &[SsaVal],
) -> OlangResult<()> {
    let b = fctx.b;
    let arr_s = oml_op_at(operands, 0);
    let idx_s = oml_op_at(operands, 1);
    let i64_t = b.i64_type();
    let f64_t = b.f64_type();
    let gc_p = builder_heap_ptr_type(b, fctx.gc_mode);
    if op_name == "oml.float_array_get" {
        let res = oml_op_at(results, 0);
        lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t)
            .and_then(|iv| {
                lookup_coerced_builder_val(b, block, &fctx.vals, arr_s, gc_p)
                    .and_then(|gp| b.gep_f64(block, gp, &[iv], LlvmGepBounds::InBounds))
            })
            .and_then(|ep| b.load_typed(block, ep, f64_t, 8))
            .map(|fv| {
                fctx.vals.insert(res.id, fv);
            })
    } else {
        let elem_s = oml_op_at(operands, 2);
        lookup_coerced_builder_val(b, block, &fctx.vals, idx_s, i64_t).and_then(|iv| {
            lookup_coerced_builder_val(b, block, &fctx.vals, elem_s, f64_t).and_then(|fv| {
                lookup_coerced_builder_val(b, block, &fctx.vals, arr_s, gc_p)
                    .and_then(|gp| b.gep_f64(block, gp, &[iv], LlvmGepBounds::InBounds))
                    .and_then(|ep| b.store_typed(block, fv, ep, 8))
            })
        })
    }
}

/// Emits `oml.direct_call` and floating-point (`contract`) ops on `b`, delegating integer ALU/icmp.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `block` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_call_and_alu_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    block: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let f64_t = b.f64_type();
    match op_name {
        "oml.direct_call" => {
            let callee = match find_attr(attrs, "callee") {
                Some(MlirAttr::SymRef(s)) => s.as_str(),
                _ => "olang_direct_callee",
            };
            let call_res = results.first().copied();
            let call_rt = call_res.map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
            let arg_tys: Vec<melior::ir::Type<'c>> = operands
                .iter()
                .map(|&op_s| builder_llvm_type(b, gc_mode, op_s.ty, (false, false)))
                .collect();
            let callee_cc = resolve_callee_cconv(callee, fctx.fn_cconvs);
            let is_tail = check_tail_position(site.0, site.1, call_res, 0);
            let tail_kind =
                select_builder_tail_kind(fctx, callee, callee_cc, &arg_tys, call_rt, is_tail);
            operands
                .iter()
                .zip(arg_tys.iter())
                .map(|(&op_s, &aty)| lookup_coerced_builder_val(b, block, &fctx.vals, op_s, aty))
                .collect::<OlangResult<Vec<_>>>()
                .and_then(|call_args| {
                    b.call_direct_with_cconv(
                        block, callee, &call_args, call_rt, tail_kind, callee_cc,
                    )
                })
                .and_then(|opt_v| {
                    if let (Some(r0), Some(v)) = (results.first(), opt_v) {
                        let dst_t = builder_llvm_type(
                            b,
                            gc_mode,
                            r0.ty,
                            (false, plan.immediates.contains(&r0.id)),
                        );
                        coerce_builder_val(b, block, v, dst_t).map(|cv| {
                            fctx.vals.insert(r0.id, cv);
                        })
                    } else {
                        Ok(())
                    }
                })
        }
        "llvm.fneg" => {
            let s0 = oml_op_at(operands, 0);
            lookup_coerced_builder_val(b, block, &fctx.vals, s0, f64_t)
                .and_then(|fv| b.fneg(block, fv, FastMathMode::Contract))
                .map(|v| {
                    fctx.vals.insert(res.id, v);
                })
        }
        "llvm.fadd" | "llvm.fsub" | "llvm.fmul" | "llvm.fdiv" => {
            let s0 = oml_op_at(operands, 0);
            let s1 = oml_op_at(operands, 1);
            let (fop, fm) = match op_name {
                "llvm.fadd" => (LlvmFloatBinOp::Add, FastMathMode::Contract),
                "llvm.fsub" => (LlvmFloatBinOp::Sub, FastMathMode::Contract),
                "llvm.fmul" => (LlvmFloatBinOp::Mul, FastMathMode::Contract),
                _ => (LlvmFloatBinOp::Div, FastMathMode::Strict),
            };
            lookup_coerced_builder_val(b, block, &fctx.vals, s0, f64_t)
                .and_then(|lv| {
                    lookup_coerced_builder_val(b, block, &fctx.vals, s1, f64_t)
                        .and_then(|rv| b.float_binop(block, fop, lv, rv, fm))
                })
                .map(|v| {
                    fctx.vals.insert(res.id, v);
                })
        }
        _ => emit_builder_icmp_and_int_binop(b, block, &mut fctx.vals, op),
    }
}

/// Emits `llvm.icmp` and 64-bit integer binary ALU ops on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Mutable [`BuilderValMap`].
/// * `op` - [`GenericOpView`] tuple.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
pub(super) fn emit_builder_icmp_and_int_binop<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    block: &'r melior::ir::Block<'c>,
    vals: &mut BuilderValMap<'c, 'r>,
    op: GenericOpView<'_>,
) -> OlangResult<()> {
    let (op_name, operands, results, attrs) = op;
    let res = oml_op_at(results, 0);
    let i64_t = b.i64_type();
    let s0 = oml_op_at(operands, 0);
    let s1 = oml_op_at(operands, 1);
    if op_name == "llvm.icmp" {
        let pred = match find_attr(attrs, "predicate") {
            Some(MlirAttr::I64(1)) => LlvmIcmpPred::Ne,
            Some(MlirAttr::I64(2)) => LlvmIcmpPred::Slt,
            Some(MlirAttr::I64(3)) => LlvmIcmpPred::Sle,
            Some(MlirAttr::I64(4)) => LlvmIcmpPred::Sgt,
            Some(MlirAttr::I64(5)) => LlvmIcmpPred::Sge,
            Some(MlirAttr::I64(6)) => LlvmIcmpPred::Ult,
            Some(MlirAttr::I64(7)) => LlvmIcmpPred::Ule,
            Some(MlirAttr::I64(8)) => LlvmIcmpPred::Ugt,
            Some(MlirAttr::I64(9)) => LlvmIcmpPred::Uge,
            _ => LlvmIcmpPred::Eq,
        };
        lookup_coerced_builder_val(b, block, vals, s0, i64_t)
            .and_then(|lv| {
                lookup_coerced_builder_val(b, block, vals, s1, i64_t)
                    .and_then(|rv| b.icmp(block, pred, lv, rv))
            })
            .map(|v| {
                vals.insert(res.id, v);
            })
    } else {
        let ibop = match op_name {
            "llvm.sub" => BuilderIntBinOp::Sub,
            "llvm.mul" => BuilderIntBinOp::Mul,
            "llvm.and" => BuilderIntBinOp::And,
            "llvm.or" => BuilderIntBinOp::Or,
            "llvm.xor" => BuilderIntBinOp::Xor,
            "llvm.shl" => BuilderIntBinOp::Shl,
            "llvm.lshr" => BuilderIntBinOp::Lshr,
            "llvm.ashr" => BuilderIntBinOp::Ashr,
            _ => BuilderIntBinOp::Add,
        };
        lookup_coerced_builder_val(b, block, vals, s0, i64_t)
            .and_then(|lv| {
                lookup_coerced_builder_val(b, block, vals, s1, i64_t)
                    .and_then(|rv| b.int_binop(block, ibop, lv, rv))
            })
            .map(|v| {
                vals.insert(res.id, v);
            })
    }
}

/// Coerces branch arguments `args` against `dest_params` on `b`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `block` - Current [`melior::ir::Block`].
/// * `vals` - Active [`BuilderValMap`].
/// * `plan` - Function [`GcLivenessPlan`].
/// * `args` - Forwarded [`SsaVal`] slice.
/// * `dest_params` - Target block formal [`SsaVal`] slice.
///
/// # Returns
/// Coerced branch operand [`melior::ir::Value`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if coercion fails.
pub(super) fn collect_builder_br_args<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    block: &'r melior::ir::Block<'c>,
    vals: &BuilderValMap<'c, 'r>,
    plan: &GcLivenessPlan,
    args: &[SsaVal],
    dest_params: &[SsaVal],
) -> OlangResult<Vec<melior::ir::Value<'c, 'r>>> {
    args.iter()
        .enumerate()
        .map(|(i, &a)| {
            let tp = dest_params.get(i).copied().unwrap_or(a);
            let exp = builder_llvm_type(
                b,
                gc_mode,
                tp.ty,
                (
                    plan.stack_blocks.contains_key(&tp.id),
                    plan.immediates.contains(&tp.id),
                ),
            );
            lookup_coerced_builder_val(b, block, vals, a, exp)
        })
        .collect()
}

/// Mutable per-function state shared across [`emit_builder_block_op`] calls.
pub(super) struct BuilderFnCtx<'a, 'c, 'r> {
    /// Active [`LlvmDialectBuilder`].
    pub(super) b: &'a LlvmDialectBuilder<'c>,
    /// Active [`GcRootLoweringMode`].
    pub(super) gc_mode: GcRootLoweringMode,
    /// Ordered [`melior::ir::BlockRef`] slice of the current function.
    pub(super) block_refs: &'r [melior::ir::BlockRef<'c, 'r>],
    /// Canonicalized source [`FunctionSpec`].
    pub(super) canonical: &'a FunctionSpec,
    /// Calling convention of the enclosing function.
    pub(super) fn_cconv: LlvmCallingConv,
    /// Whether the enclosing function is in `gc_leaf_fns`.
    pub(super) is_leaf: bool,
    /// Lowered formal parameter [`melior::ir::Type`] slice.
    pub(super) param_tys: &'a [melior::ir::Type<'c>],
    /// Optional function return [`melior::ir::Type`].
    pub(super) ret_ty: Option<melior::ir::Type<'c>>,
    /// Intra-module calling-convention table.
    pub(super) fn_cconvs: &'a BTreeMap<String, LlvmCallingConv>,
    /// Intra-module `GcLeaf` symbol set.
    pub(super) gc_leaf_fns: &'a BTreeSet<String>,
    /// Defined SSA value map.
    pub(super) vals: BuilderValMap<'c, 'r>,
    /// Hoisted entry-block stack `alloca` pointer pairs.
    pub(super) stack_ptrs: BuilderStackPtrMap<'c, 'r>,
    /// Function [`GcLivenessPlan`].
    pub(super) plan: &'a GcLivenessPlan,
}

/// Emits a single [`OpKind`] inside `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `op` - [`OpKind`] to emit.
///
/// # Errors
/// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn emit_builder_block_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    op: &OpKind,
) -> OlangResult<()> {
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    match op {
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => emit_builder_generic_op(
            fctx,
            blk_ref,
            site,
            (
                op_name.as_str(),
                operands.as_slice(),
                results.as_slice(),
                attrs.as_slice(),
            ),
        ),
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => emit_builder_func_call_op(fctx, blk_ref, site, (callee.as_str(), args, results)),
        OpKind::CfBr { dest, args } => {
            let d_idx = usize::try_from(dest.raw()).unwrap_or(0);
            let d_params = fctx
                .canonical
                .blocks
                .get(d_idx)
                .map_or(&[][..], |db| db.args.as_slice());
            collect_builder_br_args(b, gc_mode, blk_ref, &fctx.vals, plan, args, d_params).and_then(
                |bargs| {
                    fctx.block_refs
                        .get(d_idx)
                        .map_or(Ok(()), |target_ref| b.br(blk_ref, target_ref, &bargs))
                },
            )
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => emit_builder_cond_br(
            fctx,
            blk_ref,
            *cond,
            (true_dest.raw(), true_args.as_slice()),
            (false_dest.raw(), false_args.as_slice()),
        ),
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => emit_builder_switch(
            fctx,
            blk_ref,
            *flag,
            (default_dest.raw(), default_args.as_slice()),
            cases,
        ),
        OpKind::FuncReturn { operands } => {
            if let (Some(&r0), Some(rt)) = (operands.first(), fctx.ret_ty) {
                lookup_coerced_builder_val(b, blk_ref, &fctx.vals, r0, rt)
                    .and_then(|rv| b.return_val(blk_ref, rv))
            } else {
                b.return_void(blk_ref)
            }
        }
    }
}
