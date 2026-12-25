// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Direct in-memory `LlvmDialectBuilder` CFG terminators, external declarations, and module assembly.

use super::gc_liveness::{GcLivenessPlan, analyze_gc_liveness};
use super::in_memory_ops::{
    BuilderFnCtx, BuilderStackPtrMap, builder_llvm_type, coerce_builder_val,
    collect_builder_br_args, emit_builder_block_op, is_direct_llvm_builder_module,
    lookup_coerced_builder_val, select_builder_tail_kind,
};
use super::text_alloc_and_tags::check_tail_position;
use super::text_fn_driver::convert_oml_to_llvm_text_with_mode;
use super::wasm_shadow_roots::inline_trivial_return_branches;
use super::{
    OmlFnBodyPresence, classify_oml_fn_calling_conv, resolve_callee_cconv, sanitize_frametable_unit,
};
use crate::hloml_passes::find_attr;
use crate::oml_passes::compute_gc_leaf_set;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::LlvmDialectBuilder;
use olang_mlir::PersistentMlirSession;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_mlir::llvm_builder::LlvmColdness;
use olang_mlir::llvm_builder::LlvmFramePointer;
use olang_mlir::llvm_builder::LlvmFuncConfig;
use olang_mlir::llvm_builder::LlvmFuncGcStrategy;
use olang_mlir::llvm_builder::LlvmGepBounds;
use olang_mlir::llvm_builder::LlvmGlobalConfig;
use olang_mlir::llvm_builder::LlvmGlobalMutability;
use olang_mlir::llvm_builder::LlvmLinkage;
use olang_mlir::llvm_builder::LlvmUwTableMode;
use olang_mlir::{MlirBlockLike as _, MlirRegionLike as _};
use olang_types::GcLeafStatus;
use olang_types::compiler::GcRootLoweringMode;
use olang_types::compiler::LlvmCallingConv;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Emits `OpKind::FuncCall` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Mutable [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `site` - `(block_ops, op_idx)` for tail-position detection.
/// * `call` - Tuple `(callee, args, results)`.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn emit_builder_func_call_op<'c, 'r>(
    fctx: &mut BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    site: (&[OpKind], usize),
    call: (&str, &[SsaVal], &[SsaVal]),
) -> OlangResult<()> {
    let (callee, args, results) = call;
    let b = fctx.b;
    let gc_mode = fctx.gc_mode;
    let plan = fctx.plan;
    let call_res = results.first().copied();
    let call_rt = call_res.map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
    let arg_tys: Vec<melior::ir::Type<'c>> = args
        .iter()
        .map(|&a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
        .collect();
    let callee_cc = resolve_callee_cconv(callee, fctx.fn_cconvs);
    let is_tail = check_tail_position(site.0, site.1, call_res, 0);
    let tail_kind = select_builder_tail_kind(fctx, callee, callee_cc, &arg_tys, call_rt, is_tail);
    args.iter()
        .zip(arg_tys.iter())
        .map(|(&a, &aty)| lookup_coerced_builder_val(b, blk_ref, &fctx.vals, a, aty))
        .collect::<OlangResult<Vec<_>>>()
        .and_then(|cargs| {
            b.call_direct_with_cconv(blk_ref, callee, &cargs, call_rt, tail_kind, callee_cc)
        })
        .and_then(|opt_v| {
            if let (Some(r0), Some(v)) = (results.first(), opt_v) {
                let pref =
                    builder_llvm_type(b, gc_mode, r0.ty, (false, plan.immediates.contains(&r0.id)));
                coerce_builder_val(b, blk_ref, v, pref).map(|cv| {
                    fctx.vals.insert(r0.id, cv);
                })
            } else {
                Ok(())
            }
        })
}

/// Emits `OpKind::CfCondBr` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Shared [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `cond` - `i1` condition [`SsaVal`].
/// * `true_edge` - `(true_dest_raw, true_args)`.
/// * `false_edge` - `(false_dest_raw, false_args)`.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn emit_builder_cond_br<'c, 'r>(
    fctx: &BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    cond: SsaVal,
    true_edge: (u32, &[SsaVal]),
    false_edge: (u32, &[SsaVal]),
) -> OlangResult<()> {
    let b = fctx.b;
    let plan = fctx.plan;
    let t_idx = usize::try_from(true_edge.0).unwrap_or(0);
    let f_idx = usize::try_from(false_edge.0).unwrap_or(0);
    let t_params = fctx
        .canonical
        .blocks
        .get(t_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    let f_params = fctx
        .canonical
        .blocks
        .get(f_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    collect_builder_br_args(
        b,
        fctx.gc_mode,
        blk_ref,
        &fctx.vals,
        plan,
        true_edge.1,
        t_params,
    )
    .and_then(|targs| {
        collect_builder_br_args(
            b,
            fctx.gc_mode,
            blk_ref,
            &fctx.vals,
            plan,
            false_edge.1,
            f_params,
        )
        .and_then(|fargs| {
            fctx.block_refs
                .get(t_idx)
                .zip(fctx.block_refs.get(f_idx))
                .map_or(Ok(()), |(t_ref, f_ref)| {
                    lookup_coerced_builder_val(b, blk_ref, &fctx.vals, cond, b.i1_type()).and_then(
                        |cv| b.cond_br(blk_ref, cv, (t_ref, f_ref), (&targs, &fargs), None),
                    )
                })
        })
    })
}

/// Emits `OpKind::CfSwitch` on `blk_ref` during direct [`LlvmDialectBuilder`] lowering.
///
/// # Arguments
/// * `fctx` - Shared [`BuilderFnCtx`].
/// * `blk_ref` - Current [`melior::ir::Block`].
/// * `flag` - Integer selector [`SsaVal`].
/// * `default_edge` - `(default_dest_raw, default_args)`.
/// * `cases` - Slice of `(case_val, case_dest, case_args)` jump-table arms.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn emit_builder_switch<'c, 'r>(
    fctx: &BuilderFnCtx<'_, 'c, 'r>,
    blk_ref: &'r melior::ir::Block<'c>,
    flag: SsaVal,
    default_edge: (u32, &[SsaVal]),
    cases: &[(i64, olang_mlir::builder::BlockId, Vec<SsaVal>)],
) -> OlangResult<()> {
    let b = fctx.b;
    let plan = fctx.plan;
    let d_idx = usize::try_from(default_edge.0).unwrap_or(0);
    let d_params = fctx
        .canonical
        .blocks
        .get(d_idx)
        .map_or(&[][..], |db| db.args.as_slice());
    let d_res = collect_builder_br_args(
        b,
        fctx.gc_mode,
        blk_ref,
        &fctx.vals,
        plan,
        default_edge.1,
        d_params,
    );
    let d_args = d_res?;
    fctx.block_refs.get(d_idx).map_or(Ok(()), |d_ref| {
        let mut built_case_args: Vec<(
            i64,
            &melior::ir::Block<'c>,
            Vec<melior::ir::Value<'c, 'r>>,
        )> = Vec::with_capacity(cases.len());
        for (cv, c_dest, c_args) in cases {
            let c_idx = usize::try_from(c_dest.raw()).unwrap_or(0);
            let c_params = fctx
                .canonical
                .blocks
                .get(c_idx)
                .map_or(&[][..], |cb| cb.args.as_slice());
            let ca_res = collect_builder_br_args(
                b,
                fctx.gc_mode,
                blk_ref,
                &fctx.vals,
                plan,
                c_args,
                c_params,
            );
            let ca = ca_res?;
            let _ = fctx
                .block_refs
                .get(c_idx)
                .map(|c_ref| built_case_args.push((*cv, c_ref, ca)));
        }
        let fv = lookup_coerced_builder_val(b, blk_ref, &fctx.vals, flag, b.i64_type())?;
        let case_refs: Vec<(i64, &melior::ir::Block<'c>, &[melior::ir::Value<'c, 'r>])> =
            built_case_args
                .iter()
                .map(|(cv, c_ref, ca)| (*cv, *c_ref, ca.as_slice()))
                .collect();
        b.switch(blk_ref, fv, (d_ref, &d_args), &case_refs)
    })
}

/// Declares external callees referenced across `module` on `b` prior to defining function bodies.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `defined_syms` - Intra-module defined symbol set.
/// * `fn_cconvs` - Intra-module calling-convention table.
/// * `declared_externs` - Mutable set of already-declared external symbols.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if external declaration fails.
pub(super) fn declare_builder_extern_callees<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    module: &MlirModuleSpec,
    defined_syms: &BTreeSet<String>,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
    declared_externs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    module.functions.iter().try_for_each(|f| {
        f.blocks.iter().try_for_each(|blk| {
            blk.ops.iter().try_for_each(|op| match op {
                OpKind::FuncCall {
                    callee,
                    args,
                    results,
                } if !defined_syms.contains(callee) && declared_externs.insert(callee.clone()) => {
                    let ptys: Vec<melior::ir::Type<'c>> = args
                        .iter()
                        .map(|a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
                        .collect();
                    let rty = results
                        .first()
                        .map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
                    b.declare_external_func_with_cconv(
                        callee,
                        &ptys,
                        rty,
                        GcLeafStatus::MayTriggerGc,
                        resolve_callee_cconv(callee, fn_cconvs),
                    )
                }
                OpKind::Generic {
                    op_name,
                    operands,
                    results,
                    attrs,
                } if op_name == "oml.direct_call" => {
                    let callee = match find_attr(attrs, "callee") {
                        Some(MlirAttr::SymRef(s)) => s.as_str(),
                        _ => "olang_direct_callee",
                    };
                    if !defined_syms.contains(callee) && declared_externs.insert(callee.to_owned())
                    {
                        let ptys: Vec<melior::ir::Type<'c>> = operands
                            .iter()
                            .map(|a| builder_llvm_type(b, gc_mode, a.ty, (false, false)))
                            .collect();
                        let rty = results
                            .first()
                            .map(|r| builder_llvm_type(b, gc_mode, r.ty, (false, false)));
                        b.declare_external_func_with_cconv(
                            callee,
                            &ptys,
                            rty,
                            GcLeafStatus::MayTriggerGc,
                            resolve_callee_cconv(callee, fn_cconvs),
                        )
                    } else {
                        Ok(())
                    }
                }
                OpKind::FuncCall { .. }
                | OpKind::Generic { .. }
                | OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => Ok(()),
            })
        })
    })
}

/// Signature and module-level tables forwarded into [`populate_builder_function_blocks`].
pub(super) type BuilderFnSigCtx<'a, 'c> = (
    GcRootLoweringMode,
    LlvmCallingConv,
    bool,
    &'a [melior::ir::Type<'c>],
    Option<melior::ir::Type<'c>>,
    &'a BTreeMap<String, LlvmCallingConv>,
    &'a BTreeSet<String>,
);

/// Populates all basic blocks of `canonical` inside `block_refs` using [`BuilderFnCtx`].
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `canonical` - Canonicalized [`FunctionSpec`].
/// * `sig_ctx` - [`BuilderFnSigCtx`] tuple `(gc_mode, fn_cconv, is_leaf, param_tys, ret_ty, fn_cconvs, gc_leaf_fns)`.
/// * `plan` - Function [`GcLivenessPlan`].
/// * `block_refs` - Appended [`melior::ir::BlockRef`] slice.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if instruction emission fails.
pub(super) fn populate_builder_function_blocks<'c, 'r>(
    b: &LlvmDialectBuilder<'c>,
    canonical: &FunctionSpec,
    sig_ctx: BuilderFnSigCtx<'_, 'c>,
    plan: &GcLivenessPlan,
    block_refs: &'r [melior::ir::BlockRef<'c, 'r>],
) -> OlangResult<()> {
    let (gc_mode, fn_cconv, is_leaf, param_tys, ret_ty, fn_cconvs, gc_leaf_fns) = sig_ctx;
    let mut stack_ptrs: BuilderStackPtrMap<'c, 'r> = BTreeMap::new();
    let init_allocas = block_refs.first().map_or(Ok(()), |entry_ref| {
        plan.stack_blocks
            .iter()
            .try_for_each(|(&res_id, &(wo_opt, _))| {
                let words = wo_opt.map_or(257_i64, |wo| wo.max(0).saturating_add(1));
                b.const_i64(entry_ref, words)
                    .and_then(|cnt| b.alloca_array(entry_ref, b.i64_type(), cnt, 8))
                    .and_then(|base_p| {
                        b.const_i64(entry_ref, 1).and_then(|c1| {
                            b.gep_i64(entry_ref, base_p, &[c1], LlvmGepBounds::InBounds)
                                .map(|pay_p| {
                                    stack_ptrs.insert(res_id, (base_p, pay_p));
                                })
                        })
                    })
            })
    });
    init_allocas.and_then(|()| {
        let mut fctx = BuilderFnCtx {
            b,
            gc_mode,
            block_refs,
            canonical,
            fn_cconv,
            is_leaf,
            param_tys,
            ret_ty,
            fn_cconvs,
            gc_leaf_fns,
            vals: BTreeMap::new(),
            stack_ptrs,
            plan,
        };
        canonical
            .blocks
            .iter()
            .zip(block_refs.iter())
            .try_for_each(|(src_blk, blk_ref)| {
                let blk: &'r melior::ir::Block<'c> = blk_ref;
                src_blk
                    .args
                    .iter()
                    .enumerate()
                    .try_for_each(|(a_idx, &ba)| {
                        blk.argument(a_idx).ok().map_or(Ok(()), |arg_v| {
                            let raw_v: melior::ir::Value<'c, '_> = arg_v.into();
                            let pref_t = builder_llvm_type(
                                b,
                                gc_mode,
                                ba.ty,
                                (
                                    fctx.plan.stack_blocks.contains_key(&ba.id),
                                    fctx.plan.immediates.contains(&ba.id),
                                ),
                            );
                            coerce_builder_val(b, blk, raw_v, pref_t).map(|cv| {
                                fctx.vals.insert(ba.id, cv);
                            })
                        })
                    })
                    .and_then(|()| {
                        src_blk.ops.iter().enumerate().try_for_each(|(op_idx, op)| {
                            emit_builder_block_op(
                                &mut fctx,
                                blk,
                                (src_blk.ops.as_slice(), op_idx),
                                op,
                            )
                        })
                    })
            })
    })
}

/// Constructs an [`LlvmFuncConfig`] for [`emit_builder_function`] under `gc_mode`.
///
/// # Arguments
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `visibility` - Function [`SymbolVisibility`].
/// * `fn_cconv` - Function [`LlvmCallingConv`].
/// * `is_leaf` - Whether the function is proven `GcLeaf`.
///
/// # Returns
/// Configured [`LlvmFuncConfig`].
pub(super) const fn build_llvm_func_config_for_mode(
    gc_mode: GcRootLoweringMode,
    visibility: SymbolVisibility,
    fn_cconv: LlvmCallingConv,
    is_leaf: bool,
) -> LlvmFuncConfig {
    let (uwtable, gc_strategy, gc_leaf) = match gc_mode {
        GcRootLoweringMode::StatepointStackmaps => (
            LlvmUwTableMode::SyncUwTable,
            LlvmFuncGcStrategy::StatepointExample,
            if is_leaf {
                GcLeafStatus::GcLeaf
            } else {
                GcLeafStatus::MayTriggerGc
            },
        ),
        GcRootLoweringMode::ShadowStackFallback | GcRootLoweringMode::WasmLinearShadowStack => (
            LlvmUwTableMode::None,
            LlvmFuncGcStrategy::None,
            GcLeafStatus::MayTriggerGc,
        ),
    };
    LlvmFuncConfig {
        linkage: match visibility {
            SymbolVisibility::Public => LlvmLinkage::External,
            SymbolVisibility::Private => LlvmLinkage::Internal,
        },
        call_conv: fn_cconv,
        uwtable,
        gc_strategy,
        gc_leaf,
        coldness: LlvmColdness::Default,
        frame_pointer: LlvmFramePointer::None,
    }
}

/// Defines or declares a single `oml` [`FunctionSpec`] on `b` under `gc_mode`.
///
/// # Arguments
/// * `b` - Active [`LlvmDialectBuilder`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `f` - Source [`FunctionSpec`].
/// * `fn_cconvs` - Intra-module calling-convention table.
/// * `gc_leaf_fns` - Intra-module `GcLeaf` symbol set.
/// * `declared_externs` - Mutable set of already-declared external symbols.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if function emission fails.
pub(super) fn emit_builder_function<'c>(
    b: &LlvmDialectBuilder<'c>,
    gc_mode: GcRootLoweringMode,
    f: &FunctionSpec,
    fn_cconvs: &BTreeMap<String, LlvmCallingConv>,
    gc_leaf_fns: &BTreeSet<String>,
    declared_externs: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let loc = melior::ir::Location::unknown(b.context());
    let param_tys: Vec<melior::ir::Type<'c>> = f
        .arg_types
        .iter()
        .map(|&t| builder_llvm_type(b, gc_mode, t, (false, false)))
        .collect();
    let ret_ty = f
        .ret_types
        .first()
        .map(|&t| builder_llvm_type(b, gc_mode, t, (false, false)));
    let fn_cconv = resolve_callee_cconv(&f.sym_name, fn_cconvs);
    if f.blocks.is_empty() {
        return if declared_externs.insert(f.sym_name.clone()) {
            b.declare_external_func_with_cconv(
                &f.sym_name,
                &param_tys,
                ret_ty,
                GcLeafStatus::MayTriggerGc,
                fn_cconv,
            )
        } else {
            Ok(())
        };
    }
    let canonical = inline_trivial_return_branches(f);
    let plan = analyze_gc_liveness(&canonical, gc_mode, gc_leaf_fns);
    let is_leaf = gc_leaf_fns.contains(&canonical.sym_name);
    let cfg = build_llvm_func_config_for_mode(gc_mode, canonical.visibility, fn_cconv, is_leaf);
    let region = melior::ir::Region::new();
    let block_refs: Vec<melior::ir::BlockRef<'c, '_>> = canonical
        .blocks
        .iter()
        .enumerate()
        .map(|(b_idx, src_blk)| {
            let arg_pairs: Vec<(melior::ir::Type<'c>, melior::ir::Location<'c>)> = if b_idx == 0 {
                param_tys.iter().map(|&pt| (pt, loc)).collect()
            } else {
                src_blk
                    .args
                    .iter()
                    .map(|&ba| {
                        (
                            builder_llvm_type(
                                b,
                                gc_mode,
                                ba.ty,
                                (
                                    plan.stack_blocks.contains_key(&ba.id),
                                    plan.immediates.contains(&ba.id),
                                ),
                            ),
                            loc,
                        )
                    })
                    .collect()
            };
            region.append_block(melior::ir::Block::new(&arg_pairs))
        })
        .collect();

    populate_builder_function_blocks(
        b,
        &canonical,
        (
            gc_mode,
            fn_cconv,
            is_leaf,
            &param_tys,
            ret_ty,
            fn_cconvs,
            gc_leaf_fns,
        ),
        &plan,
        &block_refs,
    )
    .and_then(|()| b.define_func(&canonical.sym_name, &param_tys, ret_ty, cfg, region))
}

/// Builds a pure-builder-eligible `oml` [`MlirModuleSpec`] directly into `b` without string formatting.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier for `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Active [`GcRootLoweringMode`].
/// * `b` - Owned [`LlvmDialectBuilder`] bound to a [`PersistentMlirSession`].
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] on operation construction or verification failure.
pub(super) fn build_direct_llvm_module<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    b: LlvmDialectBuilder<'c>,
) -> OlangResult<melior::ir::Module<'c>> {
    let gc_leaf_fns = compute_gc_leaf_set(module);
    let sanitized = sanitize_frametable_unit(unit_name);
    let ft_sym = format!("olang_frametable_{sanitized}");
    let defined_syms: BTreeSet<String> = module
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .map(|f| f.sym_name.clone())
        .collect();
    let fn_cconvs: BTreeMap<String, LlvmCallingConv> = module
        .functions
        .iter()
        .map(|f| {
            (
                f.sym_name.clone(),
                classify_oml_fn_calling_conv(
                    &f.sym_name,
                    f.visibility,
                    OmlFnBodyPresence::from_bool(!f.blocks.is_empty()),
                ),
            )
        })
        .collect();
    let mut declared_externs: BTreeSet<String> = BTreeSet::new();

    let emit_ft = if gc_mode == GcRootLoweringMode::WasmLinearShadowStack {
        Ok(())
    } else {
        b.emit_global_i64_array(
            &ft_sym,
            &[0],
            LlvmGlobalConfig {
                linkage: LlvmLinkage::External,
                mutability: LlvmGlobalMutability::Constant,
                alignment: 8,
            },
        )
    };
    emit_ft
        .and_then(|()| {
            declare_builder_extern_callees(
                &b,
                gc_mode,
                module,
                &defined_syms,
                &fn_cconvs,
                &mut declared_externs,
            )
        })
        .and_then(|()| {
            module.functions.iter().try_for_each(|f| {
                emit_builder_function(
                    &b,
                    gc_mode,
                    f,
                    &fn_cconvs,
                    &gc_leaf_fns,
                    &mut declared_externs,
                )
            })
        })
        .and_then(|()| b.finish_verified_module())
}

/// Lowers an `oml` [`MlirModuleSpec`] into an in-memory verified `melior::ir::Module<'c>`.
///
/// Uses `builder` directly on builder-eligible units and constructs in-context verified modules
/// on general units without loading IRDL.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `session` - Shared [`PersistentMlirSession`] owning the persistent MLIR 23 context.
/// * `builder` - Fresh [`LlvmDialectBuilder`] created from `session`.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] bound to `session.context()`.
///
/// # Errors
/// Returns [`OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn convert_oml_to_llvm_with_builder<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    session: &'c PersistentMlirSession,
    builder: LlvmDialectBuilder<'c>,
) -> OlangResult<melior::ir::Module<'c>> {
    if is_direct_llvm_builder_module(module, gc_mode) {
        return build_direct_llvm_module(unit_name, module, gc_mode, builder);
    }
    let (llvm_text, _sites) = convert_oml_to_llvm_text_with_mode(unit_name, module, gc_mode);
    parse_in_memory_llvm_text(unit_name, &llvm_text, session)
}

/// Parses and verifies pure `llvm`-dialect text directly inside `session.context()` without loading IRDL.
///
/// # Arguments
/// * `unit_name` - Diagnostic artifact label.
/// * `llvm_text` - Pure `llvm`-dialect MLIR module source.
/// * `session` - Active [`PersistentMlirSession`].
///
/// # Returns
/// Verified [`melior::ir::Module`] bound to `session.context()`.
///
/// # Errors
/// Returns [`OlangError::MlirVerification`] if parsing or verification fails.
pub fn parse_in_memory_llvm_text<'c>(
    unit_name: &str,
    llvm_text: &str,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    melior::ir::Module::parse(session.context(), llvm_text).ok_or_else(|| {
        OlangError::MlirVerification {
            artifact: unit_name.to_owned(),
            diagnostic: String::from("in-session LLVM dialect parser or verifier rejected module"),
        }
    })
}

/// Lowers an `oml` [`MlirModuleSpec`] directly into an in-memory verified `melior::ir::Module<'c>`
/// bound to `session` without textual MLIR serialization round-trips between lowering and codegen.
///
/// # Arguments
/// * `unit_name` - Compilation unit identifier used to name `@olang_frametable_<unit>`.
/// * `module` - Input `oml` [`MlirModuleSpec`].
/// * `gc_mode` - Selected [`GcRootLoweringMode`].
/// * `session` - Shared [`PersistentMlirSession`] owning the persistent MLIR 23 context.
///
/// # Returns
/// Verified in-memory [`melior::ir::Module`] ready for direct LLVM IR translation.
///
/// # Errors
/// Returns [`OlangError`] if MLIR `llvm` dialect construction or verification fails.
pub fn convert_oml_to_llvm_in_memory<'c>(
    unit_name: &str,
    module: &MlirModuleSpec,
    gc_mode: GcRootLoweringMode,
    session: &'c PersistentMlirSession,
) -> OlangResult<melior::ir::Module<'c>> {
    session.new_llvm_builder().and_then(|builder| {
        convert_oml_to_llvm_with_builder(unit_name, module, gc_mode, session, builder)
    })
}
