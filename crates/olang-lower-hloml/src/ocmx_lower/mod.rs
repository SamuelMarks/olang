// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-module `.ocmx` direct-entry synthesis, zero-capture function tracking, and `hloml` call-site inlining.
//!
//! Tracks 0-capture functions ([`ZeroCapFn`]) so intra-unit callers emit direct `func.call`s without
//! capturing earlier top-level functions as closure environment values, exports public uncurried
//! `@<Unit>__<fn>` entrypoints alongside [`OcmxExportSymbol`] descriptors, and lowers saturated
//! cross-module calls to `hloml.direct_call` or inline `<= 24`-op `hloml` bodies at `-O2`/`-O3`.

/// Public `.ocmx` direct/unboxed export planner and cross-module direct-call, functor, & snippet inlining.
mod export_and_import;

use crate::LowerCtx;
use crate::sanitize_symbol;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxScalarAbi;
use olang_codegen::classify_hloml_fn_purity;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_sema::TypedModule;
use olang_sema::types::DynamicSlot;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::export_and_import::{OcmxExportPlanner, materialize_planned_ocmx_export};
pub use self::export_and_import::{
    inline_ocmx_snippet_at_call, try_lower_cross_module_functor_apply,
    try_lower_cross_module_ocmx_call, try_lower_unit_ocmx_call,
};

/// Direct-entry `.ocmx` export and intra-unit direct-call eligibility for lifted functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectEntryEligibility {
    /// Zero or more leading `?opt` slots followed by positional parameters (`len >= 1`).
    Eligible,
    /// Contains `~lbl` parameters or non-leading `?opt` slots requiring general commutation.
    Ineligible,
}

/// Metadata for a lifted 0-capture function eligible for direct intra-unit calls and `.ocmx` export.
#[derive(Clone, Debug)]
pub struct ZeroCapFn {
    /// Lifted `func.func` symbol name without leading `'@'`.
    pub sym: String,
    /// Ordered leading `?opt` parameter label names preceding positional parameters.
    pub leading_opt_labels: Vec<String>,
    /// Concrete semantic `hloml` parameter types (`!hloml.float`, `!hloml.int64`, etc.).
    pub semantic_param_tys: Vec<MlirType>,
    /// Ordered runtime parameter [`MlirType`]s (`len >= 1`).
    pub param_tys: Vec<MlirType>,
    /// Lifted function return [`MlirType`].
    pub ret_ty: MlirType,
    /// Direct-entry `.ocmx` and intra-unit `func.call` eligibility.
    pub eligibility: DirectEntryEligibility,
    /// Closure `SsaVal.id` in the defining scope (`None` inside nested functions where `val_env` was reset).
    pub defining_ssa_id: Option<u32>,
    /// Optional synthesized unboxed scalar worker `(worker_sym, worker_arg_tys)`.
    pub unboxed_worker: Option<(String, Vec<MlirType>)>,
}

/// Metadata for a top-level exported function with `>= 1` module-state captures (`Hashtbl.create`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopLevelCapExportFn {
    /// Total runtime parameter arity (leading `?opt` slots plus positional parameters).
    pub arity: usize,
    /// Closure `SsaVal.id` bound at module top level (guards against lexical shadowing).
    pub defining_ssa_id: Option<u32>,
}

/// Resolves `name` to an active, unshadowed [`ZeroCapFn`] in `ctx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `name` - Unqualified value identifier.
///
/// # Returns
/// `Some(&ZeroCapFn)` iff `name` refers to an unshadowed 0-capture function.
#[must_use]
pub fn resolve_zero_cap_fn<'a>(ctx: &'a LowerCtx<'_>, name: &str) -> Option<&'a ZeroCapFn> {
    let z = ctx.zero_cap_fns.get(name)?;
    let is_active = z.defining_ssa_id.map_or_else(
        || !ctx.val_env.contains_key(name),
        |def_id| ctx.val_env.get(name).is_some_and(|v| v.id == def_id),
    );
    is_active.then_some(z)
}

/// Resolves `name` to an unshadowed top-level [`TopLevelCapExportFn`] in `ctx`.
///
/// # Arguments
/// * `ctx` - Completed top-level [`LowerCtx`].
/// * `name` - Exported top-level value identifier.
///
/// # Returns
/// `Some(TopLevelCapExportFn)` when `name` still binds the original top-level closure.
#[must_use]
fn resolve_top_level_cap_export_fn(ctx: &LowerCtx<'_>, name: &str) -> Option<TopLevelCapExportFn> {
    let entry = *ctx.top_level_cap_exports.get(name)?;
    let def_id = entry.defining_ssa_id?;
    ctx.val_env
        .get(name)
        .is_some_and(|v| v.id == def_id)
        .then_some(entry)
}

/// Synthesizes a `%self_cl`-free direct [`FunctionSpec`] from a non-escaping 0-capture `let rec`.
///
/// Requires `SsaVal { id: 0 }` (`%self_cl`) to appear exclusively as `args[0]` of self `OpKind::FuncCall`s.
///
/// # Arguments
/// * `rec_spec` - Lifted `let rec` member [`FunctionSpec`] (`[%self_cl, %p0, ...] -> %ret`).
/// * `direct_sym` - Fresh symbol name for the synthesized `%self_cl`-free helper.
///
/// # Returns
/// `Some(FunctionSpec)` when `%self_cl` does not escape, else `None`.
#[must_use]
pub fn try_synthesize_direct_rec_fn(
    rec_spec: &FunctionSpec,
    direct_sym: &str,
) -> Option<FunctionSpec> {
    let param_tys = rec_spec.arg_types.get(1..).filter(|s| !s.is_empty())?;
    for blk in &rec_spec.blocks {
        for op in &blk.ops {
            if op_uses_self_closure_illegally(&rec_spec.sym_name, op) {
                return None;
            }
        }
    }

    let mut cloned = rec_spec.clone();
    direct_sym.clone_into(&mut cloned.sym_name);
    cloned.visibility = SymbolVisibility::Private;
    cloned.arg_types = param_tys.to_vec();
    if let Some(entry_blk) = cloned.blocks.first_mut() {
        entry_blk.args = entry_blk.args.get(1..).unwrap_or(&[]).to_vec();
    }
    for blk in &mut cloned.blocks {
        for op in &mut blk.ops {
            if let OpKind::FuncCall { callee, args, .. } = op
                && callee == &rec_spec.sym_name
            {
                direct_sym.clone_into(callee);
                *args = args.get(1..).unwrap_or(&[]).to_vec();
            }
        }
    }
    propagate_registered_fn_lines(&rec_spec.sym_name, direct_sym);
    Some(cloned)
}

/// Copies any registered `.ml` source-line attribution from `src_sym` to synthesized wrapper `dst_sym`.
///
/// # Arguments
/// * `src_sym` - Source lifted function symbol name.
/// * `dst_sym` - Synthesized direct-entry or public export function symbol name.
fn propagate_registered_fn_lines(src_sym: &str, dst_sym: &str) {
    if let Some(fmap) = olang_codegen::lookup_lowered_function_lines(src_sym) {
        olang_codegen::register_lowered_function_lines(dst_sym.to_owned(), fmap);
    }
}

/// Checks whether `op` references `SsaVal { id: 0 }` (`%self_cl`) anywhere other than `args[0]`
/// of a self `OpKind::FuncCall` to `self_sym`.
///
/// # Arguments
/// * `self_sym` - Enclosing recursive function symbol name.
/// * `op` - Inspected [`OpKind`].
///
/// # Returns
/// `true` if `%self_cl` escapes or is used as a value.
fn op_uses_self_closure_illegally(self_sym: &str, op: &OpKind) -> bool {
    match op {
        OpKind::FuncCall { callee, args, .. } => {
            if callee == self_sym {
                let first_ok = args.first().is_some_and(|v| v.id == 0);
                let rest_uses_zero = args.get(1..).unwrap_or(&[]).iter().any(|v| v.id == 0);
                !first_ok || rest_uses_zero
            } else {
                args.iter().any(|v| v.id == 0)
            }
        }
        OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
            operands.iter().any(|v| v.id == 0)
        }
        OpKind::CfBr { args, .. } => args.iter().any(|v| v.id == 0),
        OpKind::CfCondBr {
            cond,
            true_args,
            false_args,
            ..
        } => {
            cond.id == 0
                || true_args.iter().any(|v| v.id == 0)
                || false_args.iter().any(|v| v.id == 0)
        }
        OpKind::CfSwitch {
            flag,
            default_args,
            cases,
            ..
        } => {
            flag.id == 0
                || default_args.iter().any(|v| v.id == 0)
                || cases
                    .iter()
                    .any(|(_, _, c_args)| c_args.iter().any(|v| v.id == 0))
        }
    }
}

/// Payload for [`PlannedDirectKind::ZeroCapture`].
struct PlannedZeroCaptureSpec {
    /// Boxed 0-capture [`FunctionSpec`].
    boxed_spec: FunctionSpec,
    /// Optional pre-built private unboxed worker [`FunctionSpec`] (`@<sym>$unboxed`).
    unboxed_source_spec: Option<FunctionSpec>,
    /// Concrete semantic `hloml` parameter types.
    sem_param_tys: Vec<MlirType>,
    /// Concrete semantic `hloml` return type.
    sem_ret_ty: MlirType,
    /// Whether this export represents a module functor (`!hloml.module -> !hloml.module`).
    is_functor: bool,
}

/// Synthesis strategy for a planned public `@<Unit>__<fn>` `.ocmx` direct entrypoint.
enum PlannedDirectKind {
    /// Clones a 0-capture lifted [`FunctionSpec`] with its concrete semantic parameter types and return type.
    ZeroCapture(Box<PlannedZeroCaptureSpec>),
    /// Dispatches through the initialized `@olang_global_<Unit>_<fn>` top-level closure slot.
    GlobalSlotClosure(String),
}

/// Synthesizes an unboxed scalar worker `@<worker_sym>` and thin boxed wrapper `@<orig_sym>`.
///
/// Triggered whenever `sem_param_tys` or `orig_spec.ret_types` contains heap-allocated scalar types
/// (`!hloml.float`, `!hloml.int32`, `!hloml.int64`, `!hloml.nativeint`).
///
/// # Arguments
/// * `orig_spec` - Source 0-capture `hloml` [`FunctionSpec`].
/// * `worker_sym` - Target unboxed worker symbol name (`<sym>$unboxed`).
/// * `sem_param_tys` - Concrete semantic `hloml` parameter types parallel to `orig_spec.arg_types`.
/// * `visibility` - [`SymbolVisibility`] for `worker_spec`.
///
/// # Returns
/// `Some((worker_spec, thin_boxed_wrapper_spec))` when at least one slot is an unboxed scalar, else `None`.
#[must_use]
pub fn try_build_unboxed_worker_spec(
    orig_spec: &FunctionSpec,
    worker_sym: &str,
    sem_param_tys: &[MlirType],
    visibility: SymbolVisibility,
) -> Option<(FunctionSpec, FunctionSpec)> {
    if orig_spec.blocks.is_empty()
        || orig_spec.arg_types.is_empty()
        || orig_spec.arg_types.len() != sem_param_tys.len()
    {
        return None;
    }
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let orig_ret_ty = orig_spec.ret_types.first().copied().unwrap_or(val_ty);
    let param_abis: Vec<OcmxScalarAbi> = sem_param_tys
        .iter()
        .map(|&t| OcmxScalarAbi::from_hloml_type(t))
        .collect();
    let ret_abi = OcmxScalarAbi::from_hloml_type(orig_ret_ty);
    if !param_abis.iter().any(|a| a.is_unboxed_scalar()) && !ret_abi.is_unboxed_scalar() {
        return None;
    }

    let worker_arg_tys: Vec<MlirType> = orig_spec
        .arg_types
        .iter()
        .zip(param_abis.iter())
        .map(|(&orig_t, &abi)| {
            if abi.is_unboxed_scalar() {
                abi.to_hloml_type()
            } else {
                orig_t
            }
        })
        .collect();
    let worker_ret_ty = if ret_abi.is_unboxed_scalar() {
        ret_abi.to_hloml_type()
    } else {
        orig_ret_ty
    };

    let mut worker = orig_spec.clone();
    worker_sym.clone_into(&mut worker.sym_name);
    worker.visibility = visibility;
    worker.arg_types.clone_from(&worker_arg_tys);
    worker.ret_types = vec![worker_ret_ty];

    let mut next_ssa = worker.num_ssa_vals;
    let mut entry_box_map: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for entry_blk in worker.blocks.iter_mut().take(1) {
        let mut prefix_boxes = Vec::new();
        for (arg_slot, &w_ty) in entry_blk.args.iter_mut().zip(worker_arg_tys.iter()) {
            if arg_slot.ty != w_ty {
                let old_val = *arg_slot;
                let fresh_scalar = SsaVal {
                    id: next_ssa,
                    ty: w_ty,
                };
                next_ssa = next_ssa.saturating_add(1);
                *arg_slot = fresh_scalar;
                entry_box_map.insert(old_val.id, fresh_scalar);
                prefix_boxes.push(OpKind::Generic {
                    op_name: String::from("hloml.box_val"),
                    operands: vec![fresh_scalar],
                    results: vec![old_val],
                    attrs: Vec::new(),
                });
            }
        }
        if !prefix_boxes.is_empty() {
            prefix_boxes.append(&mut entry_blk.ops);
            entry_blk.ops = prefix_boxes;
        }
    }

    rewrite_worker_self_calls_and_boxes(
        &mut worker,
        &orig_spec.sym_name,
        worker_sym,
        &worker_arg_tys,
        worker_ret_ty,
        &entry_box_map,
        &mut next_ssa,
    );
    worker.num_ssa_vals = next_ssa;
    propagate_registered_fn_lines(&orig_spec.sym_name, worker_sym);

    let mut wrap_fb = FunctionBuilder::new(
        &orig_spec.sym_name,
        orig_spec.visibility,
        &orig_spec.arg_types,
        &[orig_ret_ty],
    );
    let wrap_entry = wrap_fb.entry_args().to_vec();
    let mut call_args = Vec::with_capacity(wrap_entry.len());
    for (&ea, &w_ty) in wrap_entry.iter().zip(worker_arg_tys.iter()) {
        call_args.push(wrap_fb.hloml().coerce_to(ea, w_ty));
    }
    let w_out = wrap_fb.func_call(worker_sym, &call_args, worker_ret_ty);
    let ret_out = wrap_fb.hloml().coerce_to(w_out, orig_ret_ty);
    wrap_fb.func_return(&[ret_out]);
    Some((worker, wrap_fb.finish()))
}

/// Cancels `hloml.box_val` / `hloml.unbox_val` roundtrips and rewrites self-recursive `FuncCall`s inside `worker`.
///
/// # Arguments
/// * `worker` - Mutable unboxed worker [`FunctionSpec`].
/// * `orig_sym` - Original boxed symbol name.
/// * `worker_sym` - Unboxed worker symbol name (`<orig_sym>$unboxed`).
/// * `worker_arg_tys` - Concrete worker parameter types.
/// * `worker_ret_ty` - Concrete worker return type.
/// * `entry_box_map` - Map `boxed_entry_id -> unboxed_entry_ssa`.
/// * `next_ssa` - Mutable fresh SSA ID counter.
fn rewrite_worker_self_calls_and_boxes(
    worker: &mut FunctionSpec,
    orig_sym: &str,
    worker_sym: &str,
    worker_arg_tys: &[MlirType],
    worker_ret_ty: MlirType,
    entry_box_map: &BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
) {
    let mut box_sources: BTreeMap<u32, SsaVal> = entry_box_map.clone();
    for blk in &worker.blocks {
        for op in &blk.ops {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "hloml.box_val"
                && let (Some(&src), Some(&dst)) = (operands.first(), results.first())
            {
                box_sources.insert(dst.id, src);
            }
        }
    }

    let mut unbox_subst: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for blk in &mut worker.blocks {
        blk.ops.retain(|op| {
            if let OpKind::Generic {
                op_name,
                operands,
                results,
                ..
            } = op
                && op_name == "hloml.unbox_val"
                && let (Some(&boxed_in), Some(&dst)) = (operands.first(), results.first())
                && let Some(&raw_src) = box_sources.get(&boxed_in.id)
                && raw_src.ty == dst.ty
            {
                unbox_subst.insert(dst.id, raw_src);
                return false;
            }
            true
        });
    }

    for src in box_sources.values_mut() {
        while let Some(&resolved) = unbox_subst.get(&src.id) {
            *src = resolved;
        }
    }

    for blk in &mut worker.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len().saturating_add(2));
        for op in old_ops {
            rewrite_single_worker_op(
                op,
                (orig_sym, worker_sym),
                (worker_arg_tys, worker_ret_ty),
                (&box_sources, &unbox_subst),
                next_ssa,
                &mut new_ops,
            );
        }
        blk.ops = new_ops;
    }
    prune_dead_worker_box_ops(worker);
}

/// Rewrites one [`OpKind`] inside an unboxed scalar worker, uncurrying self-recursive calls to `worker_sym`.
///
/// # Arguments
/// * `op` - Original [`OpKind`].
/// * `syms` - Pair `(orig_sym, worker_sym)`.
/// * `sig` - Pair `(worker_arg_tys, worker_ret_ty)`.
/// * `maps` - Pair `(box_sources, unbox_subst)` for `box_val`/`unbox_val` cancellation.
/// * `next_ssa` - Mutable fresh SSA ID counter.
/// * `new_ops` - Destination [`OpKind`] vector.
fn rewrite_single_worker_op(
    op: OpKind,
    syms: (&str, &str),
    sig: (&[MlirType], MlirType),
    maps: (&BTreeMap<u32, SsaVal>, &BTreeMap<u32, SsaVal>),
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) {
    let (orig_sym, worker_sym) = syms;
    let (worker_arg_tys, worker_ret_ty) = sig;
    let (box_sources, unbox_subst) = maps;
    let resolve_v = |mut v: SsaVal| -> SsaVal {
        while let Some(&next) = unbox_subst.get(&v.id) {
            v = next;
        }
        v
    };
    match op {
        OpKind::FuncCall {
            callee,
            args,
            results,
        } if callee == orig_sym && args.len() == worker_arg_tys.len() => {
            let mapped_args: Vec<SsaVal> = args.into_iter().map(resolve_v).collect();
            emit_rewritten_worker_self_call(
                worker_sym,
                (&mapped_args, &results),
                (worker_arg_tys, worker_ret_ty),
                box_sources,
                next_ssa,
                new_ops,
            );
        }
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            new_ops.push(OpKind::FuncCall {
                callee,
                args: args.into_iter().map(resolve_v).collect(),
                results,
            });
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => {
            new_ops.push(OpKind::Generic {
                op_name,
                operands: operands.into_iter().map(resolve_v).collect(),
                results,
                attrs,
            });
        }
        OpKind::CfBr { dest, args } => {
            new_ops.push(OpKind::CfBr {
                dest,
                args: args.into_iter().map(resolve_v).collect(),
            });
        }
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => {
            new_ops.push(OpKind::CfCondBr {
                cond: resolve_v(cond),
                true_dest,
                true_args: true_args.into_iter().map(resolve_v).collect(),
                false_dest,
                false_args: false_args.into_iter().map(resolve_v).collect(),
            });
        }
        OpKind::CfSwitch {
            flag,
            default_dest,
            default_args,
            cases,
        } => {
            new_ops.push(OpKind::CfSwitch {
                flag: resolve_v(flag),
                default_dest,
                default_args: default_args.into_iter().map(resolve_v).collect(),
                cases: cases
                    .into_iter()
                    .map(|(cv, c_dest, c_args)| {
                        (cv, c_dest, c_args.into_iter().map(&resolve_v).collect())
                    })
                    .collect(),
            });
        }
        OpKind::FuncReturn { operands } => {
            let mapped: Vec<SsaVal> = operands.into_iter().map(resolve_v).collect();
            emit_rewritten_worker_return(mapped, worker_ret_ty, box_sources, next_ssa, new_ops);
        }
    }
}

/// Emits a rewritten `func.return` for an unboxed scalar worker, unboxing boxed return operands if needed.
///
/// # Arguments
/// * `mapped` - Resolved return operand [`SsaVal`]s.
/// * `worker_ret_ty` - Target unboxed worker return [`MlirType`].
/// * `box_sources` - Map from boxed SSA ID to its unboxed source [`SsaVal`].
/// * `next_ssa` - Mutable fresh SSA ID counter.
/// * `new_ops` - Destination [`OpKind`] vector.
fn emit_rewritten_worker_return(
    mapped: Vec<SsaVal>,
    worker_ret_ty: MlirType,
    box_sources: &BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) {
    if let Some(&rv) = mapped.first()
        && rv.ty != worker_ret_ty
    {
        if let Some(&raw_s) = box_sources.get(&rv.id).filter(|s| s.ty == worker_ret_ty) {
            new_ops.push(OpKind::FuncReturn {
                operands: vec![raw_s],
            });
        } else {
            let cast_r = SsaVal {
                id: *next_ssa,
                ty: worker_ret_ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            new_ops.push(OpKind::Generic {
                op_name: String::from("hloml.unbox_val"),
                operands: vec![rv],
                results: vec![cast_r],
                attrs: Vec::new(),
            });
            new_ops.push(OpKind::FuncReturn {
                operands: vec![cast_r],
            });
        }
    } else {
        new_ops.push(OpKind::FuncReturn { operands: mapped });
    }
}

/// Emits an unboxed self-recursive `FuncCall` to `worker_sym` inside [`rewrite_single_worker_op`].
///
/// # Arguments
/// * `worker_sym` - Unboxed worker symbol name (`<orig_sym>$unboxed`).
/// * `call_io` - Pair `(mapped_args, orig_results)` of resolved call arguments and result slice.
/// * `sig` - Pair `(worker_arg_tys, worker_ret_ty)`.
/// * `box_sources` - Map `boxed_ssa_id -> unboxed_src_ssa`.
/// * `next_ssa` - Mutable fresh SSA ID counter.
/// * `new_ops` - Destination [`OpKind`] vector.
fn emit_rewritten_worker_self_call(
    worker_sym: &str,
    call_io: (&[SsaVal], &[SsaVal]),
    sig: (&[MlirType], MlirType),
    box_sources: &BTreeMap<u32, SsaVal>,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) {
    let (mapped_args, results) = call_io;
    let (worker_arg_tys, worker_ret_ty) = sig;
    let mut w_args = Vec::with_capacity(mapped_args.len());
    for (&ra, &w_ty) in mapped_args.iter().zip(worker_arg_tys.iter()) {
        if ra.ty == w_ty {
            w_args.push(ra);
        } else if let Some(&raw_s) = box_sources.get(&ra.id).filter(|s| s.ty == w_ty) {
            w_args.push(raw_s);
        } else {
            let cast_v = SsaVal {
                id: *next_ssa,
                ty: w_ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            new_ops.push(OpKind::Generic {
                op_name: String::from("hloml.unbox_val"),
                operands: vec![ra],
                results: vec![cast_v],
                attrs: Vec::new(),
            });
            w_args.push(cast_v);
        }
    }
    let orig_res = results.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: worker_ret_ty,
    });
    if orig_res.ty == worker_ret_ty {
        new_ops.push(OpKind::FuncCall {
            callee: worker_sym.to_owned(),
            args: w_args,
            results: vec![orig_res],
        });
    } else {
        let raw_res = SsaVal {
            id: *next_ssa,
            ty: worker_ret_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::FuncCall {
            callee: worker_sym.to_owned(),
            args: w_args,
            results: vec![raw_res],
        });
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.box_val"),
            operands: vec![raw_res],
            results: vec![orig_res],
            attrs: Vec::new(),
        });
    }
}

/// Removes dead `hloml.box_val` operations whose results have zero remaining operand uses inside `worker`.
///
/// # Arguments
/// * `worker` - Mutable unboxed worker [`FunctionSpec`].
fn prune_dead_worker_box_ops(worker: &mut FunctionSpec) {
    let mut used_ids = BTreeSet::new();
    for blk in &worker.blocks {
        for op in &blk.ops {
            match op {
                OpKind::Generic { operands, .. } | OpKind::FuncReturn { operands } => {
                    used_ids.extend(operands.iter().map(|v| v.id));
                }
                OpKind::FuncCall { args, .. } | OpKind::CfBr { args, .. } => {
                    used_ids.extend(args.iter().map(|v| v.id));
                }
                OpKind::CfCondBr {
                    cond,
                    true_args,
                    false_args,
                    ..
                } => {
                    used_ids.insert(cond.id);
                    used_ids.extend(true_args.iter().map(|v| v.id));
                    used_ids.extend(false_args.iter().map(|v| v.id));
                }
                OpKind::CfSwitch {
                    flag,
                    default_args,
                    cases,
                    ..
                } => {
                    used_ids.insert(flag.id);
                    used_ids.extend(default_args.iter().map(|v| v.id));
                    for (_, _, c_args) in cases {
                        used_ids.extend(c_args.iter().map(|v| v.id));
                    }
                }
            }
        }
    }
    for blk in &mut worker.blocks {
        blk.ops.retain(|op| match op {
            OpKind::Generic {
                op_name, results, ..
            } if op_name == "hloml.box_val" => {
                results.first().is_none_or(|r| used_ids.contains(&r.id))
            }
            OpKind::Generic { .. }
            | OpKind::FuncCall { .. }
            | OpKind::CfBr { .. }
            | OpKind::CfCondBr { .. }
            | OpKind::CfSwitch { .. }
            | OpKind::FuncReturn { .. } => true,
        });
    }
}

/// Emits `SymbolVisibility::Public` uncurried `@<Unit>__<fn>` entrypoints into `module_spec`
/// for every exported top-level eligible function and returns their [`OcmxExportSymbol`] metadata.
///
/// # Arguments
/// * `unit_sym` - Sanitized capitalized unit symbol prefix (`"Hashtbl"`, `"Queue"`).
/// * `ctx` - Completed top-level [`LowerCtx`].
/// * `typed` - Elaborated [`TypedModule`].
/// * `module_spec` - Mutable [`MlirModuleSpec`] receiving public direct entry functions.
///
/// # Returns
/// Deterministic vector of [`OcmxExportSymbol`] descriptors in module signature order.
pub fn emit_public_ocmx_exports(
    unit_sym: &str,
    ctx: &LowerCtx<'_>,
    typed: &TypedModule,
    module_spec: &mut MlirModuleSpec,
) -> Vec<OcmxExportSymbol> {
    let fn_by_sym: BTreeMap<String, FunctionSpec> = module_spec
        .functions
        .iter()
        .map(|f| (f.sym_name.clone(), f.clone()))
        .collect();
    let mut used_syms: BTreeSet<String> = fn_by_sym.keys().cloned().collect();
    used_syms.insert(format!("{unit_sym}__init"));
    used_syms.insert(format!("{unit_sym}__interface"));

    let mut planner = OcmxExportPlanner {
        unit_sym,
        used_syms,
        internal_to_public: BTreeMap::new(),
        planned: Vec::new(),
    };

    for slot in &typed.sig_body.dynamic_slots {
        match slot {
            DynamicSlot::Value(ocaml_name) | DynamicSlot::Class(ocaml_name) => {
                let candidate = resolve_zero_cap_fn(ctx, ocaml_name).map_or_else(
                    || {
                        resolve_top_level_cap_export_fn(ctx, ocaml_name).map(|cap_fn| {
                            let arity_u16 = u16::try_from(cap_fn.arity).unwrap_or(0);
                            let global_sym =
                                format!("olang_global_{unit_sym}_{}", sanitize_symbol(ocaml_name));
                            (
                                arity_u16,
                                None,
                                PlannedDirectKind::GlobalSlotClosure(global_sym),
                            )
                        })
                    },
                    |z| build_zero_cap_candidate(&fn_by_sym, z),
                );
                if let Some((arity_u16, internal_sym, kind)) = candidate {
                    planner.push_planned_export(ocaml_name, arity_u16, internal_sym, kind);
                }
            }
            DynamicSlot::Module(mod_name) => {
                if let Some(m_entry) = typed.sig_body.modules.get(mod_name.as_str()) {
                    planner.collect_nested_module_exports(
                        mod_name,
                        m_entry.sig_id,
                        ctx,
                        &typed.arena,
                        &fn_by_sym,
                    );
                }
            }
            DynamicSlot::Exception(_) => {}
        }
    }

    planner.promote_snippet_private_helpers(module_spec);
    let OcmxExportPlanner {
        internal_to_public,
        planned,
        ..
    } = planner;

    let mut public_syms: BTreeSet<String> = module_spec
        .functions
        .iter()
        .filter(|f| f.visibility == SymbolVisibility::Public)
        .map(|f| f.sym_name.clone())
        .collect();
    for (_, _, _, uncurried_sym) in &planned {
        public_syms.insert(uncurried_sym.as_str().to_owned());
    }

    let mut exports = Vec::with_capacity(planned.len());
    for (name_txt, arity, kind, uncurried_sym) in planned {
        let (pub_spec, opt_worker, snippet) = materialize_planned_ocmx_export(
            kind,
            uncurried_sym.as_str(),
            arity,
            &internal_to_public,
            &public_syms,
        );
        let purity = classify_hloml_fn_purity(&pub_spec);
        let uw_sig = if let Some((worker_spec, sig)) = opt_worker {
            module_spec.functions.push(worker_spec);
            Some(sig)
        } else {
            None
        };
        let class_layout = ctx.exported_classes.get(name_txt.as_str()).cloned();
        module_spec.functions.push(pub_spec);
        exports.push(
            OcmxExportSymbol::new(name_txt, arity, uncurried_sym)
                .with_purity(purity)
                .with_inline_snippet(snippet)
                .with_unboxed_worker(uw_sig)
                .with_class_layout(class_layout),
        );
    }
    exports
}

/// Builds a [`PlannedDirectKind::ZeroCapture`] candidate tuple from `z` and `fn_by_sym`.
///
/// # Arguments
/// * `fn_by_sym` - Defined functions in the compilation unit keyed by symbol name.
/// * `z` - Resolved [`ZeroCapFn`].
///
/// # Returns
/// `Some((arity_u16, Some(sym), PlannedDirectKind))` when `z` is eligible and present.
fn build_zero_cap_candidate(
    fn_by_sym: &BTreeMap<String, FunctionSpec>,
    z: &ZeroCapFn,
) -> Option<(u16, Option<String>, PlannedDirectKind)> {
    if z.eligibility == DirectEntryEligibility::Ineligible {
        return None;
    }
    let boxed_spec = fn_by_sym.get(&z.sym).cloned()?;
    let unboxed_source_spec = z
        .unboxed_worker
        .as_ref()
        .and_then(|(wsym, _)| fn_by_sym.get(wsym).cloned());
    let arity_u16 = u16::try_from(z.param_tys.len()).unwrap_or(0);
    Some((
        arity_u16,
        Some(z.sym.clone()),
        PlannedDirectKind::ZeroCapture(Box::new(PlannedZeroCaptureSpec {
            boxed_spec,
            unboxed_source_spec,
            sem_param_tys: z.semantic_param_tys.clone(),
            sem_ret_ty: z.ret_ty,
            is_functor: false,
        })),
    ))
}
