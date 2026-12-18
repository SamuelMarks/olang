// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-module `.ocmx` direct-entry synthesis, zero-capture function tracking, and `hloml` call-site inlining.
//!
//! Tracks 0-capture functions ([`ZeroCapFn`]) so intra-unit callers emit direct `func.call`s without
//! capturing earlier top-level functions as closure environment values, exports public uncurried
//! `@<Unit>__<fn>` entrypoints alongside [`OcmxExportSymbol`] descriptors, and lowers saturated
//! cross-module calls to `hloml.direct_call` or inline `<= 24`-op `hloml` bodies at `-O2`/`-O3`.

use std::collections::{BTreeMap, BTreeSet};

use olang_codegen::{
    CrossModuleInlineMode, ExactArity, InlinableHlomlSnippet, MAX_FUNCTOR_INLINEABLE_HLOML_OPS,
    OcmxExportSymbol, OcmxScalarAbi, OcmxUnboxedWorkerSig, UncurriedSymbolName,
    classify_hloml_fn_purity,
};
use olang_error::OlangResult;
use olang_mlir::builder::{
    AttrFlag, BlockId, BlockSpec, FunctionBuilder, FunctionSpec, HlomlType, MlirAttr,
    MlirModuleSpec, MlirType, OpKind, SsaVal, SymbolVisibility,
};
use olang_sema::{
    TypedModule,
    types::{DynamicSlot, SemSig, Ty, TypeArena, TypeId},
};
use olang_syntax::ast::{CallArg, ModPath, ParamLabel};
use olang_types::paths::NonEmptyText;

use crate::{LowerCtx, format_mod_path_resolved, lower_expr, sanitize_symbol};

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

/// Accumulates planned `.ocmx` direct entrypoints, symbol deduplication state, and private-to-public symbol remappings.
struct OcmxExportPlanner<'a> {
    /// Sanitized capitalized unit symbol prefix (`"Hashtbl"`, `"Queue"`).
    unit_sym: &'a str,
    /// Set of linker symbols already reserved in the compilation unit.
    used_syms: BTreeSet<String>,
    /// Mapping from private lifted symbol names to public `.ocmx` symbol names.
    internal_to_public: BTreeMap<String, String>,
    /// Ordered planned `.ocmx` exports `(ocaml_name, arity, kind, public_symbol)`.
    planned: Vec<(
        NonEmptyText,
        ExactArity,
        PlannedDirectKind,
        UncurriedSymbolName,
    )>,
}

impl OcmxExportPlanner<'_> {
    /// Validates and appends a planned `.ocmx` export into `self.planned`, updating `used_syms` and `internal_to_public`.
    ///
    /// # Arguments
    /// * `ocaml_name` - Exported OCaml value or dot-qualified submodule value/functor name.
    /// * `arity_u16` - Uncurried runtime parameter arity.
    /// * `internal_sym` - Optional internal lifted symbol name to map to the minted public symbol.
    /// * `kind` - [`PlannedDirectKind`] synthesis descriptor.
    fn push_planned_export(
        &mut self,
        ocaml_name: &str,
        arity_u16: u16,
        internal_sym: Option<String>,
        kind: PlannedDirectKind,
    ) {
        let Ok(arity) = ExactArity::new(arity_u16) else {
            return;
        };
        let Ok(name_txt) = NonEmptyText::new(ocaml_name) else {
            return;
        };
        let clean = ocaml_name
            .split('.')
            .map(sanitize_symbol)
            .collect::<Vec<_>>()
            .join("__");
        let mut pub_sym = format!("{}__{clean}", self.unit_sym);
        while self.used_syms.contains(&pub_sym) {
            pub_sym.push_str("__fn");
        }
        let Ok(uncurried_sym) = UncurriedSymbolName::new(&pub_sym) else {
            return;
        };
        self.used_syms.insert(pub_sym.clone());
        if let Some(isym) = internal_sym {
            self.internal_to_public.entry(isym).or_insert(pub_sym);
        }
        self.planned.push((name_txt, arity, kind, uncurried_sym));
    }

    /// Recursively collects nested submodule 0-capture values (`"Sub.fn"`) and 0-capture functors (`"Make"`)
    /// from `sig_id` into `self.planned`.
    ///
    /// # Arguments
    /// * `prefix` - Dot-separated module prefix within the compilation unit (`"Sub"` or `"Sub.Inner"`).
    /// * `sig_id` - Semantic [`olang_sema::types::SigId`] of the inspected submodule/functor.
    /// * `ctx` - Completed top-level [`LowerCtx`].
    /// * `arena` - Semantic [`TypeArena`].
    /// * `fn_by_sym` - Defined functions in the compilation unit keyed by symbol name.
    fn collect_nested_module_exports(
        &mut self,
        prefix: &str,
        sig_id: olang_sema::types::SigId,
        ctx: &LowerCtx<'_>,
        arena: &TypeArena,
        fn_by_sym: &BTreeMap<String, FunctionSpec>,
    ) {
        match arena.get_sig(sig_id) {
            Ok(SemSig::Functor { .. }) => {
                let Some(fsym) = ctx.functor_zero_cap_fns.get(prefix) else {
                    return;
                };
                let Some(fspec) = fn_by_sym.get(fsym).cloned() else {
                    return;
                };
                let mod_ty = MlirType::Hloml(HlomlType::Module);
                self.push_planned_export(
                    prefix,
                    1,
                    Some(fsym.clone()),
                    PlannedDirectKind::ZeroCapture(Box::new(PlannedZeroCaptureSpec {
                        boxed_spec: fspec,
                        unboxed_source_spec: None,
                        sem_param_tys: vec![mod_ty],
                        sem_ret_ty: mod_ty,
                        is_functor: true,
                    })),
                );
            }
            Ok(SemSig::Structure(sbody)) => {
                for slot in &sbody.dynamic_slots {
                    match slot {
                        DynamicSlot::Value(vname) | DynamicSlot::Class(vname) => {
                            let qual_key = format!("{prefix}.{vname}");
                            if let Some(z) = ctx.nested_zero_cap_fns.get(&qual_key)
                                && let Some((ar, isym, kind)) =
                                    build_zero_cap_candidate(fn_by_sym, z)
                            {
                                self.push_planned_export(&qual_key, ar, isym, kind);
                            }
                        }
                        DynamicSlot::Module(sub_name) => {
                            if let Some(sub_entry) = sbody.modules.get(sub_name.as_str()) {
                                let next_prefix = format!("{prefix}.{sub_name}");
                                self.collect_nested_module_exports(
                                    &next_prefix,
                                    sub_entry.sig_id,
                                    ctx,
                                    arena,
                                    fn_by_sym,
                                );
                            }
                        }
                        DynamicSlot::Exception(_) => {}
                    }
                }
            }
            Err(_) => {}
        }
    }

    /// Promotes private helper functions directly called by bounded exported functions to `SymbolVisibility::Public`
    /// so helper-calling `.ocmx` exports and functor templates produce valid [`InlinableHlomlSnippet`]s.
    ///
    /// # Arguments
    /// * `module_spec` - Mutable [`MlirModuleSpec`] whose called private helper functions are promoted.
    fn promote_snippet_private_helpers(&mut self, module_spec: &mut MlirModuleSpec) {
        let mut needed_helpers = BTreeSet::new();
        for (_, _, kind, _) in &self.planned {
            let PlannedDirectKind::ZeroCapture(zspec) = kind else {
                continue;
            };
            let boxed_spec = &zspec.boxed_spec;
            let op_cnt: usize = boxed_spec.blocks.iter().map(|b| b.ops.len()).sum();
            if op_cnt > usize::from(MAX_FUNCTOR_INLINEABLE_HLOML_OPS) {
                continue;
            }
            for blk in &boxed_spec.blocks {
                for op in &blk.ops {
                    match op {
                        OpKind::FuncCall { callee, .. } => {
                            if !callee.ends_with("$unboxed")
                                && !self.internal_to_public.contains_key(callee)
                            {
                                needed_helpers.insert(callee.clone());
                            }
                        }
                        OpKind::Generic { attrs, .. } => {
                            for (_, attr) in attrs {
                                if let MlirAttr::SymRef(sym) = attr
                                    && !sym.ends_with("$unboxed")
                                    && !self.internal_to_public.contains_key(sym)
                                {
                                    needed_helpers.insert(sym.clone());
                                }
                            }
                        }
                        OpKind::CfBr { .. }
                        | OpKind::CfCondBr { .. }
                        | OpKind::CfSwitch { .. }
                        | OpKind::FuncReturn { .. } => {}
                    }
                }
            }
        }
        let mut promoted_specs = Vec::new();
        for f in &module_spec.functions {
            if f.visibility == SymbolVisibility::Private
                && !f.blocks.is_empty()
                && needed_helpers.contains(&f.sym_name)
            {
                let orig = f.sym_name.clone();
                let mut pub_hlp = format!("{}__hlp_{}", self.unit_sym, sanitize_symbol(&orig));
                while self.used_syms.contains(&pub_hlp) {
                    pub_hlp.push_str("_h");
                }
                self.used_syms.insert(pub_hlp.clone());
                let self_map = BTreeMap::from([(orig.clone(), pub_hlp.clone())]);
                promoted_specs.push(build_public_direct_fn_spec(f, &pub_hlp, &self_map));
                self.internal_to_public.insert(orig, pub_hlp);
            }
        }
        module_spec.functions.extend(promoted_specs);
    }
}

/// Materializes the public boxed [`FunctionSpec`], optional public `@<Unit>__<fn>$unboxed` worker,
/// and optional [`InlinableHlomlSnippet`] for a planned `.ocmx` export.
///
/// # Arguments
/// * `kind` - [`PlannedDirectKind`] describing either a zero-capture function or a global closure slot.
/// * `pub_sym` - Public uncurried linker symbol name (`<Unit>__<fn>`).
/// * `arity` - Validated [`ExactArity`] of the exported function.
/// * `internal_to_public` - Mapping from private lifted symbol names to public `.ocmx` symbol names.
/// * `public_syms` - Set of all public linker symbols in the compilation unit.
///
/// # Returns
/// Triple `(boxed_pub_spec, Option<(unboxed_pub_spec, OcmxUnboxedWorkerSig)>, Option<InlinableHlomlSnippet>)`.
fn materialize_planned_ocmx_export(
    kind: PlannedDirectKind,
    pub_sym: &str,
    arity: ExactArity,
    internal_to_public: &BTreeMap<String, String>,
    public_syms: &BTreeSet<String>,
) -> (
    FunctionSpec,
    Option<(FunctionSpec, OcmxUnboxedWorkerSig)>,
    Option<InlinableHlomlSnippet>,
) {
    match kind {
        PlannedDirectKind::ZeroCapture(zspec) => {
            let PlannedZeroCaptureSpec {
                boxed_spec,
                unboxed_source_spec,
                sem_param_tys,
                sem_ret_ty,
                is_functor,
            } = *zspec;
            propagate_registered_fn_lines(&boxed_spec.sym_name, pub_sym);
            if is_functor {
                let mut fspec = boxed_spec;
                pub_sym.clone_into(&mut fspec.sym_name);
                fspec.visibility = SymbolVisibility::Public;
                for blk in &mut fspec.blocks {
                    for op in &mut blk.ops {
                        if let OpKind::Generic { attrs, .. } = op {
                            for (_, attr) in attrs {
                                if let MlirAttr::SymRef(sym) = attr
                                    && let Some(pt) = internal_to_public.get(sym.as_str())
                                {
                                    pt.clone_into(sym);
                                }
                            }
                        }
                    }
                }
                let snip =
                    InlinableHlomlSnippet::try_from_export_or_functor_fn(&fspec, public_syms);
                return (fspec, None, snip);
            }
            let spec_for_inline = unboxed_source_spec.as_ref().unwrap_or(&boxed_spec);
            let inline_candidate =
                build_public_direct_fn_spec(spec_for_inline, pub_sym, internal_to_public);
            let snip = InlinableHlomlSnippet::try_from_export_or_functor_fn(
                &inline_candidate,
                public_syms,
            );
            let pub_worker_sym = format!("{pub_sym}$unboxed");
            let opt_worker = build_public_unboxed_export_worker(
                unboxed_source_spec.as_ref(),
                &boxed_spec,
                &pub_worker_sym,
                &sem_param_tys,
                sem_ret_ty,
                internal_to_public,
            );
            if let Some((ref wspec, _)) = opt_worker {
                let val_ty = MlirType::Hloml(HlomlType::Val);
                let mut wrap_fb = FunctionBuilder::new(
                    pub_sym,
                    SymbolVisibility::Public,
                    &vec![val_ty; wspec.arg_types.len()],
                    &[val_ty],
                );
                let wentry = wrap_fb.entry_args().to_vec();
                let mut cargs = Vec::with_capacity(wentry.len());
                for (&ea, &wty) in wentry.iter().zip(wspec.arg_types.iter()) {
                    cargs.push(wrap_fb.hloml().coerce_to(ea, wty));
                }
                let worker_ret = wspec.ret_types.first().copied().unwrap_or(val_ty);
                let worker_out = wrap_fb.func_call(&pub_worker_sym, &cargs, worker_ret);
                let b_res = wrap_fb.hloml().coerce_to(worker_out, val_ty);
                wrap_fb.func_return(&[b_res]);
                let mut wrapped = wrap_fb.finish();
                wrapped.debug.inline_policy = boxed_spec.debug.inline_policy;
                (wrapped, opt_worker, snip)
            } else {
                (inline_candidate, None, snip)
            }
        }
        PlannedDirectKind::GlobalSlotClosure(global_sym) => (
            build_global_slot_direct_fn_spec(pub_sym, &global_sym, arity),
            None,
            None,
        ),
    }
}

/// Builds a `SymbolVisibility::Public` `@<Unit>__<fn>$unboxed` worker [`FunctionSpec`] and [`OcmxUnboxedWorkerSig`]
/// when `sem_param_tys` or `sem_ret_ty` contains unboxed scalars.
///
/// # Arguments
/// * `unboxed_source_spec` - Optional pre-synthesized private unboxed worker [`FunctionSpec`].
/// * `boxed_spec` - Boxed 0-capture [`FunctionSpec`] fallback.
/// * `pub_worker_sym` - Public worker symbol name (`<Unit>__<fn>$unboxed`).
/// * `sem_param_tys` - Concrete semantic `hloml` parameter types.
/// * `sem_ret_ty` - Concrete semantic `hloml` return type.
/// * `internal_to_public` - Mapping from internal lifted symbols to public symbols in the same unit.
///
/// # Returns
/// `Some((public_worker_spec, OcmxUnboxedWorkerSig))` when at least one parameter or return slot is an unboxed scalar.
fn build_public_unboxed_export_worker(
    unboxed_source_spec: Option<&FunctionSpec>,
    boxed_spec: &FunctionSpec,
    pub_worker_sym: &str,
    sem_param_tys: &[MlirType],
    sem_ret_ty: MlirType,
    internal_to_public: &BTreeMap<String, String>,
) -> Option<(FunctionSpec, OcmxUnboxedWorkerSig)> {
    let param_abis: Vec<OcmxScalarAbi> = sem_param_tys
        .iter()
        .map(|&t| OcmxScalarAbi::from_hloml_type(t))
        .collect();
    let ret_abi = OcmxScalarAbi::from_hloml_type(sem_ret_ty);
    if !param_abis.iter().any(|a| a.is_unboxed_scalar()) && !ret_abi.is_unboxed_scalar() {
        return None;
    }
    let worker_symbol = UncurriedSymbolName::new(pub_worker_sym).ok()?;
    let mut pub_w = if let Some(src_w) = unboxed_source_spec {
        let mut cloned = src_w.clone();
        let orig_wsym = src_w.sym_name.clone();
        pub_worker_sym.clone_into(&mut cloned.sym_name);
        cloned.visibility = SymbolVisibility::Public;
        for blk in &mut cloned.blocks {
            for op in &mut blk.ops {
                match op {
                    OpKind::FuncCall { callee, .. } if callee == &orig_wsym => {
                        pub_worker_sym.clone_into(callee);
                    }
                    OpKind::Generic { attrs, .. } => {
                        for (_, attr) in attrs {
                            if let MlirAttr::SymRef(sym) = attr
                                && let Some(pt) = internal_to_public.get(sym.as_str())
                            {
                                pt.clone_into(sym);
                            }
                        }
                    }
                    OpKind::FuncCall { .. }
                    | OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
        }
        propagate_registered_fn_lines(&orig_wsym, pub_worker_sym);
        cloned
    } else {
        let (w, _) = try_build_unboxed_worker_spec(
            boxed_spec,
            pub_worker_sym,
            sem_param_tys,
            SymbolVisibility::Public,
        )?;
        w
    };
    pub_w.visibility = SymbolVisibility::Public;
    pub_w.debug.inline_policy = boxed_spec.debug.inline_policy;
    Some((
        pub_w,
        OcmxUnboxedWorkerSig {
            worker_symbol,
            param_abis,
            ret_abi,
        },
    ))
}

/// Synthesizes a public `(!hloml.val, ...) -> !hloml.val` direct entrypoint dispatching through `global_sym`.
///
/// # Arguments
/// * `pub_sym` - Public linker symbol name (`<Unit>__<fn>`).
/// * `global_sym` - `@olang_global_<Unit>_<fn>` slot loader symbol.
/// * `arity` - Validated [`ExactArity`].
///
/// # Returns
/// Public [`FunctionSpec`].
fn build_global_slot_direct_fn_spec(
    pub_sym: &str,
    global_sym: &str,
    arity: ExactArity,
) -> FunctionSpec {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let arg_tys = vec![val_ty; usize::from(arity.get())];
    let mut fb = FunctionBuilder::new(pub_sym, SymbolVisibility::Public, &arg_tys, &[val_ty]);
    let args = fb.entry_args().to_vec();
    let cl = fb
        .hloml()
        .external_call(global_sym, AttrFlag::Disabled, &[], cl_ty);
    let res = fb.hloml().apply(cl, &args, val_ty);
    fb.func_return(&[res]);
    fb.finish()
}

/// Normalizes a 0-capture internal [`FunctionSpec`] into a public `(!hloml.val, ...) -> !hloml.val` spec.
///
/// Rewrites intra-unit calls targeting exported peers into `hloml.direct_call`.
///
/// # Arguments
/// * `orig_spec` - Source 0-capture [`FunctionSpec`].
/// * `pub_sym` - Public linker symbol name (`<Unit>__<fn>`).
/// * `internal_to_public` - Mapping from internal lifted symbols to public symbols in the same unit.
///
/// # Returns
/// Normalized public [`FunctionSpec`].
fn build_public_direct_fn_spec(
    orig_spec: &FunctionSpec,
    pub_sym: &str,
    internal_to_public: &BTreeMap<String, String>,
) -> FunctionSpec {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mut spec = orig_spec.clone();
    pub_sym.clone_into(&mut spec.sym_name);
    spec.visibility = SymbolVisibility::Public;
    spec.arg_types = vec![val_ty; orig_spec.arg_types.len()];
    spec.ret_types = vec![val_ty];

    let mut next_ssa = spec.num_ssa_vals;
    if let Some(entry_blk) = spec.blocks.first_mut() {
        unbox_entry_args_to_val(entry_blk, val_ty, &mut next_ssa);
    }

    for blk in &mut spec.blocks {
        let old_ops = std::mem::take(&mut blk.ops);
        let mut new_ops = Vec::with_capacity(old_ops.len().saturating_add(1));
        for op in old_ops {
            rewrite_public_direct_op(
                op,
                &orig_spec.sym_name,
                pub_sym,
                internal_to_public,
                val_ty,
                &mut next_ssa,
                &mut new_ops,
            );
        }
        blk.ops = new_ops;
    }
    spec.num_ssa_vals = next_ssa;
    spec
}

/// Prepends `hloml.unbox_val` conversions for non-`!hloml.val` entry block parameters.
///
/// # Arguments
/// * `entry_blk` - Mutable entry [`BlockSpec`].
/// * `val_ty` - `!hloml.val` [`MlirType`].
/// * `next_ssa` - Mutable next fresh SSA counter.
fn unbox_entry_args_to_val(entry_blk: &mut BlockSpec, val_ty: MlirType, next_ssa: &mut u32) {
    let mut unbox_prefix = Vec::new();
    for arg_slot in &mut entry_blk.args {
        if arg_slot.ty != val_ty {
            let raw_in = SsaVal {
                id: *next_ssa,
                ty: val_ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            let orig_target = *arg_slot;
            *arg_slot = raw_in;
            unbox_prefix.push(OpKind::Generic {
                op_name: String::from("hloml.unbox_val"),
                operands: vec![raw_in],
                results: vec![orig_target],
                attrs: Vec::new(),
            });
        }
    }
    if !unbox_prefix.is_empty() {
        unbox_prefix.append(&mut entry_blk.ops);
        entry_blk.ops = unbox_prefix;
    }
}

/// Rewrites one [`OpKind`] inside [`build_public_direct_fn_spec`] to public symbols and `!hloml.val` returns.
///
/// # Arguments
/// * `op` - Original [`OpKind`].
/// * `orig_sym` - Original internal symbol name.
/// * `pub_sym` - Exported public symbol name.
/// * `internal_to_public` - Map from internal lifted symbols to public symbols.
/// * `val_ty` - `!hloml.val` [`MlirType`].
/// * `next_ssa` - Mutable next fresh SSA counter.
/// * `new_ops` - Destination [`OpKind`] buffer.
fn rewrite_public_direct_op(
    op: OpKind,
    orig_sym: &str,
    pub_sym: &str,
    internal_to_public: &BTreeMap<String, String>,
    val_ty: MlirType,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) {
    match op {
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            let mapped_pub = if callee == orig_sym {
                Some(pub_sym)
            } else {
                internal_to_public.get(&callee).map(String::as_str)
            };
            if let Some(target_pub) = mapped_pub {
                emit_public_direct_call_bridge(
                    target_pub, args, &results, val_ty, next_ssa, new_ops,
                );
            } else {
                new_ops.push(OpKind::FuncCall {
                    callee,
                    args,
                    results,
                });
            }
        }
        OpKind::Generic {
            op_name,
            operands,
            results,
            mut attrs,
        } => {
            for (_, attr) in &mut attrs {
                if let MlirAttr::SymRef(sym) = attr
                    && let Some(pub_target) = internal_to_public.get(sym.as_str())
                {
                    pub_target.clone_into(sym);
                }
            }
            new_ops.push(OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            });
        }
        OpKind::FuncReturn { operands } => {
            if let Some(&ret_v) = operands.first().filter(|v| v.ty != val_ty) {
                let boxed = SsaVal {
                    id: *next_ssa,
                    ty: val_ty,
                };
                *next_ssa = next_ssa.saturating_add(1);
                new_ops.push(OpKind::Generic {
                    op_name: String::from("hloml.box_val"),
                    operands: vec![ret_v],
                    results: vec![boxed],
                    attrs: Vec::new(),
                });
                new_ops.push(OpKind::FuncReturn {
                    operands: vec![boxed],
                });
            } else {
                new_ops.push(OpKind::FuncReturn { operands });
            }
        }
        OpKind::CfBr { .. } | OpKind::CfCondBr { .. } | OpKind::CfSwitch { .. } => new_ops.push(op),
    }
}

/// Boxes non-`!hloml.val` arguments and emits `hloml.direct_call` (plus optional `hloml.unbox_val`) to `target_pub`.
///
/// # Arguments
/// * `target_pub` - Public exported symbol name to invoke.
/// * `args` - Original call operand [`SsaVal`]s.
/// * `results` - Original call result [`SsaVal`] slice.
/// * `val_ty` - Uniform `!hloml.val` [`MlirType`].
/// * `next_ssa` - Mutable fresh SSA ID counter.
/// * `new_ops` - Destination [`OpKind`] buffer.
fn emit_public_direct_call_bridge(
    target_pub: &str,
    args: Vec<SsaVal>,
    results: &[SsaVal],
    val_ty: MlirType,
    next_ssa: &mut u32,
    new_ops: &mut Vec<OpKind>,
) {
    let mut boxed_args = Vec::with_capacity(args.len());
    for a in args {
        if a.ty == val_ty {
            boxed_args.push(a);
        } else {
            let ba = SsaVal {
                id: *next_ssa,
                ty: val_ty,
            };
            *next_ssa = next_ssa.saturating_add(1);
            new_ops.push(OpKind::Generic {
                op_name: String::from("hloml.box_val"),
                operands: vec![a],
                results: vec![ba],
                attrs: Vec::new(),
            });
            boxed_args.push(ba);
        }
    }
    let res = results
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    if res.ty == val_ty {
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.direct_call"),
            operands: boxed_args,
            results: vec![res],
            attrs: vec![(
                String::from("callee"),
                MlirAttr::SymRef(target_pub.to_owned()),
            )],
        });
    } else {
        let raw_res = SsaVal {
            id: *next_ssa,
            ty: val_ty,
        };
        *next_ssa = next_ssa.saturating_add(1);
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.direct_call"),
            operands: boxed_args,
            results: vec![raw_res],
            attrs: vec![(
                String::from("callee"),
                MlirAttr::SymRef(target_pub.to_owned()),
            )],
        });
        new_ops.push(OpKind::Generic {
            op_name: String::from("hloml.unbox_val"),
            operands: vec![raw_res],
            results: vec![res],
            attrs: Vec::new(),
        });
    }
}

/// Attempts to lower a saturated positional module-qualified call (`Hashtbl.find_opt tbl k`)
/// via [`LowerCtx::imported_ocmx`], emitting either an inlined `hloml` body (`-O2`/`-O3`) or `hloml.direct_call`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_path` - Qualifying [`ModPath`].
/// * `val_name` - Callee identifier.
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` when resolved via `.ocmx`, or `Ok(None)` to fall back to dynamic module slot call.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering or block-switching failure.
pub fn try_lower_cross_module_ocmx_call(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_path: &ModPath,
    val_name: &str,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let flat = format_mod_path_resolved(ctx, mod_path);
    let root = flat.split('.').next().unwrap_or(flat.as_str());
    if ctx.mod_env.contains_key(root) || ctx.val_env.contains_key(root) {
        return Ok(None);
    }
    let stripped = flat.strip_prefix("Stdlib.").unwrap_or(flat.as_str());
    if ctx.typed.external_modules.contains_key(stripped) {
        return try_lower_unit_ocmx_call(ctx, fb, stripped, val_name, args, expected_ty);
    }
    if let Some((ext_unit, sub_prefix)) = stripped.split_once('.')
        && ctx.typed.external_modules.contains_key(ext_unit)
    {
        let nested_name = format!("{sub_prefix}.{val_name}");
        return try_lower_unit_ocmx_call(ctx, fb, ext_unit, &nested_name, args, expected_ty);
    }
    Ok(None)
}

/// Attempts to inline a cross-module functor application `ExtUnit.Make(Arg)` from [`LowerCtx::imported_ocmx`]
/// so `hloml-specialize-modules` specializes functor parameter projections across compilation units.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `functor_path` - Qualifying [`ModPath`] of the applied functor (`ExtUnit.Make` or `ExtUnit.Sub.Make`).
/// * `arg_mod_id` - Optional functor argument [`olang_types::compiler::ModExprId`].
///
/// # Returns
/// `Ok(Some(ModValDesc))` when specialized via `.ocmx`, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument module lowering or CFG block-switching failure.
pub fn try_lower_cross_module_functor_apply(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    functor_path: &ModPath,
    arg_mod_id: Option<olang_types::compiler::ModExprId>,
) -> OlangResult<Option<crate::module_object_lower::ModValDesc>> {
    if ctx.imported_ocmx.inline_mode() != CrossModuleInlineMode::Enabled {
        return Ok(None);
    }
    let flat = format_mod_path_resolved(ctx, functor_path);
    let root = flat.split('.').next().unwrap_or(flat.as_str());
    if ctx.mod_env.contains_key(root) || ctx.val_env.contains_key(root) {
        return Ok(None);
    }
    let stripped = flat.strip_prefix("Stdlib.").unwrap_or(flat.as_str());
    let Some((ext_unit, functor_name)) = stripped.split_once('.') else {
        return Ok(None);
    };
    let Some(&unit_sid) = ctx.typed.external_modules.get(ext_unit) else {
        return Ok(None);
    };
    let Some(entry) = ctx.imported_ocmx.lookup(ext_unit, functor_name).cloned() else {
        return Ok(None);
    };
    let Some(snippet) = entry.inline_snippet.as_ref() else {
        return Ok(None);
    };
    let mod_ty = MlirType::Hloml(HlomlType::Module);
    if snippet.func_spec().arg_types != [mod_ty] || snippet.func_spec().ret_types != [mod_ty] {
        return Ok(None);
    }
    let arg_ssa = match arg_mod_id {
        Some(aid) => crate::module_object_lower::lower_mod_expr(ctx, fb, aid)?.ssa,
        None => fb.hloml().pack_module(&[]),
    };
    let inlined_ssa = inline_ocmx_snippet_at_call(fb, snippet, &[arg_ssa], mod_ty)?;
    let result_sid = resolve_nested_functor_result_sig(&ctx.typed.arena, unit_sid, functor_name);
    let (slot_names, sub_modules) = result_sid.map_or_else(
        || (Vec::new(), BTreeMap::new()),
        |rsid| {
            (
                crate::module_object_lower::extract_sem_sig_slot_names(&ctx.typed.arena, rsid),
                crate::module_object_lower::build_sem_sig_submodules(
                    &ctx.typed.arena,
                    inlined_ssa,
                    rsid,
                ),
            )
        },
    );
    Ok(Some(crate::module_object_lower::ModValDesc {
        ssa: inlined_ssa,
        slot_names,
        sub_modules,
    }))
}

/// Resolves a dot-separated functor path `functor_name` inside `unit_sid` to its result [`olang_sema::types::SigId`].
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `cur_sid` - Root unit [`olang_sema::types::SigId`].
/// * `functor_name` - Dot-separated functor path (`"Make"` or `"Sub.Make"`).
///
/// # Returns
/// `Some(result_sig_id)` when `functor_name` resolves to a [`SemSig::Functor`], else `None`.
fn resolve_nested_functor_result_sig(
    arena: &TypeArena,
    mut cur_sid: olang_sema::types::SigId,
    functor_name: &str,
) -> Option<olang_sema::types::SigId> {
    for seg in functor_name.split('.') {
        let Ok(SemSig::Structure(sbody)) = arena.get_sig(cur_sid) else {
            return None;
        };
        cur_sid = sbody.modules.get(seg)?.sig_id;
    }
    match arena.get_sig(cur_sid) {
        Ok(SemSig::Functor { result, .. }) => Some(*result),
        _ => None,
    }
}

/// Counts leading `?opt` arrow parameters on `(unit_key, val_name)` in `typed.external_modules`.
///
/// # Arguments
/// * `typed` - Elaborated [`TypedModule`].
/// * `unit_key` - External module identifier (`"Hashtbl"`, `"Stdlib"`).
/// * `val_name` - Exported value identifier.
///
/// # Returns
/// Number of leading [`ParamLabel::Optional`] arrow slots (`0` if absent or non-optional).
fn count_external_unit_leading_opts(typed: &TypedModule, unit_key: &str, val_name: &str) -> usize {
    let Some(&(mut cur_sid)) = typed.external_modules.get(unit_key) else {
        return 0;
    };
    let (sub_prefix, leaf_name) = match val_name.rsplit_once('.') {
        Some((prefix, leaf)) => (Some(prefix), leaf),
        None => (None, val_name),
    };
    if let Some(prefix) = sub_prefix {
        for part in prefix.split('.') {
            let Ok(SemSig::Structure(sbody)) = typed.arena.get_sig(cur_sid) else {
                return 0;
            };
            let Some(sub_m) = sbody.modules.get(part) else {
                return 0;
            };
            cur_sid = sub_m.sig_id;
        }
    }
    let Ok(SemSig::Structure(sbody)) = typed.arena.get_sig(cur_sid) else {
        return 0;
    };
    sbody.values.get(leaf_name).map_or(0, |val_entry| {
        count_leading_optional_sem_params(&typed.arena, val_entry.scheme.body)
    })
}

/// Counts leading [`ParamLabel::Optional`] arrows along `cur` inside `arena`.
///
/// # Arguments
/// * `arena` - Semantic [`TypeArena`].
/// * `cur` - Root function [`TypeId`].
///
/// # Returns
/// Leading optional parameter count.
fn count_leading_optional_sem_params(arena: &TypeArena, mut cur: TypeId) -> usize {
    let mut count = 0usize;
    let mut visited = BTreeSet::new();
    while visited.insert(cur) {
        let peeled = arena.peel_aliases_and_links(cur);
        let Ok(Ty::Arrow {
            label: ParamLabel::Optional(_),
            codomain,
            ..
        }) = arena.get(peeled)
        else {
            break;
        };
        count = count.saturating_add(1);
        cur = *codomain;
    }
    count
}

/// Looks up `(unit_key, val_name)` in [`LowerCtx::imported_ocmx`] and lowers a saturated positional call
/// (materializing `None` / `Val_int(0)` for omitted leading `?opt` parameters).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `unit_key` - Capitalized external unit name (`"Hashtbl"`, `"Stdlib"`).
/// * `val_name` - Exported value or operator name.
/// * `args` - Positional [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` when matched as a saturated positional call, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering or snippet CFG lowering failure.
pub fn try_lower_unit_ocmx_call(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    unit_key: &str,
    val_name: &str,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if args.iter().any(|a| !matches!(a.label, ParamLabel::Nolabel)) {
        return Ok(None);
    }
    let Some(entry) = ctx.imported_ocmx.lookup(unit_key, val_name).cloned() else {
        return Ok(None);
    };
    let target_arity = usize::from(entry.arity.get());
    let omitted_opts = if args.len() == target_arity {
        0
    } else if !args.is_empty() && args.len() < target_arity {
        let leading_opts = count_external_unit_leading_opts(ctx.typed, unit_key, val_name);
        if args.len().saturating_add(leading_opts) == target_arity {
            leading_opts
        } else {
            return Ok(None);
        }
    } else {
        return Ok(None);
    };

    let inline_mode = ctx.imported_ocmx.inline_mode();
    let mut rev_vals = Vec::with_capacity(args.len());
    for a in args.iter().rev() {
        rev_vals.push(lower_ocmx_call_arg(ctx, fb, a)?);
    }
    rev_vals.reverse();

    let mut full_vals = Vec::with_capacity(target_arity);
    for _ in 0..omitted_opts {
        full_vals.push(fb.hloml().const_int(0));
    }
    full_vals.extend(rev_vals);

    if inline_mode == CrossModuleInlineMode::Enabled
        && let Some(snippet) = &entry.inline_snippet
    {
        let out = inline_ocmx_snippet_at_call(fb, snippet, &full_vals, expected_ty)?;
        return Ok(Some(out));
    }

    if let Some(uw) = &entry.unboxed_worker
        && uw.param_abis.len() == full_vals.len()
    {
        let mut scalar_args = Vec::with_capacity(full_vals.len());
        let mut param_hl_tys = Vec::with_capacity(full_vals.len());
        for (av, &p_abi) in full_vals.into_iter().zip(uw.param_abis.iter()) {
            let p_ty = p_abi.to_hloml_type();
            param_hl_tys.push(p_ty);
            scalar_args.push(fb.hloml().coerce_to(av, p_ty));
        }
        let ret_hl_ty = uw.ret_abi.to_hloml_type();
        let w_sym = uw.worker_symbol.as_str();
        if ctx.declared_extern_fns.insert(w_sym.to_owned()) {
            ctx.module_builder
                .declare_external_func(w_sym, &param_hl_tys, &[ret_hl_ty]);
        }
        let raw = fb.func_call(w_sym, &scalar_args, ret_hl_ty);
        return Ok(Some(fb.hloml().coerce_to(raw, expected_ty)));
    }

    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mut coerced_args = Vec::with_capacity(full_vals.len());
    for av in full_vals {
        coerced_args.push(fb.hloml().coerce_to(av, val_ty));
    }
    let raw = fb
        .hloml()
        .direct_call(entry.direct_entry_symbol.as_str(), &coerced_args, val_ty);
    Ok(Some(fb.hloml().coerce_to(raw, expected_ty)))
}

/// Lowers one call-site argument (handling first-class `(module M)` arguments identically to [`crate::closure_lower`]).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - Call-site [`CallArg`].
///
/// # Returns
/// Lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST lowering failure.
fn lower_ocmx_call_arg(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arg: &CallArg,
) -> OlangResult<SsaVal> {
    if let olang_syntax::ast::Expr::PackModule { expr, sig_ty } =
        ctx.ast.get(arg.expr)?.kind.clone()
    {
        return crate::module_object_lower::lower_pack_module_expr(
            ctx,
            fb,
            arg.expr,
            expr,
            sig_ty.as_ref(),
        );
    }
    lower_expr(ctx, fb, arg.expr)
}

/// Inlines an [`InlinableHlomlSnippet`]'s CFG blocks directly into `fb` at a saturated call site.
///
/// # Arguments
/// * `fb` - Caller [`FunctionBuilder`].
/// * `snippet` - Verified `<= 24`-op non-recursive [`InlinableHlomlSnippet`].
/// * `call_args` - Evaluated positional call arguments.
/// * `expected_ty` - Caller's expected result [`MlirType`].
///
/// # Returns
/// Inlined result [`SsaVal`] coerced to `expected_ty`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if switching to newly created blocks fails.
pub fn inline_ocmx_snippet_at_call(
    fb: &mut FunctionBuilder,
    snippet: &InlinableHlomlSnippet,
    call_args: &[SsaVal],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let spec = snippet.func_spec();
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let ret_ty = spec.ret_types.first().copied().unwrap_or(val_ty);

    let mut block_map: Vec<(BlockId, Vec<SsaVal>)> = Vec::with_capacity(spec.blocks.len());
    for blk in &spec.blocks {
        let arg_tys: Vec<MlirType> = blk.args.iter().map(|a| a.ty).collect();
        block_map.push(fb.create_block(&arg_tys));
    }
    let (cont_blk, cont_args) = fb.create_block(&[ret_ty]);

    let mut entry_vals = Vec::with_capacity(call_args.len());
    let entry_param_tys: Vec<MlirType> = spec
        .blocks
        .first()
        .map_or_else(Vec::new, |b| b.args.iter().map(|a| a.ty).collect());
    for (&arg_v, &pty) in call_args.iter().zip(entry_param_tys.iter()) {
        entry_vals.push(fb.hloml().coerce_to(arg_v, pty));
    }
    let first_blk = block_map.first().map_or(cont_blk, |(bid, _)| *bid);
    fb.cf_br(first_blk, &entry_vals);

    let mut ssa_map: BTreeMap<u32, SsaVal> = BTreeMap::new();
    for (blk_spec, (_, new_blk_args)) in spec.blocks.iter().zip(block_map.iter()) {
        for (old_arg, &new_arg) in blk_spec.args.iter().zip(new_blk_args.iter()) {
            ssa_map.insert(old_arg.id, new_arg);
        }
    }

    for (blk_spec, &(new_bid, _)) in spec.blocks.iter().zip(block_map.iter()) {
        fb.switch_to_block(new_bid)?;
        emit_inlined_block_ops(fb, blk_spec, &block_map, cont_blk, ret_ty, &mut ssa_map);
    }

    fb.switch_to_block(cont_blk)?;
    let fallback = SsaVal { id: 0, ty: ret_ty };
    let joined = cont_args.first().copied().unwrap_or(fallback);
    Ok(fb.hloml().coerce_to(joined, expected_ty))
}

/// Emits all operations of one snippet [`BlockSpec`] into the active block of `fb`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `blk_spec` - Snippet [`BlockSpec`] being cloned.
/// * `block_map` - Snippet block index -> caller `(BlockId, args)` map.
/// * `cont_blk` - Join [`BlockId`] receiving `FuncReturn` values.
/// * `ret_ty` - Snippet return [`MlirType`].
/// * `ssa_map` - Mutable old-to-new [`SsaVal`] substitution map.
fn emit_inlined_block_ops(
    fb: &mut FunctionBuilder,
    blk_spec: &BlockSpec,
    block_map: &[(BlockId, Vec<SsaVal>)],
    cont_blk: BlockId,
    ret_ty: MlirType,
    ssa_map: &mut BTreeMap<u32, SsaVal>,
) {
    let map_val =
        |m: &BTreeMap<u32, SsaVal>, v: SsaVal| -> SsaVal { m.get(&v.id).copied().unwrap_or(v) };
    let map_slice = |m: &BTreeMap<u32, SsaVal>, vs: &[SsaVal]| -> Vec<SsaVal> {
        vs.iter().map(|&v| map_val(m, v)).collect()
    };
    let map_blk = |dest: BlockId| -> BlockId {
        let idx = usize::try_from(dest.raw()).unwrap_or(0);
        block_map.get(idx).map_or(cont_blk, |(bid, _)| *bid)
    };

    for op in &blk_spec.ops {
        match op {
            OpKind::Generic {
                op_name,
                operands,
                results,
                attrs,
            } => {
                let ops = map_slice(ssa_map, operands);
                let res_tys: Vec<MlirType> = results.iter().map(|r| r.ty).collect();
                let outs = fb.emit_op_multi(op_name, &ops, attrs.clone(), &res_tys);
                for (old_r, &new_r) in results.iter().zip(outs.iter()) {
                    ssa_map.insert(old_r.id, new_r);
                }
            }
            OpKind::CfBr { dest, args } => {
                let mapped_args = map_slice(ssa_map, args);
                fb.cf_br(map_blk(*dest), &mapped_args);
            }
            OpKind::CfCondBr {
                cond,
                true_dest,
                true_args,
                false_dest,
                false_args,
            } => {
                let c = map_val(ssa_map, *cond);
                let ta = map_slice(ssa_map, true_args);
                let fa = map_slice(ssa_map, false_args);
                fb.cf_cond_br(c, map_blk(*true_dest), &ta, map_blk(*false_dest), &fa);
            }
            OpKind::CfSwitch {
                flag,
                default_dest,
                default_args,
                cases,
            } => {
                let fl = map_val(ssa_map, *flag);
                let da = map_slice(ssa_map, default_args);
                let mapped_cases: Vec<(i64, BlockId, Vec<SsaVal>)> = cases
                    .iter()
                    .map(|(cv, c_dest, c_args)| (*cv, map_blk(*c_dest), map_slice(ssa_map, c_args)))
                    .collect();
                fb.cf_switch(fl, map_blk(*default_dest), &da, &mapped_cases);
            }
            OpKind::FuncCall {
                callee,
                args,
                results,
            } => {
                let mapped_args = map_slice(ssa_map, args);
                let r_ty = results.first().map_or(ret_ty, |r| r.ty);
                let out = if callee.ends_with("$unboxed") {
                    let abi_sig =
                        olang_codegen::ocmx::format_unboxed_call_abi_attr(&mapped_args, r_ty);
                    fb.hloml()
                        .direct_call_with_unboxed_abi(callee, &mapped_args, r_ty, &abi_sig)
                } else {
                    fb.hloml().direct_call(callee, &mapped_args, r_ty)
                };
                for old_r in results.iter().take(1) {
                    ssa_map.insert(old_r.id, out);
                }
            }
            OpKind::FuncReturn { operands } => {
                let fallback = SsaVal { id: 0, ty: ret_ty };
                let rv = operands
                    .first()
                    .copied()
                    .map_or(fallback, |v| map_val(ssa_map, v));
                let coerced = fb.hloml().coerce_to(rv, ret_ty);
                fb.cf_br(cont_blk, &[coerced]);
            }
        }
    }
}
