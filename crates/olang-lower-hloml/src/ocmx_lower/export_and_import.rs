// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Public `.ocmx` direct/unboxed export planner and cross-module direct-call, functor, & snippet inlining.

use super::{
    PlannedDirectKind, PlannedZeroCaptureSpec, build_zero_cap_candidate,
    propagate_registered_fn_lines, try_build_unboxed_worker_spec,
};
use crate::LowerCtx;
use crate::format_mod_path_resolved;
use crate::lower_expr;
use crate::sanitize_symbol;
use olang_codegen::CrossModuleInlineMode;
use olang_codegen::ExactArity;
use olang_codegen::InlinableHlomlSnippet;
use olang_codegen::MAX_FUNCTOR_INLINEABLE_HLOML_OPS;
use olang_codegen::OcmxScalarAbi;
use olang_codegen::OcmxUnboxedWorkerSig;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_sema::TypedModule;
use olang_sema::types::DynamicSlot;
use olang_sema::types::SemSig;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeId;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ParamLabel;
use olang_types::paths::NonEmptyText;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Accumulates planned `.ocmx` direct entrypoints, symbol deduplication state, and private-to-public symbol remappings.
pub(super) struct OcmxExportPlanner<'a> {
    /// Sanitized capitalized unit symbol prefix (`"Hashtbl"`, `"Queue"`).
    pub(super) unit_sym: &'a str,
    /// Set of linker symbols already reserved in the compilation unit.
    pub(super) used_syms: BTreeSet<String>,
    /// Mapping from private lifted symbol names to public `.ocmx` symbol names.
    pub(super) internal_to_public: BTreeMap<String, String>,
    /// Ordered planned `.ocmx` exports `(ocaml_name, arity, kind, public_symbol)`.
    pub(super) planned: Vec<(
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
    pub(super) fn push_planned_export(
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
    pub(super) fn collect_nested_module_exports(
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
    pub(super) fn promote_snippet_private_helpers(&mut self, module_spec: &mut MlirModuleSpec) {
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
pub(super) fn materialize_planned_ocmx_export(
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
pub(super) fn build_public_unboxed_export_worker(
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
pub(super) fn build_global_slot_direct_fn_spec(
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
pub(super) fn build_public_direct_fn_spec(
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
pub(super) fn unbox_entry_args_to_val(
    entry_blk: &mut BlockSpec,
    val_ty: MlirType,
    next_ssa: &mut u32,
) {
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
pub(super) fn rewrite_public_direct_op(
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
pub(super) fn emit_public_direct_call_bridge(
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
pub(super) fn resolve_nested_functor_result_sig(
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
pub(super) fn count_external_unit_leading_opts(
    typed: &TypedModule,
    unit_key: &str,
    val_name: &str,
) -> usize {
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
pub(super) fn count_leading_optional_sem_params(arena: &TypeArena, mut cur: TypeId) -> usize {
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
pub(super) fn lower_ocmx_call_arg(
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
pub(super) fn emit_inlined_block_ops(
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
