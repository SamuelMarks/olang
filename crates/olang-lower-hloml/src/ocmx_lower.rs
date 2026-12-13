// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-module `.ocmx` direct-entry synthesis, zero-capture function tracking, and `hloml` call-site inlining.
//!
//! Tracks 0-capture functions ([`ZeroCapFn`]) so intra-unit callers emit direct `func.call`s without
//! capturing earlier top-level functions as closure environment values, exports public uncurried
//! `@<Unit>__<fn>` entrypoints alongside [`OcmxExportSymbol`] descriptors, and lowers saturated
//! cross-module calls to `hloml.direct_call` or inline `<= 24`-op `hloml` bodies at `-O2`/`-O3`.

use std::collections::{BTreeMap, BTreeSet};

use olang_codegen::{
    CrossModuleInlineMode, ExactArity, InlinableHlomlSnippet, OcmxExportSymbol,
    UncurriedSymbolName, classify_hloml_fn_purity,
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

use crate::{LowerCtx, format_mod_path_flat, lower_expr, sanitize_symbol};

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
    /// Ordered runtime parameter [`MlirType`]s (`len >= 1`).
    pub param_tys: Vec<MlirType>,
    /// Lifted function return [`MlirType`].
    pub ret_ty: MlirType,
    /// Direct-entry `.ocmx` and intra-unit `func.call` eligibility.
    pub eligibility: DirectEntryEligibility,
    /// Closure `SsaVal.id` in the defining scope (`None` inside nested functions where `val_env` was reset).
    pub defining_ssa_id: Option<u32>,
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
    }
}

/// Synthesis strategy for a planned public `@<Unit>__<fn>` `.ocmx` direct entrypoint.
enum PlannedDirectKind {
    /// Clones a 0-capture lifted [`FunctionSpec`] directly.
    ZeroCapture(FunctionSpec),
    /// Dispatches through the initialized `@olang_global_<Unit>_<fn>` top-level closure slot.
    GlobalSlotClosure(String),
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

    let mut planned: Vec<(
        NonEmptyText,
        ExactArity,
        PlannedDirectKind,
        UncurriedSymbolName,
    )> = Vec::new();
    let mut internal_to_public: BTreeMap<String, String> = BTreeMap::new();

    for slot in &typed.sig_body.dynamic_slots {
        let DynamicSlot::Value(ocaml_name) = slot else {
            continue;
        };
        let candidate = if let Some(z) = resolve_zero_cap_fn(ctx, ocaml_name) {
            if z.eligibility == DirectEntryEligibility::Ineligible {
                continue;
            }
            let Some(orig_spec) = fn_by_sym.get(&z.sym).cloned() else {
                continue;
            };
            let arity_u16 = u16::try_from(z.param_tys.len()).unwrap_or(0);
            Some((
                arity_u16,
                Some(z.sym.clone()),
                PlannedDirectKind::ZeroCapture(orig_spec),
            ))
        } else if let Some(cap_fn) = resolve_top_level_cap_export_fn(ctx, ocaml_name) {
            let arity_u16 = u16::try_from(cap_fn.arity).unwrap_or(0);
            let global_sym = format!("olang_global_{unit_sym}_{}", sanitize_symbol(ocaml_name));
            Some((
                arity_u16,
                None,
                PlannedDirectKind::GlobalSlotClosure(global_sym),
            ))
        } else {
            None
        };
        let Some((arity_u16, internal_sym, kind)) = candidate else {
            continue;
        };
        let Ok(arity) = ExactArity::new(arity_u16) else {
            continue;
        };
        let Ok(name_txt) = NonEmptyText::new(ocaml_name) else {
            continue;
        };
        let mut pub_sym = format!("{unit_sym}__{}", sanitize_symbol(ocaml_name));
        while used_syms.contains(&pub_sym) {
            pub_sym.push_str("__fn");
        }
        let Ok(uncurried_sym) = UncurriedSymbolName::new(&pub_sym) else {
            continue;
        };
        used_syms.insert(pub_sym.clone());
        if let Some(isym) = internal_sym {
            internal_to_public.entry(isym).or_insert(pub_sym);
        }
        planned.push((name_txt, arity, kind, uncurried_sym));
    }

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
        let (pub_spec, snippet) = materialize_planned_ocmx_export(
            kind,
            uncurried_sym.as_str(),
            arity,
            &internal_to_public,
            &public_syms,
        );
        let purity = classify_hloml_fn_purity(&pub_spec);
        module_spec.functions.push(pub_spec);
        exports.push(
            OcmxExportSymbol::new(name_txt, arity, uncurried_sym)
                .with_purity(purity)
                .with_inline_snippet(snippet),
        );
    }
    exports
}

/// Materializes the [`FunctionSpec`] and optional [`InlinableHlomlSnippet`] for a planned `.ocmx` export.
///
/// # Arguments
/// * `kind` - [`PlannedDirectKind`] describing either a zero-capture function or a global closure slot.
/// * `pub_sym` - Public uncurried linker symbol name (`<Unit>__<fn>`).
/// * `arity` - Validated [`ExactArity`] of the exported function.
/// * `internal_to_public` - Mapping from private lifted symbol names to public `.ocmx` symbol names.
/// * `public_syms` - Set of all public linker symbols in the compilation unit.
///
/// # Returns
/// Pair `(FunctionSpec, Option<InlinableHlomlSnippet>)`.
fn materialize_planned_ocmx_export(
    kind: PlannedDirectKind,
    pub_sym: &str,
    arity: ExactArity,
    internal_to_public: &BTreeMap<String, String>,
    public_syms: &BTreeSet<String>,
) -> (FunctionSpec, Option<InlinableHlomlSnippet>) {
    match kind {
        PlannedDirectKind::ZeroCapture(orig_spec) => {
            propagate_registered_fn_lines(&orig_spec.sym_name, pub_sym);
            let spec = build_public_direct_fn_spec(&orig_spec, pub_sym, internal_to_public);
            let snip = InlinableHlomlSnippet::try_from_module_fn(&spec, public_syms);
            (spec, snip)
        }
        PlannedDirectKind::GlobalSlotClosure(global_sym) => (
            build_global_slot_direct_fn_spec(pub_sym, &global_sym, arity),
            None,
        ),
    }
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
                let res = results
                    .first()
                    .copied()
                    .unwrap_or(SsaVal { id: 0, ty: val_ty });
                if res.ty == val_ty {
                    new_ops.push(OpKind::Generic {
                        op_name: String::from("hloml.direct_call"),
                        operands: args,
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
                        operands: args,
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
        OpKind::CfBr { .. } | OpKind::CfCondBr { .. } => new_ops.push(op),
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
    let flat = format_mod_path_flat(mod_path);
    let root = flat.split('.').next().unwrap_or(flat.as_str());
    if ctx.mod_env.contains_key(root) || ctx.val_env.contains_key(root) {
        return Ok(None);
    }
    let unit_key = flat.strip_prefix("Stdlib.").unwrap_or(flat.as_str());
    if !ctx.typed.external_modules.contains_key(unit_key) {
        return Ok(None);
    }
    try_lower_unit_ocmx_call(ctx, fb, unit_key, val_name, args, expected_ty)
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
    let Some(&sig_id) = typed.external_modules.get(unit_key) else {
        return 0;
    };
    let Ok(SemSig::Structure(sbody)) = typed.arena.get_sig(sig_id) else {
        return 0;
    };
    let Some(val_entry) = sbody.values.get(val_name) else {
        return 0;
    };
    count_leading_optional_sem_params(&typed.arena, val_entry.scheme.body)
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
            OpKind::FuncCall {
                callee,
                args,
                results,
            } => {
                let mapped_args = map_slice(ssa_map, args);
                let r_ty = results.first().map_or(ret_ty, |r| r.ty);
                let out = fb.hloml().direct_call(callee, &mapped_args, r_ty);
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
