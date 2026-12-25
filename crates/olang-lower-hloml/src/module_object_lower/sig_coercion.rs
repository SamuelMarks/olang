// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Functor chains, submodule slot maps, `open`/`include` bindings, `module rec`, and class metadata export.

use super::classes_and_objects::{
    emit_external_parent_cinits, emit_external_parent_cpreps, evaluate_external_inherit_args,
    instantiate_linearized_object, ivar_slot_index_ssa, linearize_class_expr,
    run_local_object_initializers,
};
use super::{
    ClassDesc, LinearizedClass, ModValDesc, ObjectVtablePlan, bind_unpacked_module_with_slots,
    coerce_mod_val_to_slots, extract_mod_type_slot_names, extract_package_expr_slots,
    extract_sem_sig_slot_names, is_functor_mod_type, is_runtime_param, lookup_mod_type_path_slots,
    lower_struct_items_into_slots, peel_functor_result_sem_sig, push_module_slot,
};
use crate::LowerCtx;
use crate::closure_lower::SavedScope;
use crate::closure_lower::bind_runtime_func_params;
use crate::lower_expr;
use crate::ocmx_lower::DirectEntryEligibility;
use crate::ocmx_lower::TopLevelCapExportFn;
use crate::ocmx_lower::ZeroCapFn;
use crate::pattern_compile::bind_irrefutable_pattern;
use crate::sanitize_symbol;
use olang_codegen::OcmxClassLayout;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_sema::types::SemSig;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::FunctorParam;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::RecModuleBinding;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;

/// Wraps `body_mod_id` inside zero or more shorthand functor parameters `(P1) ... (PN)`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `params` - Formal [`FunctorParam`] slice.
/// * `result_sig_ty` - Optional result signature constraint applied to the innermost functor body.
/// * `expected_sem_sig` - Optional `.mli` target [`olang_sema::types::SigId`] sealing functor result structures.
/// * `body_mod_id` - Body [`ModExprId`].
///
/// # Returns
/// Lowered [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
pub(super) fn lower_functor_params_chain(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    params: &[FunctorParam],
    result_sig_ty: Option<ModTypeId>,
    expected_sem_sig: Option<olang_sema::types::SigId>,
    body_mod_id: ModExprId,
) -> OlangResult<ModValDesc> {
    let next_sem_sig = peel_functor_result_sem_sig(&ctx.typed.arena, expected_sem_sig);
    let Some((first, rest)) = params.split_first() else {
        if let ModExpr::Functor { param, body } = ctx.ast.get(body_mod_id)?.kind.clone() {
            return lift_functor_abstraction(ctx, fb, &param, &[], None, next_sem_sig, body);
        }
        let mut mval = lower_mod_expr(ctx, fb, body_mod_id)?;
        if let Some(sig_ty) = result_sig_ty
            && !is_functor_mod_type(ctx, sig_ty)
        {
            let target_slots = extract_mod_type_slot_names(ctx, sig_ty);
            mval = coerce_mod_val_to_slots(fb, mval, &target_slots);
        } else if let Some(sid) = expected_sem_sig
            && !mval.slot_names.is_empty()
            && matches!(ctx.typed.arena.get_sig(sid), Ok(SemSig::Structure(_)))
        {
            let target_slots = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
            mval = coerce_mod_val_to_slots(fb, mval, &target_slots);
        }
        return Ok(mval);
    };
    lift_functor_abstraction(
        ctx,
        fb,
        first,
        rest,
        result_sig_ty,
        next_sem_sig,
        body_mod_id,
    )
}

/// Lifts a functor `(X : S) -> body` or `() -> body` into a function accepting `!hloml.module` and returning `!hloml.module`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `param` - Leading [`FunctorParam`].
/// * `rest_params` - Remaining [`FunctorParam`]s.
/// * `result_sig_ty` - Optional result signature constraint applied to the innermost body.
/// * `expected_sem_sig` - Optional `.mli` target [`olang_sema::types::SigId`] for the remaining functor chain.
/// * `body_mod_id` - Innermost [`ModExprId`].
///
/// # Returns
/// Packed functor [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
pub(super) fn lift_functor_abstraction(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    param: &FunctorParam,
    rest_params: &[FunctorParam],
    result_sig_ty: Option<ModTypeId>,
    expected_sem_sig: Option<olang_sema::types::SigId>,
    body_mod_id: ModExprId,
) -> OlangResult<ModValDesc> {
    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let mod_ty = MlirType::Hloml(HlomlType::Module);
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(mod_ty);

    let sym = ctx.fresh_symbol("functor");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[mod_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    ctx.dynamic_scope_depth = ctx.dynamic_scope_depth.saturating_add(1);
    let arg_mod_ssa = entry
        .last()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: mod_ty });
    if let FunctorParam::Named {
        name: Some(pname),
        sig_ty,
    } = param
    {
        let slots = extract_mod_type_slot_names(ctx, *sig_ty);
        bind_unpacked_module_with_slots(ctx, pname.as_str(), arg_mod_ssa, slots);
    }

    let body_mv = lower_functor_params_chain(
        ctx,
        &mut sub_fb,
        rest_params,
        result_sig_ty,
        expected_sem_sig,
        body_mod_id,
    )?;
    sub_fb.func_return(&[body_mv.ssa]);
    ctx.module_builder.add_function(sub_fb.finish());
    saved.restore(ctx);

    let fn_cl = fb.hloml().make_closure(&sym, 1, &outer_caps);
    let functor_mod = fb.hloml().pack_module(&[fn_cl]);
    if outer_caps.is_empty() {
        ctx.functor_zero_cap_fns
            .insert(format!("$ssa_{}", functor_mod.id), sym);
    }
    Ok(ModValDesc {
        ssa: functor_mod,
        slot_names: body_mv.slot_names,
        sub_modules: body_mv.sub_modules,
    })
}

/// Builds nested submodule descriptors for a semantic [`SigId`](olang_sema::types::SigId).
///
/// # Arguments
/// * `arena` - Semantic [`olang_sema::types::TypeArena`].
/// * `dummy_ssa` - Placeholder module [`SsaVal`] replaced on unpack.
/// * `sid` - Enclosing [`olang_sema::types::SigId`].
///
/// # Returns
/// Nested `sub_modules` map.
pub(crate) fn build_sem_sig_submodules(
    arena: &olang_sema::types::TypeArena,
    dummy_ssa: SsaVal,
    sid: olang_sema::types::SigId,
) -> BTreeMap<String, ModValDesc> {
    let mut subs = BTreeMap::new();
    let mut cur = sid;
    while let Ok(SemSig::Functor { result, .. }) = arena.get_sig(cur) {
        cur = *result;
    }
    if let Ok(SemSig::Structure(b)) = arena.get_sig(cur) {
        for (sub_name, sub_entry) in &b.modules {
            let sub_slots = extract_sem_sig_slot_names(arena, sub_entry.sig_id);
            let nested = build_sem_sig_submodules(arena, dummy_ssa, sub_entry.sig_id);
            subs.insert(
                sub_name.clone(),
                ModValDesc {
                    ssa: dummy_ssa,
                    slot_names: sub_slots,
                    sub_modules: nested,
                },
            );
        }
    }
    subs
}

/// Resolves a surface [`ModPath`] (`Ephemeron.K1.Make`, `Pqueue.MakeMin`, etc.) rooted in an
/// imported `.ocmi` compilation unit when not locally shadowed in `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// `Some(ModValDesc)` if rooted in `ctx.typed.external_modules`, else `None`.
pub(super) fn resolve_external_mod_path_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mp: &ModPath,
) -> Option<ModValDesc> {
    match mp {
        ModPath::Ident(u) => resolve_external_mod_val(ctx, fb, u.as_str()),
        ModPath::Dot(base, sub) => {
            let parent = resolve_mod_path_val(ctx, fb, base)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, base))?;
            let slot = parent
                .slot_names
                .iter()
                .position(|s| s == sub.as_str())
                .unwrap_or(0);
            let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
            let unpacked =
                fb.hloml()
                    .unpack_module(parent.ssa, s_val, MlirType::Hloml(HlomlType::Module));
            if let Some(mut sub_mv) = parent.sub_modules.get(sub.as_str()).cloned() {
                sub_mv.ssa = unpacked;
                return Some(sub_mv);
            }
            Some(ModValDesc {
                ssa: unpacked,
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })
        }
        ModPath::Apply(f_path, a_path) => {
            let f_mv = resolve_mod_path_val(ctx, fb, f_path)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, f_path))?;
            let a_ssa = match resolve_mod_path_val(ctx, fb, a_path)
                .or_else(|| resolve_external_mod_path_val(ctx, fb, a_path))
            {
                Some(amv) => amv.ssa,
                None => fb.hloml().pack_module(&[]),
            };
            let res = fb.hloml().apply_functor(f_mv.ssa, a_ssa);
            Some(ModValDesc {
                ssa: res,
                slot_names: f_mv.slot_names,
                sub_modules: f_mv.sub_modules,
            })
        }
    }
}

/// Materializes an external `.ocmi` compilation unit (`open Bigarray`) into a [`ModValDesc`].
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_name` - Capitalized external module identifier.
///
/// # Returns
/// `Some(ModValDesc)` if `mod_name` is an imported external unit.
pub(super) fn resolve_external_mod_val(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_name: &str,
) -> Option<ModValDesc> {
    if mod_name == "Stdlib" || mod_name == ctx.typed.unit_name {
        return None;
    }
    let &sid = ctx.typed.external_modules.get(mod_name)?;
    let slot_names = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut slot_vals = Vec::with_capacity(slot_names.len());
    for sname in &slot_names {
        let gsym = format!(
            "olang_global_{}",
            sanitize_symbol(&format!("{mod_name}.{sname}"))
        );
        slot_vals.push(
            fb.hloml()
                .external_call(&gsym, AttrFlag::Disabled, &[], v_ty),
        );
    }
    let ssa = fb.hloml().pack_module(&slot_vals);
    let sub_modules = build_sem_sig_submodules(&ctx.typed.arena, ssa, sid);
    Some(ModValDesc {
        ssa,
        slot_names,
        sub_modules,
    })
}

/// Lowers a surface [`ModExprId`] (`Path`, `Struct`, `Functor`, `Apply`, `Constraint`, `Unpack`) to a [`ModValDesc`].
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mod_expr_id` - Surface [`ModExprId`].
///
/// # Returns
/// Lowered [`ModValDesc`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub fn lower_mod_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mod_expr_id: ModExprId,
) -> OlangResult<ModValDesc> {
    match ctx.ast.get(mod_expr_id)?.kind.clone() {
        ModExpr::Path(mp) => Ok(resolve_mod_path_val(ctx, fb, &mp)
            .or_else(|| resolve_external_mod_path_val(ctx, fb, &mp))
            .unwrap_or_else(|| ModValDesc {
                ssa: fb.hloml().pack_module(&[]),
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })),
        ModExpr::Struct(items) => {
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            let saved_classes = ctx.classes.clone();
            let (mv, _) = lower_struct_items_into_slots(ctx, fb, &items)?;
            let mut restored_classes = saved_classes;
            for (ck, cv) in &ctx.classes {
                if ck.contains('.') {
                    restored_classes.insert(ck.clone(), cv.clone());
                }
            }
            ctx.classes = restored_classes;
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            Ok(mv)
        }
        ModExpr::Functor { param, body } => {
            lift_functor_abstraction(ctx, fb, &param, &[], None, None, body)
        }
        ModExpr::Apply { functor, arg } => {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            if let ModExpr::Path(f_mp) = ctx.ast.get(functor)?.kind.clone()
                && let Some(spec_mv) =
                    crate::ocmx_lower::try_lower_cross_module_functor_apply(ctx, fb, &f_mp, arg)?
            {
                return Ok(spec_mv);
            }
            let f_mv = lower_mod_expr(ctx, fb, functor)?;
            let a_ssa = match arg {
                Some(arg_id) => lower_mod_expr(ctx, fb, arg_id)?.ssa,
                None => fb.hloml().pack_module(&[]),
            };
            let applied = fb.hloml().apply_functor(f_mv.ssa, a_ssa);
            Ok(ModValDesc {
                ssa: applied,
                slot_names: f_mv.slot_names,
                sub_modules: f_mv.sub_modules,
            })
        }
        ModExpr::Constraint { expr, sig_ty } => {
            let mv = lower_mod_expr(ctx, fb, expr)?;
            if is_functor_mod_type(ctx, sig_ty) {
                Ok(mv)
            } else {
                let target_slots = extract_mod_type_slot_names(ctx, sig_ty);
                Ok(coerce_mod_val_to_slots(fb, mv, &target_slots))
            }
        }
        ModExpr::Unpack { expr, sig_ty } => {
            let raw = lower_expr(ctx, fb, expr)?;
            let ssa = fb
                .hloml()
                .coerce_to(raw, MlirType::Hloml(HlomlType::Module));
            let mut slot_names = sig_ty
                .as_ref()
                .map_or_else(Vec::new, |pkg| lookup_mod_type_path_slots(ctx, &pkg.path));
            if slot_names.is_empty() {
                slot_names = extract_package_expr_slots(ctx, expr);
            }
            Ok(ModValDesc {
                ssa,
                slot_names,
                sub_modules: BTreeMap::new(),
            })
        }
        ModExpr::Extension { .. } => Ok(ModValDesc {
            ssa: fb.hloml().pack_module(&[]),
            slot_names: Vec::new(),
            sub_modules: BTreeMap::new(),
        }),
    }
}

/// Resolves a [`ModPath`] (`M`, `M.N`, `F(A)`) when rooted in a local or functor-bound module.
///
/// Returns `None` for external stdlib module prefixes (`List`, `Array`, `Effect`) so builtin intrinsics handle them.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// `Some(ModValDesc)` if locally bound, else `None`.
pub fn resolve_mod_path_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mp: &ModPath,
) -> Option<ModValDesc> {
    match mp {
        ModPath::Ident(u) => {
            if let Some(mv) = ctx.mod_env.get(u.as_str()).cloned() {
                return Some(mv);
            }
            if let Some(&v) = ctx.val_env.get(u.as_str()) {
                return Some(ModValDesc {
                    ssa: fb.hloml().coerce_to(v, MlirType::Hloml(HlomlType::Module)),
                    slot_names: Vec::new(),
                    sub_modules: BTreeMap::new(),
                });
            }
            None
        }
        ModPath::Dot(base, sub) => {
            let parent = resolve_mod_path_val(ctx, fb, base)?;
            let slot = parent
                .slot_names
                .iter()
                .position(|s| s == sub.as_str())
                .unwrap_or(0);
            let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
            let unpacked =
                fb.hloml()
                    .unpack_module(parent.ssa, s_val, MlirType::Hloml(HlomlType::Module));
            if let Some(mut sub_mv) = parent.sub_modules.get(sub.as_str()).cloned() {
                sub_mv.ssa = unpacked;
                return Some(sub_mv);
            }
            Some(ModValDesc {
                ssa: unpacked,
                slot_names: Vec::new(),
                sub_modules: BTreeMap::new(),
            })
        }
        ModPath::Apply(f_path, a_path) => {
            let f_mv = resolve_mod_path_val(ctx, fb, f_path)?;
            let a_ssa = match resolve_mod_path_val(ctx, fb, a_path) {
                Some(amv) => amv.ssa,
                None => fb.hloml().pack_module(&[]),
            };
            let res = fb.hloml().apply_functor(f_mv.ssa, a_ssa);
            Some(ModValDesc {
                ssa: res,
                slot_names: f_mv.slot_names,
                sub_modules: f_mv.sub_modules,
            })
        }
    }
}

/// Opens all dynamically known slots and submodules of `mval` into `ctx.val_env` and `ctx.mod_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `mval` - Opened [`ModValDesc`].
pub fn open_module_val_into_env(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    mval: &ModValDesc,
) {
    for (slot, name) in mval.slot_names.iter().enumerate() {
        let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
        let unpacked = fb
            .hloml()
            .unpack_module(mval.ssa, s_val, MlirType::Hloml(HlomlType::Val));
        ctx.val_env.insert(name.clone(), unpacked);
    }
    for (sub_name, sub_mv) in &mval.sub_modules {
        let slot = mval
            .slot_names
            .iter()
            .position(|s| s == sub_name)
            .unwrap_or(0);
        let s_val = fb.hloml().const_int(i64::try_from(slot).unwrap_or(0));
        let unpacked =
            fb.hloml()
                .unpack_module(mval.ssa, s_val, MlirType::Hloml(HlomlType::Module));
        let mut updated = sub_mv.clone();
        updated.ssa = unpacked;
        ctx.mod_env.insert(sub_name.clone(), updated);
    }
}

/// Synthesizes a 1-arg trap closure raising `Undefined_recursive_module (file, line, col)` at `span`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `span` - Recursive module [`SourceSpan`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
pub(super) fn synthesize_undef_rec_mod_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    span: SourceSpan,
) -> SsaVal {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let sym = ctx.fresh_symbol("undef_rec_mod");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &[v_ty], &[v_ty]);
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let fs = sub_fb.hloml().const_string(&loc.file.display().to_string());
    let li = sub_fb
        .hloml()
        .const_int(i64::try_from(loc.line.get()).unwrap_or(1));
    let ci = sub_fb
        .hloml()
        .const_int(i64::try_from(loc.column.get()).unwrap_or(1));
    let tup = sub_fb.hloml().construct_tuple(&[fs, li, ci]);
    let exn = sub_fb
        .hloml()
        .make_exn("Undefined_recursive_module", &[tup]);
    let out = sub_fb.hloml().raise(exn, v_ty);
    sub_fb.func_return(&[out]);
    ctx.module_builder.add_function(sub_fb.finish());
    fb.hloml().make_closure(&sym, 1, &[])
}

/// Lowers `module rec A : SA = EA and B : SB = EB` (`CamlinternalMod.init_mod` / `update_mod` pattern).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `slot_vals` - Dynamic slot value accumulator.
/// * `slot_names` - Dynamic slot name accumulator.
/// * `sub_modules` - Submodule descriptor accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on module body lowering failure.
pub(super) fn lower_rec_modules(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_list: &[RecModuleBinding],
    slot_vals: &mut Vec<SsaVal>,
    slot_names: &mut Vec<String>,
    sub_modules: &mut BTreeMap<String, ModValDesc>,
) -> OlangResult<()> {
    let mut placeholders = Vec::with_capacity(rec_list.len());
    for rb in rec_list {
        let mname = rb.name.as_str().to_owned();
        let target_slots = extract_mod_type_slot_names(ctx, rb.sig_ty);
        let slot_cap = target_slots.len().max(8);
        let trap_cl = synthesize_undef_rec_mod_closure(ctx, fb, rb.span);
        let dummy_slots = vec![trap_cl; slot_cap];
        let ph_mod = fb.hloml().pack_module(&dummy_slots);
        bind_unpacked_module_with_slots(ctx, &mname, ph_mod, target_slots.clone());
        placeholders.push((mname, ph_mod, slot_cap, target_slots, rb.expr));
    }

    for (mname, ph_mod, slot_cap, target_slots, expr_id) in placeholders {
        let raw_evaluated = lower_mod_expr(ctx, fb, expr_id)?;
        let evaluated = coerce_mod_val_to_slots(fb, raw_evaluated, &target_slots);
        let count = evaluated.slot_names.len().clamp(1, slot_cap);
        for pos in 0..count {
            let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
            let val = fb
                .hloml()
                .unpack_module(evaluated.ssa, idx, MlirType::Hloml(HlomlType::Val));
            let _ = fb.hloml().mutate_field(ph_mod, idx, val);
        }
        let finalized = ModValDesc {
            ssa: ph_mod,
            slot_names: evaluated.slot_names,
            sub_modules: evaluated.sub_modules,
        };
        ctx.mod_env.insert(mname.clone(), finalized.clone());
        push_module_slot(slot_vals, slot_names, mname.clone(), ph_mod);
        sub_modules.insert(mname, finalized);
    }
    Ok(())
}

/// Elaborates and compiles a `class` declaration (including intra-unit and `.ocmx` `inherit`
/// linearization) into a shared-vtable constructor closure and optional `.ocmx` class layout.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cdecl` - Surface [`ClassDecl`].
///
/// # Returns
/// Pair `(class_name, constructor_closure_ssa)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on method/initializer lowering failure.
pub fn register_class_decl_meta(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cdecl: &ClassDecl,
) -> OlangResult<(String, SsaVal)> {
    let mut lin = LinearizedClass {
        params: cdecl.term_params.clone(),
        ..LinearizedClass::default()
    };
    linearize_class_expr(ctx, cdecl.body, &mut lin)?;

    let cname = cdecl.name.as_str().to_owned();
    let qual_label = if ctx.active_mod_prefix.is_empty() {
        cname.clone()
    } else {
        format!("{}.{cname}", ctx.active_mod_prefix.join("."))
    };
    let meth_vis = if ctx.dynamic_scope_depth == 0 {
        SymbolVisibility::Public
    } else {
        SymbolVisibility::Private
    };
    let ctor_sym = ctx.fresh_symbol(&format!("class_{qual_label}"));
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    let forwarded_rt: usize = lin
        .external_inherits
        .iter()
        .map(|e| e.forwarded_param_count)
        .sum();
    let runtime_arity = declared_rt.saturating_add(forwarded_rt);
    let param_tys = if runtime_arity == 0 {
        vec![MlirType::Hloml(HlomlType::Unit)]
    } else {
        vec![MlirType::Hloml(HlomlType::Val); runtime_arity]
    };

    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let mut full_arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    full_arg_tys.extend_from_slice(&param_tys);

    let mut ctor_fb = FunctionBuilder::new(
        &ctor_sym,
        SymbolVisibility::Private,
        &full_arg_tys,
        &[MlirType::Hloml(HlomlType::Object)],
    );
    let entry = ctor_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    bind_runtime_func_params(
        ctx,
        &mut ctor_fb,
        &lin.params,
        &entry,
        outer_caps.len(),
        cdecl.span,
    )?;
    let fwd_offset = outer_caps.len().saturating_add(declared_rt);
    let fwd_vals = entry.get(fwd_offset..).unwrap_or_default();

    let (obj_val, plan) = instantiate_linearized_object(
        ctx,
        &mut ctor_fb,
        (&cname, &qual_label),
        meth_vis,
        &lin,
        fwd_vals,
    )?;
    ctor_fb.func_return(&[obj_val]);
    ctx.module_builder.add_function(ctor_fb.finish());
    saved.restore(ctx);

    let eff_arity = i64::try_from(runtime_arity.max(1)).unwrap_or(1);
    let ctor_cl = fb.hloml().make_closure(&ctor_sym, eff_arity, &outer_caps);
    if meth_vis == SymbolVisibility::Public {
        let names = (cname.as_str(), qual_label.as_str(), ctor_sym.as_str());
        let cinfo = (param_tys.as_slice(), runtime_arity, ctor_cl);
        register_exported_class_metadata(ctx, names, cinfo, &outer_caps, &lin, &plan, cdecl.span)?;
    }
    let cdesc = ClassDesc {
        ctor_val: ctor_cl,
        self_pat: lin.self_pat,
        params: lin.params,
        inherited_bindings: lin.inherited_bindings,
        external_inherits: lin.external_inherits,
        ivar_inits: lin.ivar_inits,
        methods: lin.methods,
        initializers: lin.initializers,
    };
    if !ctx.active_mod_prefix.is_empty() {
        ctx.classes.insert(qual_label, cdesc.clone());
    }
    ctx.classes.insert(cname.clone(), cdesc);
    ctx.val_env.insert(cname.clone(), ctor_cl);
    Ok((cname, ctor_cl))
}

/// Emits public `@<Unit>__cprep_*` / `@<Unit>__cinit_*` helpers and registers [`OcmxClassLayout`]
/// and constructor direct-call metadata for top-level and static submodule classes.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `names` - Tuple `(cname, qual_label, ctor_sym)`.
/// * `ctor_info` - Tuple `(param_tys, runtime_arity, ctor_cl)`.
/// * `outer_caps` - Outer lexical [`SsaVal`]s captured by the class constructor.
/// * `lin` - Elaborated [`LinearizedClass`].
/// * `plan` - Computed [`ObjectVtablePlan`].
/// * `span` - Class declaration [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on helper lowering failure.
pub(super) fn register_exported_class_metadata(
    ctx: &mut LowerCtx<'_>,
    names: (&str, &str, &str),
    ctor_info: (&[MlirType], usize, SsaVal),
    outer_caps: &[SsaVal],
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<()> {
    let (cname, qual_label, ctor_sym) = names;
    let (param_tys, runtime_arity, ctor_cl) = ctor_info;
    if outer_caps.is_empty() {
        let z = ZeroCapFn {
            sym: ctor_sym.to_owned(),
            leading_opt_labels: Vec::new(),
            semantic_param_tys: param_tys.to_vec(),
            param_tys: param_tys.to_vec(),
            ret_ty: MlirType::Hloml(HlomlType::Object),
            eligibility: DirectEntryEligibility::Eligible,
            defining_ssa_id: Some(ctor_cl.id),
            unboxed_worker: None,
        };
        if !ctx.active_mod_prefix.is_empty() {
            ctx.nested_zero_cap_fns
                .insert(qual_label.to_owned(), z.clone());
        }
        ctx.zero_cap_fns.insert(cname.to_owned(), z);
    } else if ctx.active_mod_prefix.is_empty() {
        ctx.top_level_cap_exports.insert(
            cname.to_owned(),
            TopLevelCapExportFn {
                arity: runtime_arity.max(1),
                defining_ssa_id: Some(ctor_cl.id),
            },
        );
    }

    let prep_raw = emit_class_cprep_fn(ctx, qual_label, runtime_arity, lin, plan, span)?;
    let has_any_init = !lin.initializers.is_empty()
        || lin
            .external_inherits
            .iter()
            .any(|e| e.layout.init_symbol.is_some());
    let init_symbol = if has_any_init {
        let init_raw = emit_class_cinit_fn(ctx, qual_label, runtime_arity, lin, plan, span)?;
        UncurriedSymbolName::new(init_raw).ok()
    } else {
        None
    };
    let prep_symbol = UncurriedSymbolName::new(prep_raw)?;
    let hidden_total = plan
        .total_payload_len
        .saturating_sub(plan.ordered_ivar_names.len());
    let layout = OcmxClassLayout {
        runtime_param_count: u16::try_from(runtime_arity).unwrap_or(0),
        ivar_names: plan.ordered_ivar_names.clone(),
        hidden_capture_count: u16::try_from(hidden_total).unwrap_or(0),
        prep_symbol,
        init_symbol,
        methods: plan.ocmx_methods.clone(),
    };
    ctx.exported_classes.insert(qual_label.to_owned(), layout);
    Ok(())
}

/// Emits `@<Unit>__cprep_<Class>(%self_obj, %slot_delta, %arg_0...) -> !hloml.unit` initializing
/// inherited ivars and hidden capture slots inside cross-module subclass instances.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `qual_label` - Qualified class label (`"cls"` or `"Sub.cls"`).
/// * `runtime_arity` - Number of constructor value parameters (`0` uses 1 unit parameter).
/// * `lin` - [`LinearizedClass`].
/// * `plan` - [`ObjectVtablePlan`].
/// * `span` - Declaration [`SourceSpan`].
///
/// # Returns
/// Emitted `SymbolVisibility::Public` function symbol name.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on expression lowering failure.
pub(super) fn emit_class_cprep_fn(
    ctx: &mut LowerCtx<'_>,
    qual_label: &str,
    runtime_arity: usize,
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<String> {
    let prep_sym = ctx.fresh_symbol(&format!("cprep_{qual_label}"));
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg_cnt = 2_usize.saturating_add(runtime_arity.max(1));
    let saved = SavedScope::capture(ctx, None);
    let mut pfb = FunctionBuilder::new(
        &prep_sym,
        SymbolVisibility::Public,
        &vec![val_ty; arg_cnt],
        &[val_ty],
    );
    let entry = pfb.entry_args().to_vec();
    let raw_obj = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raw_delta = entry.get(1).copied().unwrap_or(raw_obj);
    let self_obj = pfb
        .hloml()
        .coerce_to(raw_obj, MlirType::Hloml(HlomlType::Object));
    let delta_i = pfb
        .hloml()
        .coerce_to(raw_delta, MlirType::Hloml(HlomlType::Int));

    reload_class_outer_caps_from_global(ctx, &mut pfb, &saved, qual_label);
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    bind_runtime_func_params(ctx, &mut pfb, &lin.params, &entry, 2, span)?;
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    for &(pat_id, expr_id) in &lin.inherited_bindings {
        let bv = lower_expr(ctx, &mut pfb, expr_id)?;
        bind_irrefutable_pattern(ctx, &mut pfb, pat_id, bv, zero_span)?;
    }
    let fwd_vals = entry
        .get(2_usize.saturating_add(declared_rt)..)
        .unwrap_or_default();
    let ext_pair = (lin.external_inherits.as_slice(), plan.ext_deltas.as_slice());
    let _ =
        emit_external_parent_cpreps(ctx, &mut pfb, self_obj, Some(delta_i), ext_pair, fwd_vals)?;

    for &(payload_idx, init_opt) in &plan.inline_local_ivars {
        let v = match init_opt {
            Some(eid) => lower_expr(ctx, &mut pfb, eid)?,
            None => pfb.hloml().const_unit(),
        };
        let slot_i64 = i64::try_from(payload_idx.saturating_add(2)).unwrap_or(2);
        let idx = ivar_slot_index_ssa(&mut pfb, slot_i64, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, v);
    }
    for &(obj_slot, eid) in &plan.post_prep_overrides {
        let v = lower_expr(ctx, &mut pfb, eid)?;
        let idx = ivar_slot_index_ssa(&mut pfb, obj_slot, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, v);
    }
    let m_saved = SavedScope::capture(ctx, Some(&plan.method_free_vars));
    for (k, (_, cap_v)) in m_saved.captures.iter().enumerate() {
        let slot_i64 = plan
            .cap_base_slot
            .saturating_add(i64::try_from(k).unwrap_or(0));
        let idx = ivar_slot_index_ssa(&mut pfb, slot_i64, Some(delta_i));
        let _ = pfb.hloml().mutate_field(self_obj, idx, *cap_v);
    }
    let u = pfb.hloml().const_unit();
    let ret = pfb.hloml().ensure_val(u);
    pfb.func_return(&[ret]);
    ctx.module_builder.add_function(pfb.finish());
    saved.restore(ctx);
    Ok(prep_sym)
}

/// Emits `@<Unit>__cinit_<Class>(%self_obj, %slot_delta, %arg_0...) -> !hloml.unit` running
/// inherited `initializer` hooks against `self_obj`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `qual_label` - Qualified class label (`"cls"` or `"Sub.cls"`).
/// * `runtime_arity` - Number of constructor value parameters.
/// * `lin` - [`LinearizedClass`].
/// * `plan` - [`ObjectVtablePlan`].
/// * `span` - Declaration [`SourceSpan`].
///
/// # Returns
/// Emitted `SymbolVisibility::Public` function symbol name.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on initializer lowering failure.
pub(super) fn emit_class_cinit_fn(
    ctx: &mut LowerCtx<'_>,
    qual_label: &str,
    runtime_arity: usize,
    lin: &LinearizedClass,
    plan: &ObjectVtablePlan,
    span: SourceSpan,
) -> OlangResult<String> {
    let init_sym = ctx.fresh_symbol(&format!("cinit_{qual_label}"));
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let arg_cnt = 2_usize.saturating_add(runtime_arity.max(1));
    let saved = SavedScope::capture(ctx, None);
    let mut ifb = FunctionBuilder::new(
        &init_sym,
        SymbolVisibility::Public,
        &vec![val_ty; arg_cnt],
        &[val_ty],
    );
    let entry = ifb.entry_args().to_vec();
    let raw_obj = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raw_delta = entry.get(1).copied().unwrap_or(raw_obj);
    let self_obj = ifb
        .hloml()
        .coerce_to(raw_obj, MlirType::Hloml(HlomlType::Object));
    let delta_i = ifb
        .hloml()
        .coerce_to(raw_delta, MlirType::Hloml(HlomlType::Int));

    reload_class_outer_caps_from_global(ctx, &mut ifb, &saved, qual_label);
    let declared_rt = lin.params.iter().filter(|p| is_runtime_param(p)).count();
    bind_runtime_func_params(ctx, &mut ifb, &lin.params, &entry, 2, span)?;
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    for &(pat_id, expr_id) in &lin.inherited_bindings {
        let bv = lower_expr(ctx, &mut ifb, expr_id)?;
        bind_irrefutable_pattern(ctx, &mut ifb, pat_id, bv, zero_span)?;
    }
    let fwd_vals = entry
        .get(2_usize.saturating_add(declared_rt)..)
        .unwrap_or_default();
    let ext_arg_sets =
        evaluate_external_inherit_args(ctx, &mut ifb, &lin.external_inherits, fwd_vals)?;
    emit_external_parent_cinits(
        &mut ifb,
        self_obj,
        Some(delta_i),
        (&lin.external_inherits, &plan.ext_deltas),
        &ext_arg_sets,
    );
    let slots = &plan.ivar_slots;
    let inits = &lin.initializers;
    run_local_object_initializers(
        ctx,
        &mut ifb,
        self_obj,
        Some(delta_i),
        slots,
        lin.self_pat,
        inits,
    )?;
    let u = ifb.hloml().const_unit();
    let ret = ifb.hloml().ensure_val(u);
    ifb.func_return(&[ret]);
    ctx.module_builder.add_function(ifb.finish());
    saved.restore(ctx);
    Ok(init_sym)
}

/// Rebinds `saved.captures` inside `@<Unit>__cprep_*` / `@<Unit>__cinit_*` by projecting any captured
/// module-level values from `@olang_global_<Unit>_<root_slot>`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active helper [`FunctionBuilder`].
/// * `saved` - Enclosing [`SavedScope`] of the class declaration.
/// * `qual_label` - Dot-separated class path within the unit (`"cls"` or `"Sub.cls"`).
pub(super) fn reload_class_outer_caps_from_global(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    saved: &SavedScope,
    qual_label: &str,
) {
    if saved.captures.is_empty() {
        saved.enter_sub_fn(ctx, &[]);
        return;
    }
    let unit_sym = sanitize_symbol(&ctx.typed.unit_name);
    let mut parts = qual_label.split('.');
    let root_slot = parts.next().unwrap_or(qual_label);
    let gsym = format!("olang_global_{unit_sym}_{}", sanitize_symbol(root_slot));
    let mut cur_val = fb.hloml().external_call(
        &gsym,
        AttrFlag::Disabled,
        &[],
        MlirType::Hloml(HlomlType::Val),
    );
    let mut cur_sid_opt = ctx.typed.sig_body.modules.get(root_slot).map(|m| m.sig_id);
    for seg in parts {
        let mut slot_pos = 0_usize;
        if let Some(sid) = cur_sid_opt {
            let names = extract_sem_sig_slot_names(&ctx.typed.arena, sid);
            slot_pos = names.iter().position(|s| s == seg).unwrap_or(0);
            cur_sid_opt = match ctx.typed.arena.get_sig(sid) {
                Ok(SemSig::Structure(sb)) => sb.modules.get(seg).map(|m| m.sig_id),
                Ok(SemSig::Functor { .. }) | Err(_) => None,
            };
        }
        let mod_v = fb
            .hloml()
            .coerce_to(cur_val, MlirType::Hloml(HlomlType::Module));
        let idx = fb.hloml().const_int(i64::try_from(slot_pos).unwrap_or(0));
        cur_val = fb
            .hloml()
            .unpack_module(mod_v, idx, MlirType::Hloml(HlomlType::Val));
    }
    let mut reloaded = Vec::with_capacity(saved.captures.len());
    for (idx, (_, orig_v)) in saved.captures.iter().enumerate() {
        let fld_idx = fb
            .hloml()
            .const_int(i64::try_from(idx.saturating_add(2)).unwrap_or(2));
        reloaded.push(fb.hloml().project_field(cur_val, fld_idx, orig_v.ty));
    }
    saved.enter_sub_fn(ctx, &reloaded);
}
