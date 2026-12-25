// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Mutually recursive closure groups, cyclic data backpatching, multi-arity uncurrying, and labeled commutation.

use super::free_vars::{scan_arms_free_vars, scan_expr_free_vars, scan_params_free_vars};
use super::{
    ClosureParamSpec, SavedScope, bind_runtime_func_params, classify_direct_params,
    extract_param_specs, has_runtime_func_params, is_nolabel, peel_let_rhs_expr,
    runtime_param_types, semantic_param_types, single_pat_var_name,
};
use crate::LowerCtx;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::compute_tag_hash_i64;
use crate::lower_expr;
use crate::ocmx_lower::DirectEntryEligibility;
use crate::ocmx_lower::ZeroCapFn;
use crate::ocmx_lower::resolve_zero_cap_fn;
use crate::pattern_compile::ScrutineeSpec;
use crate::pattern_compile::compile_value_arms;
use crate::try_lower_builtin_call;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ParamLabel;
use olang_types::compiler::ExprId;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use olang_types::compiler::LowerIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeSet;

/// Lowers `let rec b1 and b2` using `hloml.make_rec_closures` for functions and backpatching for constructive cycles.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `bindings` - Recursive [`LetBinding`] slice.
///
/// # Returns
/// Exported variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub(super) fn lower_rec_let_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bindings: &[LetBinding],
) -> OlangResult<Vec<String>> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(tmc_exported) = crate::tmc_lower::try_lower_tmc_rec_group(ctx, fb, bindings)? {
        return Ok(tmc_exported);
    }
    let mut fn_entries: Vec<(String, Vec<FuncParam>, ExprId)> = Vec::new();
    let mut fn_cases_entries: Vec<(String, Vec<MatchArm>)> = Vec::new();
    let mut data_entries: Vec<(String, ExprId)> = Vec::new();

    for b in bindings {
        let name = single_pat_var_name(ctx.ast, b.pat).unwrap_or_else(|| String::from("_rec"));
        if has_runtime_func_params(&b.params) {
            ctx.fn_params
                .insert(name.clone(), extract_param_specs(&b.params));
            fn_entries.push((name, b.params.clone(), b.expr));
        } else {
            let unwrapped_rhs = peel_let_rhs_expr(ctx.ast, b.expr);
            match &ctx.ast.get(unwrapped_rhs)?.kind {
                Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
                    ctx.fn_params
                        .insert(name.clone(), extract_param_specs(params));
                    fn_entries.push((name, params.clone(), *body));
                }
                Expr::Function(FunctionExpr::Cases(arms)) => {
                    fn_cases_entries.push((name, arms.clone()));
                }
                Expr::Ident(_)
                | Expr::Constant(_)
                | Expr::Let { .. }
                | Expr::LetOp { .. }
                | Expr::LetLocalItem { .. }
                | Expr::Apply { .. }
                | Expr::Match { .. }
                | Expr::Try { .. }
                | Expr::Tuple(_)
                | Expr::Construct { .. }
                | Expr::PolyVariant { .. }
                | Expr::Record { .. }
                | Expr::Field { .. }
                | Expr::SetField { .. }
                | Expr::Index { .. }
                | Expr::AtomicLoc { .. }
                | Expr::Array { .. }
                | Expr::IfThenElse { .. }
                | Expr::Sequence { .. }
                | Expr::While { .. }
                | Expr::For { .. }
                | Expr::Constraint { .. }
                | Expr::Coerce { .. }
                | Expr::SendMethod { .. }
                | Expr::NewInstance(_)
                | Expr::SetInstVar { .. }
                | Expr::CloneObject(_)
                | Expr::ImmediateObject(_)
                | Expr::PackModule { .. }
                | Expr::Assert(_)
                | Expr::Lazy(_)
                | Expr::Extension { .. }
                | Expr::Attributed { .. } => data_entries.push((name, b.expr)),
            }
        }
    }

    let mut exported = Vec::new();
    if !fn_entries.is_empty() || !fn_cases_entries.is_empty() {
        emit_rec_function_group(ctx, fb, &fn_entries, &fn_cases_entries, &mut exported)?;
    }

    let mut placeholders = Vec::with_capacity(data_entries.len());
    for (dname, dexpr) in &data_entries {
        let ph = alloc_cyclic_data_placeholder(ctx, fb, *dexpr)?;
        ctx.val_env.insert(dname.clone(), ph);
        exported.push(dname.clone());
        placeholders.push((ph, *dexpr));
    }
    for (ph, dexpr) in placeholders {
        backpatch_cyclic_data_rhs(ctx, fb, ph, dexpr)?;
    }
    Ok(exported)
}

/// Pre-computed signature metadata for a member of a `let rec` function group.
#[derive(Clone)]
pub(super) struct RecPeerProto {
    /// Source binding name.
    pub(super) name: String,
    /// Lifted `func.func` symbol name.
    pub(super) sym: String,
    /// Ordered leading `?opt` parameter label names.
    pub(super) leading_opt_labels: Vec<String>,
    /// Concrete semantic parameter [`MlirType`]s for `$unboxed` worker synthesis.
    pub(super) sem_param_tys: Vec<MlirType>,
    /// Runtime parameter arity (`>= 1`).
    pub(super) arity: usize,
    /// Lifted return [`MlirType`].
    pub(super) ret_ty: MlirType,
    /// Direct-entry `.ocmx` and `func.call` eligibility.
    pub(super) eligibility: DirectEntryEligibility,
}

/// Emits `hloml.make_rec_closures` for a mutually recursive group of `fun` and `function` definitions.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_entries` - `(name, params, body)` slice.
/// * `fn_cases_entries` - `(name, arms)` slice.
/// * `exported` - Output exported variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
pub(super) fn emit_rec_function_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_entries: &[(String, Vec<FuncParam>, ExprId)],
    fn_cases_entries: &[(String, Vec<MatchArm>)],
    exported: &mut Vec<String>,
) -> OlangResult<()> {
    let mut peer_names: Vec<String> = fn_entries.iter().map(|(n, _, _)| n.clone()).collect();
    peer_names.extend(fn_cases_entries.iter().map(|(n, _)| n.clone()));
    let peer_set: BTreeSet<String> = peer_names.iter().cloned().collect();

    let mut shared_free = BTreeSet::new();
    for (_, params, body) in fn_entries {
        let mut bset = peer_set.clone();
        scan_params_free_vars(ctx.ast, params, &mut bset, &mut shared_free)?;
        scan_expr_free_vars(ctx.ast, *body, &mut bset, &mut shared_free)?;
    }
    for (_, arms) in fn_cases_entries {
        scan_arms_free_vars(ctx.ast, arms, &peer_set, &mut shared_free)?;
    }

    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut protos = Vec::with_capacity(peer_names.len());
    for (fname, params, body) in fn_entries {
        let sym = ctx.fresh_symbol(&format!("rec_{fname}"));
        let eff_tys = runtime_param_types(params);
        let sem_tys = semantic_param_types(ctx, params);
        let (leading_opt_labels, mut eligibility) = classify_direct_params(params);
        if params.iter().any(|p| matches!(p, FuncParam::Module { .. })) {
            eligibility = DirectEntryEligibility::Ineligible;
        }
        protos.push(RecPeerProto {
            name: fname.clone(),
            sym,
            leading_opt_labels,
            sem_param_tys: sem_tys,
            arity: eff_tys.len(),
            ret_ty: ctx.expr_mlir_type(*body),
            eligibility,
        });
    }
    for (fname, arms) in fn_cases_entries {
        let sym = ctx.fresh_symbol(&format!("rec_cases_{fname}"));
        let sem_scrut_ty = arms
            .iter()
            .find_map(|a| ctx.typed.pat_types.get(&a.pat).copied())
            .map_or(v_ty, |sty| crate::lower_type_id(&ctx.typed.arena, sty));
        let ret_ty = arms
            .iter()
            .find_map(|a| match a.rhs {
                MatchRhs::Expr(eid) => Some(ctx.expr_mlir_type(eid)),
                MatchRhs::RefutationDot => None,
            })
            .unwrap_or(v_ty);
        protos.push(RecPeerProto {
            name: fname.clone(),
            sym,
            leading_opt_labels: Vec::new(),
            sem_param_tys: vec![sem_scrut_ty],
            arity: 1,
            ret_ty,
            eligibility: DirectEntryEligibility::Eligible,
        });
    }

    let saved = SavedScope::capture(ctx, Some(&shared_free));
    let outer_caps = saved.outer_capture_vals();
    let lifted_syms: Vec<String> = protos.iter().map(|p| p.sym.clone()).collect();
    let mut member_specs = Vec::with_capacity(protos.len());
    for ((_, params, body), proto) in fn_entries.iter().zip(protos.iter()) {
        member_specs.push(compile_rec_param_member(
            ctx, &saved, &protos, &proto.sym, params, *body,
        )?);
    }
    for ((_, arms), proto) in fn_cases_entries
        .iter()
        .zip(protos.iter().skip(fn_entries.len()))
    {
        member_specs.push(compile_rec_cases_member(
            ctx,
            &saved,
            &protos,
            &proto.sym,
            proto.ret_ty,
            arms,
        )?);
    }
    saved.restore(ctx);

    let single_direct_rec =
        maybe_register_single_direct_rec(ctx, &protos, &member_specs, &outer_caps);

    let rec_closures = fb.hloml().make_rec_closures(&lifted_syms, &outer_caps);
    for (fname, &cl_val) in peer_names.iter().zip(rec_closures.iter()) {
        ctx.val_env.insert(fname.clone(), cl_val);
        exported.push(fname.clone());
    }
    if let Some((rname, mut z)) = single_direct_rec {
        z.defining_ssa_id = ctx.val_env.get(&rname).map(|v| v.id);
        if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
            let qual_key = format!("{}.{rname}", ctx.active_mod_prefix.join("."));
            ctx.nested_zero_cap_fns.insert(qual_key, z.clone());
        }
        ctx.zero_cap_fns.insert(rname, z);
    }
    Ok(())
}

/// Synthesizes and registers a `%self_cl`-free direct helper for eligible single-member `let rec` groups.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `protos` - Group [`RecPeerProto`] descriptors.
/// * `member_specs` - Lifted [`FunctionSpec`]s parallel to `protos`.
/// * `outer_caps` - Captured outer environment values.
///
/// # Returns
/// Optional `(name, ZeroCapFn)` when `%self_cl` does not escape.
pub(super) fn maybe_register_single_direct_rec(
    ctx: &mut LowerCtx<'_>,
    protos: &[RecPeerProto],
    member_specs: &[FunctionSpec],
    outer_caps: &[SsaVal],
) -> Option<(String, ZeroCapFn)> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        if let ([proto], [rec_spec]) = (protos, member_specs)
            && outer_caps.is_empty()
            && proto.eligibility == DirectEntryEligibility::Eligible
        {
            let direct_sym = format!("{}_direct", proto.sym);
            crate::ocmx_lower::try_synthesize_direct_rec_fn(rec_spec, &direct_sym).map(|dspec| {
                let param_tys = dspec.arg_types.clone();
                let worker_sym = format!("{direct_sym}$unboxed");
                let unboxed_worker = if let Some((worker_spec, wrapper_spec)) =
                    crate::ocmx_lower::try_build_unboxed_worker_spec(
                        &dspec,
                        &worker_sym,
                        &proto.sem_param_tys,
                        SymbolVisibility::Private,
                    ) {
                    let wtys = worker_spec.arg_types.clone();
                    ctx.module_builder.add_function(worker_spec);
                    ctx.module_builder.add_function(wrapper_spec);
                    Some((worker_sym, wtys))
                } else {
                    ctx.module_builder.add_function(dspec);
                    None
                };
                (
                    proto.name.clone(),
                    ZeroCapFn {
                        sym: direct_sym,
                        leading_opt_labels: proto.leading_opt_labels.clone(),
                        semantic_param_tys: proto.sem_param_tys.clone(),
                        param_tys,
                        ret_ty: proto.ret_ty,
                        eligibility: DirectEntryEligibility::Eligible,
                        defining_ssa_id: None,
                        unboxed_worker,
                    },
                )
            })
        } else {
            None
        }
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        if let Some(proto) = protos.first() {
            let _ = &proto.sem_param_tys;
        }
        let _ = (ctx, member_specs, outer_caps);
        None
    }
}

/// Registers mutually recursive [`crate::DirectRecPeer`] entries for the active lifted member body.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `entry` - Lifted function entry block [`SsaVal`] arguments.
pub(super) fn bind_rec_peers_in_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    entry: &[SsaVal],
) {
    let cursor = saved.captures.len().saturating_add(protos.len());
    let prefix_args: Vec<SsaVal> = entry.iter().take(cursor).copied().collect();
    ctx.rec_peers.clear();
    for (proto, &pv) in protos.iter().zip(entry.iter().skip(saved.captures.len())) {
        ctx.val_env.insert(proto.name.clone(), pv);
        if proto.eligibility == DirectEntryEligibility::Eligible
            && proto.leading_opt_labels.is_empty()
        {
            ctx.rec_peers.insert(
                proto.name.clone(),
                crate::DirectRecPeer {
                    sym: proto.sym.clone(),
                    prefix_args: prefix_args.clone(),
                    arity: proto.arity,
                    ret_ty: proto.ret_ty,
                },
            );
        }
    }
}

/// Compiles one parameterized member function of a `make_rec_closures` group.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `sym` - Pre-minted function symbol name.
/// * `params` - Formal [`FuncParam`]s.
/// * `body_id` - Body [`ExprId`].
///
/// # Returns
/// Completed member [`olang_mlir::builder::FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub(super) fn compile_rec_param_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    sym: &str,
    params: &[FuncParam],
    body_id: ExprId,
) -> OlangResult<FunctionSpec> {
    let eff_tys = runtime_param_types(params);
    let mut arg_tys: Vec<MlirType> = saved.captures.iter().map(|(_, v)| v.ty).collect();
    for _ in protos {
        arg_tys.push(MlirType::Hloml(HlomlType::Closure));
    }
    arg_tys.extend_from_slice(&eff_tys);

    let ret_ty = ctx.expr_mlir_type(body_id);
    let mut sub_fb = FunctionBuilder::new(sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let cursor = saved.captures.len().saturating_add(protos.len());
    bind_rec_peers_in_member(ctx, saved, protos, &entry);
    let body_span = ctx.ast.get(body_id)?.span;
    bind_runtime_func_params(ctx, &mut sub_fb, params, &entry, cursor, body_span)?;
    let out = lower_expr(ctx, &mut sub_fb, body_id)?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    let spec = sub_fb.finish();
    ctx.register_finished_fn(spec.clone(), body_span);
    Ok(spec)
}

/// Compiles one `function | arms` member of a `make_rec_closures` group.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `sym` - Pre-minted function symbol name.
/// * `ret_ty` - Member return [`MlirType`].
/// * `arms` - [`MatchArm`] slice.
///
/// # Returns
/// Completed member [`olang_mlir::builder::FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
pub(super) fn compile_rec_cases_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    sym: &str,
    ret_ty: MlirType,
    arms: &[MatchArm],
) -> OlangResult<FunctionSpec> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = saved.captures.iter().map(|(_, v)| v.ty).collect();
    for _ in protos {
        arg_tys.push(MlirType::Hloml(HlomlType::Closure));
    }
    arg_tys.push(v_ty);
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let span = arms.first().map_or(zero_span, |a| a.span);

    let mut sub_fb = FunctionBuilder::new(sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    bind_rec_peers_in_member(ctx, saved, protos, &entry);
    let scrut = entry.last().copied().unwrap_or(SsaVal { id: 0, ty: v_ty });
    let out = compile_value_arms(
        ctx,
        &mut sub_fb,
        ScrutineeSpec {
            val: scrut,
            sem_ty: None,
        },
        arms,
        ret_ty,
        span,
    )?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    let spec = sub_fb.finish();
    ctx.register_finished_fn(spec.clone(), span);
    Ok(spec)
}

/// Pre-allocates a dummy heap block matching the shape of a constructive `let rec` data definition.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Constructive RHS [`ExprId`].
///
/// # Returns
/// Placeholder block [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn alloc_cyclic_data_placeholder(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
) -> OlangResult<SsaVal> {
    let dummy = fb.hloml().const_int(0);
    let node = ctx.ast.get(expr_id)?;
    match &node.kind {
        Expr::Construct {
            ctor: ConstructorHead::Cons(_, _),
            ..
        } => {
            let z = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(z, &[dummy, dummy]))
        }
        Expr::Tuple(items) => {
            let slots = vec![dummy; items.len().max(1)];
            Ok(fb.hloml().construct_tuple(&slots))
        }
        Expr::Record { fields, .. } => {
            let slots = vec![dummy; fields.len().max(1)];
            Ok(fb.hloml().construct_record(&slots))
        }
        Expr::Construct { .. }
        | Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => {
            let z = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(z, &[dummy]))
        }
    }
}

/// Evaluates the constructive `let rec` RHS and backpatches `placeholder` fields via `hloml.mutate_field`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `placeholder` - Pre-allocated placeholder [`SsaVal`].
/// * `expr_id` - Constructive RHS [`ExprId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on RHS lowering failure.
pub(super) fn backpatch_cyclic_data_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    placeholder: SsaVal,
    expr_id: ExprId,
) -> OlangResult<()> {
    let built = lower_expr(ctx, fb, expr_id)?;
    let slot_count: usize = match &ctx.ast.get(expr_id)?.kind {
        Expr::Construct {
            ctor: ConstructorHead::Cons(_, _),
            ..
        } => 2,
        Expr::Tuple(items) => items.len().max(1),
        Expr::Record { fields, .. } => fields.len().max(1),
        Expr::Construct { .. }
        | Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => 1,
    };
    for pos in 0..slot_count {
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        let val = fb
            .hloml()
            .project_field(built, idx, MlirType::Hloml(HlomlType::Val));
        let _ = fb.hloml().mutate_field(placeholder, idx, val);
    }
    Ok(())
}

/// Evaluates `args` in OCaml right-to-left order while returning them in positional call order.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `args` - Call-site [`CallArg`] slice.
///
/// # Returns
/// Evaluated [`SsaVal`]s ordered `0..args.len()`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(crate) fn lower_call_args_rtl(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    args: &[CallArg],
) -> OlangResult<Vec<SsaVal>> {
    let mut rev_vals = Vec::with_capacity(args.len());
    for a in args.iter().rev() {
        rev_vals.push(lower_call_arg_val(ctx, fb, a)?);
    }
    rev_vals.reverse();
    Ok(rev_vals)
}

/// Lowers `func args...` function, method, labeled/optional, or direct recursive peer applications.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `func_id` - Callee [`ExprId`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected return [`MlirType`].
///
/// # Returns
/// Application result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn apply_expression(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    func_id: ExprId,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    if let Some(direct) = try_lower_builtin_call(ctx, fb, call_expr_id, func_id, args, expected_ty)?
    {
        return Ok(direct);
    }
    let mut unwrapped_func = func_id;
    while let Expr::Attributed { expr, .. }
    | Expr::Constraint { expr, .. }
    | Expr::Coerce { expr, .. } = &ctx.ast.get(unwrapped_func)?.kind
    {
        unwrapped_func = *expr;
    }
    let func_kind = ctx.ast.get(unwrapped_func)?.kind.clone();
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Expr::SendMethod { recv, method_name } = func_kind {
        return lower_send_method_application(ctx, fb, recv, &method_name, args, expected_ty);
    }
    if let Expr::Ident(qid) = func_kind
        && let Some(res) = try_lower_ident_application(ctx, fb, func_id, &qid, args, expected_ty)?
    {
        return Ok(res);
    }

    if let Some(sem_specs) = extract_sem_arrow_specs(ctx, func_id) {
        return lower_commuted_application(ctx, fb, func_id, &sem_specs, args, expected_ty);
    }

    if args.iter().all(|a| is_nolabel(&a.label))
        && let Some((root_func_id, combined_args)) =
            try_flatten_nested_closure_apply(ctx, unwrapped_func, args)?
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, &combined_args)?;
        let callee_val = lower_expr(ctx, fb, root_func_id)?;
        return Ok(fb.hloml().apply(callee_val, &arg_vals, expected_ty));
    }

    let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
    let callee_val = lower_expr(ctx, fb, func_id)?;
    Ok(fb.hloml().apply(callee_val, &arg_vals, expected_ty))
}

/// Attempts direct `.ocmx`, recursive-peer, 0-capture, or labeled commutation dispatch for `Expr::Ident` callees.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `func_id` - Callee [`ExprId`].
/// * `qid` - Callee [`olang_syntax::ast::QualIdent`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if handled directly, or `Ok(None)` to fall back to closure application.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(super) fn try_lower_ident_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    func_id: ExprId,
    qid: &olang_syntax::ast::QualIdent<olang_syntax::ast::ValueName>,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let key = value_name_str(&qid.name);
    if let Some(mp) = &qid.module_path {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            return crate::ocmx_lower::try_lower_cross_module_ocmx_call(
                ctx,
                fb,
                mp,
                &key,
                args,
                expected_ty,
            );
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            let _ = mp;
            return Ok(None);
        }
    }
    if let Some(peer) = ctx.rec_peers.get(&key).cloned()
        && args.len() == peer.arity
        && args.iter().all(|a| is_nolabel(&a.label))
        && ctx
            .val_env
            .get(&key)
            .is_some_and(|v| usize::try_from(v.id).unwrap_or(usize::MAX) < peer.prefix_args.len())
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
        let v_ty = MlirType::Hloml(HlomlType::Val);
        let mut full_args =
            Vec::with_capacity(peer.prefix_args.len().saturating_add(arg_vals.len()));
        full_args.extend_from_slice(&peer.prefix_args);
        for av in arg_vals {
            full_args.push(fb.hloml().coerce_to(av, v_ty));
        }
        let raw = fb.func_call(&peer.sym, &full_args, peer.ret_ty);
        return Ok(Some(fb.hloml().coerce_to(raw, expected_ty)));
    }
    if let Some(z) = resolve_zero_cap_fn(ctx, &key).cloned()
        && z.eligibility == DirectEntryEligibility::Eligible
        && args.iter().all(|a| is_nolabel(&a.label))
        && (z.leading_opt_labels.is_empty() && args.len() == z.param_tys.len()
            || !z.leading_opt_labels.is_empty()
                && z.leading_opt_labels.len().saturating_add(args.len()) == z.param_tys.len())
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
        let omitted = z.param_tys.len().saturating_sub(arg_vals.len());
        let mut full_vals = Vec::with_capacity(z.param_tys.len());
        for _ in 0..omitted {
            full_vals.push(fb.hloml().const_int(0));
        }
        full_vals.extend(arg_vals);
        let (target_sym, target_ptys) = z
            .unboxed_worker
            .as_ref()
            .map_or((z.sym.as_str(), z.param_tys.as_slice()), |(wsym, wtys)| {
                (wsym.as_str(), wtys.as_slice())
            });
        let mut coerced_args = Vec::with_capacity(full_vals.len());
        for (av, &pty) in full_vals.into_iter().zip(target_ptys.iter()) {
            coerced_args.push(fb.hloml().coerce_to(av, pty));
        }
        let raw = fb.func_call(target_sym, &coerced_args, z.ret_ty);
        return Ok(Some(fb.hloml().coerce_to(raw, expected_ty)));
    }
    if let Some(param_specs) = ctx.fn_params.get(&key).cloned() {
        return lower_commuted_application(ctx, fb, func_id, &param_specs, args, expected_ty)
            .map(Some);
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let shadowed = ctx.val_env.contains_key(&key)
            || ctx
                .active_self
                .as_ref()
                .is_some_and(|s| s.ivar_slots.contains_key(&key));
        if !shadowed && ctx.typed.external_modules.contains_key("Stdlib") {
            return crate::ocmx_lower::try_lower_unit_ocmx_call(
                ctx,
                fb,
                "Stdlib",
                &key,
                args,
                expected_ty,
            );
        }
    }
    Ok(None)
}

/// Flattens chained positional `((f a0) a1) ... ak` applications over a dynamic closure callee into
/// `(f, [a0, a1, ..., ak])` so a single variadic `hloml.apply` is emitted.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `cur_func` - Unwrapped inner callee [`ExprId`].
/// * `outer_args` - Outermost positional [`CallArg`] slice.
///
/// # Returns
/// `Ok(Some((root_callee, combined_args)))` when at least one inner positional closure application was peeled.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn try_flatten_nested_closure_apply(
    ctx: &LowerCtx<'_>,
    mut cur_func: ExprId,
    outer_args: &[CallArg],
) -> OlangResult<Option<(ExprId, Vec<CallArg>)>> {
    let mut segments: Vec<Vec<CallArg>> = Vec::new();
    while let Expr::Apply { func, args } = &ctx.ast.get(cur_func)?.kind {
        if args.iter().any(|a| !is_nolabel(&a.label))
            || extract_sem_arrow_specs(ctx, *func).is_some()
        {
            break;
        }
        let mut next = *func;
        while let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &ctx.ast.get(next)?.kind
        {
            next = *expr;
        }
        let can_peel = match &ctx.ast.get(next)?.kind {
            Expr::Apply { .. } => true,
            Expr::Ident(qid) => qid.module_path.as_ref().map_or_else(
                || {
                    let key = value_name_str(&qid.name);
                    ctx.val_env.contains_key(&key)
                        && !ctx.rec_peers.contains_key(&key)
                        && resolve_zero_cap_fn(ctx, &key).is_none()
                },
                |mp| {
                    let flat = crate::format_mod_path_flat(mp);
                    let root = flat.split('.').next().unwrap_or(flat.as_str());
                    ctx.mod_env.contains_key(root)
                },
            ),
            Expr::Constant(_)
            | Expr::Let { .. }
            | Expr::LetOp { .. }
            | Expr::LetLocalItem { .. }
            | Expr::Function(_)
            | Expr::Match { .. }
            | Expr::Try { .. }
            | Expr::Tuple(_)
            | Expr::Construct { .. }
            | Expr::PolyVariant { .. }
            | Expr::Record { .. }
            | Expr::Field { .. }
            | Expr::SetField { .. }
            | Expr::Array { .. }
            | Expr::Index { .. }
            | Expr::AtomicLoc { .. }
            | Expr::IfThenElse { .. }
            | Expr::Sequence { .. }
            | Expr::While { .. }
            | Expr::For { .. }
            | Expr::Constraint { .. }
            | Expr::Coerce { .. }
            | Expr::SendMethod { .. }
            | Expr::NewInstance(_)
            | Expr::SetInstVar { .. }
            | Expr::CloneObject(_)
            | Expr::ImmediateObject(_)
            | Expr::PackModule { .. }
            | Expr::Assert(_)
            | Expr::Lazy(_)
            | Expr::Extension { .. }
            | Expr::Attributed { .. } => false,
        };
        if !can_peel {
            break;
        }
        segments.push(args.clone());
        cur_func = next;
    }
    if segments.is_empty() {
        return Ok(None);
    }
    let mut combined = Vec::new();
    for seg in segments.into_iter().rev() {
        combined.extend(seg);
    }
    combined.extend_from_slice(outer_args);
    Ok(Some((cur_func, combined)))
}

/// Lowers an applied object/super method send (`obj#meth a0 ...`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `recv` - Receiver [`ExprId`].
/// * `method_name` - Method [`LowerIdent`].
/// * `args` - Call arguments.
/// * `expected_ty` - Result [`MlirType`].
///
/// # Returns
/// Method send result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on receiver or argument lowering failure.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) fn lower_send_method_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    recv: ExprId,
    method_name: &LowerIdent,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
    if let Expr::Ident(q) = &ctx.ast.get(recv)?.kind.clone()
        && q.module_path.is_none()
        && let Some(self_ctx) = &ctx.active_self
    {
        let recv_name = value_name_str(&q.name);
        if !ctx.val_env.contains_key(&recv_name) {
            let super_key = format!("{recv_name}#{}", method_name.as_str());
            let tag = fb.hloml().const_int(compute_tag_hash_i64(&super_key));
            return Ok(fb
                .hloml()
                .send_method(self_ctx.self_obj, tag, &arg_vals, expected_ty));
        }
    }
    let recv_val = lower_expr(ctx, fb, recv)?;
    let tag = fb
        .hloml()
        .const_int(compute_tag_hash_i64(method_name.as_str()));
    Ok(fb
        .hloml()
        .send_method(recv_val, tag, &arg_vals, expected_ty))
}

/// Extracts [`ClosureParamSpec`]s from `ctx.typed.expr_types[func_id]` when the callee's semantic
/// arrow signature contains at least one `~lbl` or `?opt` parameter.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `func_id` - Callee expression [`ExprId`].
///
/// # Returns
/// Optional [`ClosureParamSpec`] vector when labeled/optional parameters are present.
pub(super) fn extract_sem_arrow_specs(
    ctx: &LowerCtx<'_>,
    func_id: ExprId,
) -> Option<Vec<ClosureParamSpec>> {
    let mut cur = *ctx.typed.expr_types.get(&func_id)?;
    let mut specs = Vec::new();
    let mut has_labeled_or_opt = false;
    while let Ok(root) = ctx.typed.arena.repr(cur) {
        match ctx.typed.arena.get(root) {
            Ok(olang_sema::types::Ty::Arrow {
                label, codomain, ..
            }) => {
                if !matches!(label, ParamLabel::Nolabel) {
                    has_labeled_or_opt = true;
                }
                let has_def = if matches!(label, ParamLabel::Optional(_)) {
                    AttrFlag::Enabled
                } else {
                    AttrFlag::Disabled
                };
                specs.push(ClosureParamSpec {
                    label: label.clone(),
                    has_default: has_def,
                });
                cur = *codomain;
            }
            Ok(olang_sema::types::Ty::ModArrow { codomain, .. }) => {
                specs.push(ClosureParamSpec {
                    label: ParamLabel::Nolabel,
                    has_default: AttrFlag::Disabled,
                });
                cur = *codomain;
            }
            _ => break,
        }
    }
    has_labeled_or_opt.then_some(specs)
}

/// Lowers a single [`CallArg`] (supporting OCaml 5.5 `(module M)` `PackModule` dictionary arguments).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - Call-site [`CallArg`].
///
/// # Returns
/// Evaluated [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on expression lowering failure.
pub(super) fn lower_call_arg_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arg: &CallArg,
) -> OlangResult<SsaVal> {
    if let Expr::PackModule { expr, sig_ty } = ctx.ast.get(arg.expr)?.kind.clone() {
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

/// Commutes `~lbl`/`?opt` call arguments into formal declaration order, synthesizing option/eta wrappers.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `func_id` - Callee [`ExprId`].
/// * `specs` - Formal [`ClosureParamSpec`] slice.
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Application or partial-commutation closure [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(super) fn lower_commuted_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    func_id: ExprId,
    specs: &[ClosureParamSpec],
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let vals = lower_call_args_rtl(ctx, fb, args)?;
    let callee_val = lower_expr(ctx, fb, func_id)?;
    let evaluated: Vec<(ParamLabel, SsaVal)> = args
        .iter()
        .zip(vals)
        .map(|(a, v)| (a.label.clone(), v))
        .collect();
    let mut consumed = BTreeSet::new();

    let has_unlabeled = args.iter().any(|a| is_nolabel(&a.label));
    let mut ordered_slots: Vec<Option<SsaVal>> = Vec::with_capacity(specs.len());

    for pspec in specs {
        let matched = match_call_slot(fb, pspec, &evaluated, &mut consumed, has_unlabeled);
        ordered_slots.push(matched);
    }

    let mut extra_args = Vec::new();
    for (idx, (_, val)) in evaluated.iter().enumerate() {
        if !consumed.contains(&idx) {
            extra_args.push(*val);
        }
    }

    if ordered_slots.iter().all(Option::is_some) {
        let mut call_vals: Vec<SsaVal> = ordered_slots.into_iter().flatten().collect();
        call_vals.extend(extra_args);
        return Ok(fb.hloml().apply(callee_val, &call_vals, expected_ty));
    }

    Ok(synthesize_partial_commutation_closure(
        ctx,
        fb,
        callee_val,
        &ordered_slots,
        expected_ty,
    ))
}

/// Resolves one formal [`ClosureParamSpec`] against unconsumed call-site arguments.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pspec` - Target [`ClosureParamSpec`].
/// * `evaluated` - Evaluated `(ParamLabel, SsaVal)` call arguments.
/// * `consumed` - Mutable set of consumed call-site argument indices.
/// * `has_unlabeled` - Whether any unlabeled argument is present at this call site.
///
/// # Returns
/// `Some(val)` when filled (or defaulted), or `None` when still awaiting partial application.
pub(crate) fn match_call_slot(
    fb: &mut FunctionBuilder,
    pspec: &ClosureParamSpec,
    evaluated: &[(ParamLabel, SsaVal)],
    consumed: &mut BTreeSet<usize>,
    has_unlabeled: bool,
) -> Option<SsaVal> {
    match &pspec.label {
        ParamLabel::Nolabel => {
            let (idx, (_, val)) = evaluated
                .iter()
                .enumerate()
                .find(|(i, (lbl, _))| !consumed.contains(i) && is_nolabel(lbl))?;
            let _ = consumed.insert(idx);
            Some(*val)
        }
        ParamLabel::Labeled(target) => {
            let (idx, (_, val)) = evaluated.iter().enumerate().find(|(i, (lbl, _))| {
                !consumed.contains(i)
                    && match lbl {
                        ParamLabel::Labeled(l) => l.as_str() == target.as_str(),
                        ParamLabel::Nolabel | ParamLabel::Optional(_) => false,
                    }
            })?;
            let _ = consumed.insert(idx);
            Some(*val)
        }
        ParamLabel::Optional(target) => {
            if let Some((idx, (lbl, val))) = evaluated.iter().enumerate().find(|(i, (lbl, _))| {
                !consumed.contains(i)
                    && match lbl {
                        ParamLabel::Labeled(l) | ParamLabel::Optional(l) => {
                            l.as_str() == target.as_str()
                        }
                        ParamLabel::Nolabel => false,
                    }
            }) {
                let _ = consumed.insert(idx);
                let is_labeled = match lbl {
                    ParamLabel::Labeled(_) => true,
                    ParamLabel::Nolabel | ParamLabel::Optional(_) => false,
                };
                if is_labeled {
                    let zero = fb.hloml().const_int(0);
                    return Some(fb.hloml().construct_adt(zero, &[*val]));
                }
                return Some(*val);
            }
            if has_unlabeled {
                let zero = fb.hloml().const_int(0);
                Some(fb.hloml().construct_adt(zero, &[]))
            } else {
                None
            }
        }
    }
}

/// Synthesizes an eta-wrapper closure capturing already-supplied labeled arguments and awaiting missing slots.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `callee_val` - Callee [`SsaVal`].
/// * `ordered_slots` - Filled (`Some`) and missing (`None`) formal slots.
/// * `expected_ty` - Expected closure [`MlirType`].
///
/// # Returns
/// Eta-commuted `!hloml.closure` [`SsaVal`].
pub(super) fn synthesize_partial_commutation_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    callee_val: SsaVal,
    ordered_slots: &[Option<SsaVal>],
    expected_ty: MlirType,
) -> SsaVal {
    let mut captures = vec![callee_val];
    for slot in ordered_slots.iter().flatten() {
        captures.push(*slot);
    }
    let missing_count = ordered_slots.iter().filter(|s| s.is_none()).count().max(1);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = captures.iter().map(|v| v.ty).collect();
    for _ in 0..missing_count {
        arg_tys.push(v_ty);
    }

    let sym = ctx.fresh_symbol("commute_eta");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[v_ty]);
    let entry = sub_fb.entry_args().to_vec();
    let fn_cap = entry.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Closure),
    });
    let mut cap_iter = entry.iter().skip(1).copied();
    let mut rem_iter = entry.iter().skip(captures.len()).copied();
    let mut full_args = Vec::with_capacity(ordered_slots.len());
    let fallback_v = SsaVal { id: 0, ty: v_ty };
    for slot in ordered_slots {
        let next_v = if slot.is_some() {
            cap_iter.next().unwrap_or(fallback_v)
        } else {
            rem_iter.next().unwrap_or(fallback_v)
        };
        full_args.push(next_v);
    }
    let res = sub_fb.hloml().apply(fn_cap, &full_args, v_ty);
    sub_fb.func_return(&[res]);
    ctx.module_builder.add_function(sub_fb.finish());

    let arity = i64::try_from(missing_count).unwrap_or(1);
    let cl = fb.hloml().make_closure(&sym, arity, &captures);
    fb.hloml().coerce_to(cl, expected_ty)
}
