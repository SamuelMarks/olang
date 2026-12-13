// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_mlir::builder::{BlockId, FunctionBuilder, HlomlCmpPred, HlomlType, MlirType, SsaVal};
use olang_sema::types::{GadtFlag, SemTypeKind, Ty, TypeId, UnboxedFlag, builtin_stamps};
use olang_syntax::ast::{
    AstArena, ClosedFlag, Constant, ConstructorHead, MatchArm, MatchRhs, Pattern, RecordPatField,
};
use olang_types::{
    compiler::{BoundsCheckMode, ExprId, LabelIdent, PatId},
    ocaml_abi::OcamlInt63,
    span::SourceSpan,
};

use crate::{
    CtorDesc, CtorFlavor, LowerCtx, closure_lower::lift_unary_closure, compute_tag_hash_i64,
    lower_constant, lower_expr, module_object_lower::bind_unpacked_module, parse_ocaml_int_lit,
    value_name_str,
};

/// Collected pattern bindings accumulated along one matched path.
#[derive(Clone, Debug, Default)]
pub struct PatBindings {
    /// Bound value identifiers (`name -> SsaVal`).
    pub vals: BTreeMap<String, SsaVal>,
    /// Bound unpacked first-class module identifiers (`ModName -> SsaVal`).
    pub mods: BTreeMap<String, SsaVal>,
}

/// Evaluates a scrutinee value paired with its optional semantic [`TypeId`].
#[derive(Clone, Copy, Debug)]
pub struct ScrutineeSpec {
    /// Evaluated scrutinee [`SsaVal`].
    pub val: SsaVal,
    /// Optional semantic [`TypeId`] (used for 5.4 open/reordered labeled tuple patterns).
    pub sem_ty: Option<TypeId>,
}

/// Partitioned match arm channels (`value`, `exception`, and OCaml 5.3 `effect`).
struct PartitionedArms {
    /// Standard value [`MatchArm`]s.
    val_arms: Vec<MatchArm>,
    /// `(inner_pat, arm)` exception-handler clauses.
    exn_arms: Vec<(PatId, MatchArm)>,
    /// `(eff_pat, cont_pat, arm)` OCaml 5.3 deep effect-handler clauses.
    eff_arms: Vec<(PatId, PatId, MatchArm)>,
    /// Joined result [`MlirType`].
    res_ty: MlirType,
    /// Span of the enclosing `match` expression.
    span: SourceSpan,
}

/// Collects sorted value variable names bound along `pat_id` (for free-var scanning & shared `Pattern::Or` joins).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - [`PatId`] to inspect.
/// * `out` - Accumulator set of bound variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid `PatId`.
pub fn collect_pattern_vars(
    ast: &AstArena,
    pat_id: PatId,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let node = ast.get(pat_id)?;
    match &node.kind {
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::PolyVariant { arg: None, .. } => {}
        Pattern::Var(v) => {
            let _ = out.insert(value_name_str(v));
        }
        Pattern::Alias { pat, alias } => {
            let _ = out.insert(alias.as_str().to_owned());
            collect_pattern_vars(ast, *pat, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, sub) in items {
                collect_pattern_vars(ast, *sub, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_pattern_vars(ast, *hd, out)?;
                collect_pattern_vars(ast, *tl, out)?;
            }
            if let Some(a) = arg {
                collect_pattern_vars(ast, *a, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. } => {
            collect_pattern_vars(ast, *a, out)?;
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat {
                    collect_pattern_vars(ast, sub, out)?;
                } else {
                    let _ = out.insert(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for &el in elems {
                collect_pattern_vars(ast, el, out)?;
            }
        }
        Pattern::Or { left, .. } => {
            collect_pattern_vars(ast, *left, out)?;
        }
        Pattern::Constraint { pat: inner, .. }
        | Pattern::Lazy(inner)
        | Pattern::Exception(inner)
        | Pattern::Open { pat: inner, .. } => {
            collect_pattern_vars(ast, *inner, out)?;
        }
        Pattern::Effect { eff_pat, cont_pat } => {
            collect_pattern_vars(ast, *eff_pat, out)?;
            collect_pattern_vars(ast, *cont_pat, out)?;
        }
    }
    Ok(())
}

/// Binds a `let` or parameter pattern `pat_id` against `scrutinee`, raising `Match_failure` if refutable and unmatched.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_id` - Bound [`PatId`].
/// * `scrutinee` - Evaluated RHS [`SsaVal`].
/// * `span` - Source [`SourceSpan`] for `Match_failure` payload.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern lowering fails.
pub fn bind_irrefutable_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_id: PatId,
    scrutinee: SsaVal,
    span: SourceSpan,
) -> OlangResult<()> {
    bind_pattern_with_sem_ty(
        ctx,
        fb,
        pat_id,
        ScrutineeSpec {
            val: scrutinee,
            sem_ty: None,
        },
        span,
    )
}

/// Binds a pattern with optional semantic scrutinee type (supporting 5.4 open labeled tuple `let (~y, ..) = e`).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_id` - Bound [`PatId`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `span` - Source [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern lowering fails.
pub fn bind_pattern_with_sem_ty(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_id: PatId,
    scrut: ScrutineeSpec,
    span: SourceSpan,
) -> OlangResult<()> {
    let mut unwrapped = pat_id;
    while let Pattern::Constraint { pat, .. } = &ctx.ast.get(unwrapped)?.kind {
        unwrapped = *pat;
    }
    match &ctx.ast.get(unwrapped)?.kind {
        Pattern::Any => return Ok(()),
        Pattern::Var(v) => {
            ctx.val_env.insert(value_name_str(v), scrut.val);
            return Ok(());
        }
        Pattern::Alias { .. }
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::Constraint { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::UnpackModule { .. }
        | Pattern::Open { .. } => {}
    }

    let (fail_blk, _) = fb.create_block(&[]);
    let mut bindings = PatBindings::default();
    compile_single_pattern(ctx, fb, pat_id, scrut, fail_blk, &mut bindings)?;

    let mut names = Vec::with_capacity(bindings.vals.len());
    let mut ok_vals = Vec::with_capacity(bindings.vals.len());
    let mut arg_tys = Vec::with_capacity(bindings.vals.len());
    for (k, v) in &bindings.vals {
        names.push(k.clone());
        ok_vals.push(*v);
        arg_tys.push(v.ty);
    }
    let (ok_blk, ok_args) = fb.create_block(&arg_tys);
    fb.cf_br(ok_blk, &ok_vals);

    fb.switch_to_block(fail_blk)?;
    let dummy_u = emit_match_failure(ctx, fb, span, MlirType::Hloml(HlomlType::Val));
    let mut fail_vals = Vec::with_capacity(arg_tys.len());
    for &ty in &arg_tys {
        fail_vals.push(fb.hloml().coerce_to(dummy_u, ty));
    }
    fb.cf_br(ok_blk, &fail_vals);

    fb.switch_to_block(ok_blk)?;
    for (k, v) in names.into_iter().zip(ok_args) {
        ctx.val_env.insert(k, v);
    }
    for (m, m_val) in &bindings.mods {
        bind_unpacked_module(ctx, m, *m_val);
    }
    Ok(())
}

/// Installs bound value and unpacked-module [`SsaVal`]s into `ctx`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `bindings` - [`PatBindings`] to install.
fn install_bindings(ctx: &mut LowerCtx<'_>, bindings: &PatBindings) {
    for (k, v) in &bindings.vals {
        ctx.val_env.insert(k.clone(), *v);
    }
    for (m_name, m_val) in &bindings.mods {
        bind_unpacked_module(ctx, m_name, *m_val);
    }
}

/// Emits `Match_failure (file, line, col)` + `hloml.raise`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - [`FunctionBuilder`].
/// * `span` - Source location span.
/// * `res_ty` - Expected [`MlirType`] at the failure site.
///
/// # Returns
/// Unreachable [`SsaVal`] of `res_ty`.
pub fn emit_match_failure(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    span: SourceSpan,
    res_ty: MlirType,
) -> SsaVal {
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let file_s = fb.hloml().const_string(&loc.file.display().to_string());
    let line_i = fb
        .hloml()
        .const_int(i64::try_from(loc.line.get()).unwrap_or(1));
    let col_i = fb
        .hloml()
        .const_int(i64::try_from(loc.column.get()).unwrap_or(1));
    let exn = fb
        .hloml()
        .make_exn("Match_failure", &[file_s, line_i, col_i]);
    fb.hloml().raise(exn, res_ty)
}

/// Compiles `match scrutinee with arms` supporting value matrices, `exception` arms, and OCaml 5.3 `effect` arms.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrutinee` - Scrutinee [`ExprId`].
/// * `arms` - Ordered [`MatchArm`] slice.
/// * `res_ty` - Joined match result [`MlirType`].
/// * `match_span` - Span of the `match` expression.
///
/// # Returns
/// Result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if arm lowering fails.
pub fn lower_match_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrutinee: ExprId,
    arms: &[MatchArm],
    res_ty: MlirType,
    match_span: SourceSpan,
) -> OlangResult<SsaVal> {
    let mut parts = PartitionedArms {
        val_arms: Vec::new(),
        exn_arms: Vec::new(),
        eff_arms: Vec::new(),
        res_ty,
        span: match_span,
    };

    for arm in arms {
        let pat_node = ctx.ast.get(arm.pat)?.clone();
        match &pat_node.kind {
            Pattern::Exception(inner_pat) => {
                parts.exn_arms.push((*inner_pat, arm.clone()));
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                parts.eff_arms.push((*eff_pat, *cont_pat, arm.clone()));
            }
            Pattern::Any
            | Pattern::Var(_)
            | Pattern::Alias { .. }
            | Pattern::Constant(_)
            | Pattern::Interval { .. }
            | Pattern::Tuple { .. }
            | Pattern::Construct { .. }
            | Pattern::PolyVariant { .. }
            | Pattern::Record { .. }
            | Pattern::Array { .. }
            | Pattern::Or { .. }
            | Pattern::Constraint { .. }
            | Pattern::TypeDispatch(_)
            | Pattern::Lazy(_)
            | Pattern::UnpackModule { .. }
            | Pattern::Open { .. } => {
                parts.val_arms.push(arm.clone());
            }
        }
    }

    let scrut_sem_ty = ctx.typed.expr_types.get(&scrutinee).copied();
    if !parts.eff_arms.is_empty() {
        return lower_deep_effect_match(ctx, fb, scrutinee, scrut_sem_ty, &parts);
    }
    if !parts.exn_arms.is_empty() {
        return lower_exception_and_value_match(ctx, fb, scrutinee, scrut_sem_ty, &parts);
    }
    let scrut_val = lower_expr(ctx, fb, scrutinee)?;
    compile_value_arms(
        ctx,
        fb,
        ScrutineeSpec {
            val: scrut_val,
            sem_ty: scrut_sem_ty,
        },
        &parts.val_arms,
        res_ty,
        match_span,
    )
}

/// Compiles `try body with arms` wrapping `body` in `hloml.try_region` and re-raising unmatched exceptions.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - [`FunctionBuilder`].
/// * `body` - Protected [`ExprId`].
/// * `arms` - Exception handler [`MatchArm`]s.
/// * `res_ty` - Result [`MlirType`].
/// * `span` - `try` expression span.
///
/// # Returns
/// Result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if lowering fails.
pub fn lower_try_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    body: ExprId,
    arms: &[MatchArm],
    res_ty: MlirType,
    span: SourceSpan,
) -> OlangResult<SsaVal> {
    let _ = span;
    let body_cl = lift_unary_closure(
        ctx,
        fb,
        "try_body",
        MlirType::Hloml(HlomlType::Unit),
        res_ty,
        |inner_ctx, inner_fb, _unit_arg| {
            let v = lower_expr(inner_ctx, inner_fb, body)?;
            Ok(inner_fb.hloml().coerce_to(v, res_ty))
        },
    )?;

    let exn_pairs: Vec<(PatId, MatchArm)> = arms.iter().map(|a| (a.pat, a.clone())).collect();
    let handler_cl = lift_exn_handler_closure(ctx, fb, &exn_pairs, res_ty)?;
    Ok(fb.hloml().try_region(body_cl, handler_cl, res_ty))
}

/// Lowers `match scrutinee with val_arms | exception exn_arms` preserving tail position of `val_arms`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrutinee` - Scrutinee [`ExprId`].
/// * `scrut_sem_ty` - Optional semantic [`TypeId`].
/// * `parts` - [`PartitionedArms`] descriptor.
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn lower_exception_and_value_match(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrutinee: ExprId,
    scrut_sem_ty: Option<TypeId>,
    parts: &PartitionedArms,
) -> OlangResult<SsaVal> {
    let scrut_mlir_ty = ctx.expr_mlir_type(scrutinee);
    let adt_ty = MlirType::Hloml(HlomlType::Adt);
    let body_cl = lift_unary_closure(
        ctx,
        fb,
        "match_exn_scrut",
        MlirType::Hloml(HlomlType::Unit),
        adt_ty,
        |inner_ctx, inner_fb, _| {
            let v = lower_expr(inner_ctx, inner_fb, scrutinee)?;
            let tag0 = inner_fb.hloml().const_int(0);
            Ok(inner_fb.hloml().construct_adt(tag0, &[v]))
        },
    )?;
    let handler_cl = lift_unary_closure(
        ctx,
        fb,
        "match_exn_h",
        adt_ty,
        adt_ty,
        |inner_ctx, inner_fb, exn_val| {
            let handled = compile_exn_arms_or_reraise(
                inner_ctx,
                inner_fb,
                exn_val,
                &parts.exn_arms,
                parts.res_ty,
            )?;
            let tag1 = inner_fb.hloml().const_int(1);
            Ok(inner_fb.hloml().construct_adt(tag1, &[handled]))
        },
    )?;
    let outcome = fb.hloml().try_region(body_cl, handler_cl, adt_ty);
    let tag = fb.hloml().read_tag(outcome);
    let ok_disc = fb.hloml().const_int(4096);
    let is_ok = fb.hloml().cmp(HlomlCmpPred::StructEq, tag, ok_disc);
    let is_ok_i1 = fb.hloml().bool_to_i1(is_ok);

    let (val_blk, _) = fb.create_block(&[]);
    let (exn_done_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[parts.res_ty]);
    fb.cf_cond_br(is_ok_i1, val_blk, &[], exn_done_blk, &[]);

    fb.switch_to_block(val_blk)?;
    let idx0 = fb.hloml().const_int(0);
    let unpacked_scrut = fb.hloml().project_field(outcome, idx0, scrut_mlir_ty);
    let v_res = compile_value_arms(
        ctx,
        fb,
        ScrutineeSpec {
            val: unpacked_scrut,
            sem_ty: scrut_sem_ty,
        },
        &parts.val_arms,
        parts.res_ty,
        parts.span,
    )?;
    fb.cf_br(join_blk, &[v_res]);

    fb.switch_to_block(exn_done_blk)?;
    let idx0_b = fb.hloml().const_int(0);
    let e_res = fb.hloml().project_field(outcome, idx0_b, parts.res_ty);
    fb.cf_br(join_blk, &[e_res]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(v_res))
}

/// Lowers OCaml 5.3 `match ... with effect ...` into `hloml.match_with_deep` with forwarding.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrutinee` - Scrutinee [`ExprId`].
/// * `scrut_sem_ty` - Optional semantic [`TypeId`].
/// * `parts` - [`PartitionedArms`] descriptor.
///
/// # Returns
/// Handler result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn lower_deep_effect_match(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrutinee: ExprId,
    scrut_sem_ty: Option<TypeId>,
    parts: &PartitionedArms,
) -> OlangResult<SsaVal> {
    let scrut_mlir_ty = ctx.expr_mlir_type(scrutinee);
    let unit_ty = MlirType::Hloml(HlomlType::Unit);
    let body_cl = lift_unary_closure(ctx, fb, "eff_body", unit_ty, scrut_mlir_ty, |c, b, _| {
        let v = lower_expr(c, b, scrutinee)?;
        Ok(b.hloml().coerce_to(v, scrut_mlir_ty))
    })?;
    let ret_cl = lift_unary_closure(
        ctx,
        fb,
        "eff_retc",
        scrut_mlir_ty,
        parts.res_ty,
        |c, b, v_arg| {
            compile_value_arms(
                c,
                b,
                ScrutineeSpec {
                    val: v_arg,
                    sem_ty: scrut_sem_ty,
                },
                &parts.val_arms,
                parts.res_ty,
                parts.span,
            )
        },
    )?;
    let exn_cl = lift_exn_handler_closure(ctx, fb, &parts.exn_arms, parts.res_ty)?;

    let tuple_ty = MlirType::Hloml(HlomlType::Tuple);
    let eff_cl = lift_unary_closure(
        ctx,
        fb,
        "eff_effc",
        tuple_ty,
        parts.res_ty,
        |c, b, pair_arg| {
            compile_deep_eff_handler_body(c, b, pair_arg, &parts.eff_arms, parts.res_ty)
        },
    )?;

    let unit_val = fb.hloml().const_unit();
    Ok(fb
        .hloml()
        .match_with_deep(body_cl, unit_val, ret_cl, exn_cl, eff_cl, parts.res_ty))
}

/// Emits the body of a lifted OCaml 5.3 deep effect handler closure, forwarding unmatched effects to outer handlers.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Effect handler [`FunctionBuilder`].
/// * `pair_arg` - `(effect, cont_deep)` tuple [`SsaVal`].
/// * `eff_arms` - `(eff_pat, cont_pat, arm)` slice.
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on pattern/RHS failure.
fn compile_deep_eff_handler_body(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pair_arg: SsaVal,
    eff_arms: &[(PatId, PatId, MatchArm)],
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let i0 = fb.hloml().const_int(0);
    let i1 = fb.hloml().const_int(1);
    let eff_val = fb
        .hloml()
        .project_field(pair_arg, i0, MlirType::Hloml(HlomlType::Effect));
    let cont_val = fb
        .hloml()
        .project_field(pair_arg, i1, MlirType::Hloml(HlomlType::ContDeep));

    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    let mut cur_blk = fb.current_block();
    for (eff_pat, cont_pat, arm) in eff_arms {
        let MatchRhs::Expr(rhs_id) = arm.rhs else {
            continue;
        };
        let (next_row_blk, _) = fb.create_block(&[]);
        fb.switch_to_block(cur_blk)?;
        let mut bindings = PatBindings::default();
        compile_single_pattern(
            ctx,
            fb,
            *eff_pat,
            ScrutineeSpec {
                val: eff_val,
                sem_ty: None,
            },
            next_row_blk,
            &mut bindings,
        )?;
        compile_single_pattern(
            ctx,
            fb,
            *cont_pat,
            ScrutineeSpec {
                val: cont_val,
                sem_ty: None,
            },
            next_row_blk,
            &mut bindings,
        )?;
        emit_guarded_arm_rhs(
            ctx,
            fb,
            arm.guard,
            rhs_id,
            &bindings,
            (next_row_blk, join_blk),
            res_ty,
        )?;
        cur_blk = next_row_blk;
    }
    fb.switch_to_block(cur_blk)?;
    let forwarded = fb.hloml().perform(eff_val, MlirType::Hloml(HlomlType::Val));
    let resumed = fb.hloml().continue_deep(cont_val, forwarded, res_ty);
    fb.cf_br(join_blk, &[resumed]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(resumed))
}

/// Lifts an exception handler closure `(exn: !hloml.adt) -> res_ty` re-raising unmatched exceptions.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `exn_arms` - `(pat_id, arm)` slice.
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn lift_exn_handler_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exn_arms: &[(PatId, MatchArm)],
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    lift_unary_closure(
        ctx,
        fb,
        "exn_h",
        MlirType::Hloml(HlomlType::Adt),
        res_ty,
        |inner_ctx, inner_fb, exn_val| {
            compile_exn_arms_or_reraise(inner_ctx, inner_fb, exn_val, exn_arms, res_ty)
        },
    )
}

/// Dispatches `exn_arms` on `exn_val` and re-raises `exn_val` via `hloml.raise` if all rows fail.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Handler [`FunctionBuilder`].
/// * `exn_val` - Caught exception [`SsaVal`].
/// * `exn_arms` - `(pat_id, arm)` slice.
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn compile_exn_arms_or_reraise(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    exn_val: SsaVal,
    exn_arms: &[(PatId, MatchArm)],
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    let mut cur_blk = fb.current_block();
    for (pat_id, arm) in exn_arms {
        let MatchRhs::Expr(rhs_id) = arm.rhs else {
            continue;
        };
        let (next_blk, _) = fb.create_block(&[]);
        fb.switch_to_block(cur_blk)?;
        let mut bindings = PatBindings::default();
        compile_single_pattern(
            ctx,
            fb,
            *pat_id,
            ScrutineeSpec {
                val: exn_val,
                sem_ty: None,
            },
            next_blk,
            &mut bindings,
        )?;
        emit_guarded_arm_rhs(
            ctx,
            fb,
            arm.guard,
            rhs_id,
            &bindings,
            (next_blk, join_blk),
            res_ty,
        )?;
        cur_blk = next_blk;
    }
    fb.switch_to_block(cur_blk)?;
    let reraised = fb.hloml().raise(exn_val, res_ty);
    fb.cf_br(join_blk, &[reraised]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(reraised))
}

/// Returns the total constructor count when `sem_ty` resolves to a boxed, closed, non-GADT
/// algebraic variant with `>= 2` constructors (including built-in `'a list`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `sem_ty` - Optional scrutinee [`TypeId`].
///
/// # Returns
/// `Some(ctor_count)` when `sem_ty` is a closed `>= 2`-constructor standard ADT, else `None`.
fn closed_adt_ctor_count(ctx: &LowerCtx<'_>, sem_ty: Option<TypeId>) -> Option<usize> {
    let ty_id = sem_ty?;
    let arena = &ctx.typed.arena;
    let Ty::Constr { stamp, .. } = arena.get(arena.peel_aliases_and_links(ty_id)).ok()? else {
        return None;
    };
    if *stamp == builtin_stamps::LIST {
        return Some(2);
    }
    let decl = arena.get_type_decl(*stamp)?;
    let SemTypeKind::Variant(vctors) = &decl.kind else {
        return None;
    };
    if decl.unboxed == UnboxedFlag::Boxed
        && vctors.len() >= 2
        && vctors.iter().all(|c| c.gadt_flag == GadtFlag::StandardAdt)
    {
        Some(vctors.len())
    } else {
        None
    }
}

/// Checks whether a constructor payload sub-pattern cannot refute a matched constructor value.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Payload [`PatId`].
///
/// # Returns
/// `Ok(true)` if `pat_id` is irrefutable (`_`, variable, alias, constraint, closed tuple, or record of irrefutables).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn is_irrefutable_subpat(ast: &AstArena, pat_id: PatId) -> OlangResult<bool> {
    match &ast.get(pat_id)?.kind {
        Pattern::Any | Pattern::Var(_) | Pattern::Constant(Constant::Unit) => Ok(true),
        Pattern::Alias { pat, .. } | Pattern::Constraint { pat, .. } => {
            is_irrefutable_subpat(ast, *pat)
        }
        Pattern::Tuple {
            items,
            closed: ClosedFlag::Closed,
        } => {
            for (lbl, sub) in items {
                if lbl.is_some() || !is_irrefutable_subpat(ast, *sub)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat
                    && !is_irrefutable_subpat(ast, sub)?
                {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. } => Ok(false),
    }
}

/// Extracts the constructor name key from an unguarded top-level constructor pattern with irrefutable payload.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arm` - Candidate [`MatchArm`].
///
/// # Returns
/// `Ok(Some(ctor_key))` when `arm` is an unguarded irrefutable constructor arm, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn irrefutable_ctor_arm_key(ast: &AstArena, arm: &MatchArm) -> OlangResult<Option<String>> {
    if arm.guard.is_some() || !matches!(arm.rhs, MatchRhs::Expr(_)) {
        return Ok(None);
    }
    let mut cur = arm.pat;
    while let Pattern::Constraint { pat, .. } = &ast.get(cur)?.kind {
        cur = *pat;
    }
    let Pattern::Construct { ctor, arg, .. } = &ast.get(cur)?.kind else {
        return Ok(None);
    };
    match ctor {
        ConstructorHead::Nil => Ok(Some(String::from("[]"))),
        ConstructorHead::Cons(hd, tl) => {
            if is_irrefutable_subpat(ast, *hd)? && is_irrefutable_subpat(ast, *tl)? {
                Ok(Some(String::from("::")))
            } else {
                Ok(None)
            }
        }
        ConstructorHead::Named(qctor) => match arg {
            None => Ok(Some(qctor.name.as_str().to_owned())),
            Some(sub) => {
                if is_irrefutable_subpat(ast, *sub)? {
                    Ok(Some(qctor.name.as_str().to_owned()))
                } else {
                    Ok(None)
                }
            }
        },
    }
}

/// Checks whether `val_arms` forms an exact, duplicate-free, unguarded irrefutable cover of all
/// `expected_ctors` constructors of a closed non-GADT ADT.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `val_arms` - Value [`MatchArm`] slice.
/// * `expected_ctors` - Declared constructor count of the scrutinee's closed ADT.
///
/// # Returns
/// `Ok(true)` when the final arm is statically guaranteed to match without testing its tag.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn arms_exhaust_closed_adt(
    ast: &AstArena,
    val_arms: &[MatchArm],
    expected_ctors: usize,
) -> OlangResult<bool> {
    if val_arms.len() != expected_ctors {
        return Ok(false);
    }
    let mut seen = BTreeSet::new();
    for arm in val_arms {
        let Some(key) = irrefutable_ctor_arm_key(ast, arm)? else {
            return Ok(false);
        };
        if !seen.insert(key) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Controls whether top-level constructor pattern compilation emits a runtime tag test or omits it
/// on the statically proven final arm of an exhaustive closed non-GADT ADT match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagCheckMode {
    /// Emit standard constructor tag comparison branching to `fail_blk` on mismatch.
    CheckTag,
    /// Omit the redundant top-level constructor tag check on the verified final exhaustive arm.
    VerifiedFinalArm,
}

/// Compiles a Maranget value pattern-arm sequence with `when` guard backtracking and `Match_failure` fallback.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `val_arms` - Value [`MatchArm`]s.
/// * `res_ty` - Result [`MlirType`].
/// * `match_span` - Span for `Match_failure`.
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern/RHS lowering fails.
pub fn compile_value_arms(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    val_arms: &[MatchArm],
    res_ty: MlirType,
    match_span: SourceSpan,
) -> OlangResult<SsaVal> {
    let exhaustive_adt = match closed_adt_ctor_count(ctx, scrut.sem_ty) {
        Some(n) => arms_exhaust_closed_adt(ctx.ast, val_arms, n)?,
        None => false,
    };
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    let mut cur_blk = fb.current_block();

    for (arm_idx, arm) in val_arms.iter().enumerate() {
        let MatchRhs::Expr(rhs_id) = arm.rhs else {
            continue;
        };
        let is_final_exhaustive = exhaustive_adt && arm_idx.saturating_add(1) == val_arms.len();
        if is_final_exhaustive {
            fb.switch_to_block(cur_blk)?;
            let mut bindings = PatBindings::default();
            compile_single_pattern_with_mode(
                ctx,
                fb,
                arm.pat,
                scrut,
                join_blk,
                &mut bindings,
                TagCheckMode::VerifiedFinalArm,
            )?;
            emit_guarded_arm_rhs(
                ctx,
                fb,
                None,
                rhs_id,
                &bindings,
                (join_blk, join_blk),
                res_ty,
            )?;
            fb.switch_to_block(join_blk)?;
            let fallback = join_args.first().copied().unwrap_or(scrut.val);
            return Ok(fallback);
        }
        let (next_row_blk, _) = fb.create_block(&[]);
        fb.switch_to_block(cur_blk)?;
        let mut bindings = PatBindings::default();
        compile_single_pattern(ctx, fb, arm.pat, scrut, next_row_blk, &mut bindings)?;
        emit_guarded_arm_rhs(
            ctx,
            fb,
            arm.guard,
            rhs_id,
            &bindings,
            (next_row_blk, join_blk),
            res_ty,
        )?;
        cur_blk = next_row_blk;
    }

    fb.switch_to_block(cur_blk)?;
    let fail_val = emit_match_failure(ctx, fb, match_span, res_ty);
    fb.cf_br(join_blk, &[fail_val]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(fail_val))
}

/// Evaluates an arm's optional `when` guard (backtracking to `targets.0` on `false`) and lowers `rhs_id` into `targets.1`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `guard` - Optional `when` guard [`ExprId`].
/// * `rhs_id` - Matched RHS [`ExprId`].
/// * `bindings` - [`PatBindings`] accumulated by the arm pattern.
/// * `targets` - `(fail_blk, join_blk)` [`BlockId`] pair.
/// * `res_ty` - Result [`MlirType`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on guard or RHS lowering failure.
fn emit_guarded_arm_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    guard: Option<ExprId>,
    rhs_id: ExprId,
    bindings: &PatBindings,
    targets: (BlockId, BlockId),
    res_ty: MlirType,
) -> OlangResult<()> {
    let (fail_blk, join_blk) = targets;
    let saved_vals = ctx.val_env.clone();
    let saved_mods = ctx.mod_env.clone();
    install_bindings(ctx, bindings);

    if let Some(guard_id) = guard {
        let g_val = lower_expr(ctx, fb, guard_id)?;
        let g_i1 = fb.hloml().bool_to_i1(g_val);
        let (rhs_blk, _) = fb.create_block(&[]);
        fb.cf_cond_br(g_i1, rhs_blk, &[], fail_blk, &[]);
        fb.switch_to_block(rhs_blk)?;
    }

    let v = lower_expr(ctx, fb, rhs_id)?;
    let rhs_val = fb.hloml().coerce_to(v, res_ty);
    fb.cf_br(join_blk, &[rhs_val]);

    ctx.val_env = saved_vals;
    ctx.mod_env = saved_mods;
    Ok(())
}

/// Compiles a single pattern test against `scrut`, branching to `fail_blk` on mismatch and populating `bindings`.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_id` - Pattern [`PatId`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn compile_single_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_id: PatId,
    scrut: ScrutineeSpec,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    compile_single_pattern_with_mode(
        ctx,
        fb,
        pat_id,
        scrut,
        fail_blk,
        bindings,
        TagCheckMode::CheckTag,
    )
}

/// Compiles a single pattern test against `scrut` with explicit [`TagCheckMode`].
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_id` - Pattern [`PatId`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
/// * `tag_mode` - [`TagCheckMode`] governing top-level constructor tag checks.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn compile_single_pattern_with_mode(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_id: PatId,
    scrut: ScrutineeSpec,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
    tag_mode: TagCheckMode,
) -> OlangResult<()> {
    let node = ctx.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any | Pattern::Constant(Constant::Unit) => {}
        Pattern::Var(v) => {
            bindings.vals.insert(value_name_str(v), scrut.val);
        }
        Pattern::Alias { pat, alias } => {
            compile_single_pattern_with_mode(ctx, fb, *pat, scrut, fail_blk, bindings, tag_mode)?;
            bindings.vals.insert(alias.as_str().to_owned(), scrut.val);
        }
        Pattern::Constant(c) => {
            let expected = lower_constant(fb, c);
            emit_eq_check(fb, scrut.val, expected, fail_blk)?;
        }
        Pattern::Interval { lo, hi } => {
            compile_interval_pattern(fb, scrut.val, lo, hi, fail_blk)?;
        }
        Pattern::Tuple { items, closed } => {
            compile_tuple_pattern(ctx, fb, scrut, items, *closed, fail_blk, bindings)?;
        }
        Pattern::Construct { ctor, arg, .. } => {
            compile_construct_pattern(
                ctx,
                fb,
                scrut.val,
                ctor,
                *arg,
                (fail_blk, tag_mode),
                bindings,
            )?;
        }
        Pattern::PolyVariant { tag, arg } => {
            compile_poly_var_pattern(ctx, fb, scrut.val, tag.as_str(), *arg, fail_blk, bindings)?;
        }
        Pattern::TypeDispatch(qtype) => {
            compile_type_dispatch_pattern(ctx, fb, scrut.val, qtype.name.as_str(), fail_blk)?;
        }
        Pattern::Record { fields, .. } => {
            compile_record_pattern(ctx, fb, scrut, fields, fail_blk, bindings)?;
        }
        Pattern::Array { elems, .. } => {
            compile_array_pattern(ctx, fb, scrut.val, elems, fail_blk, bindings)?;
        }
        Pattern::Or { left, right } => {
            compile_shared_or_pattern(ctx, fb, scrut, (*left, *right), fail_blk, bindings)?;
        }
        Pattern::Constraint { pat: inner, .. } | Pattern::Open { pat: inner, .. } => {
            compile_single_pattern_with_mode(ctx, fb, *inner, scrut, fail_blk, bindings, tag_mode)?;
        }
        Pattern::Lazy(inner) => {
            let forced = fb
                .hloml()
                .force_lazy(scrut.val, MlirType::Hloml(HlomlType::Val));
            compile_single_pattern(
                ctx,
                fb,
                *inner,
                ScrutineeSpec {
                    val: forced,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
        Pattern::UnpackModule { name, .. } => {
            if let Some(mod_ident) = name {
                let mod_ssa = fb
                    .hloml()
                    .coerce_to(scrut.val, MlirType::Hloml(HlomlType::Module));
                bindings.mods.insert(mod_ident.as_str().to_owned(), mod_ssa);
            }
        }
        Pattern::Exception(inner) | Pattern::Effect { eff_pat: inner, .. } => {
            compile_single_pattern(
                ctx,
                fb,
                *inner,
                ScrutineeSpec {
                    val: scrut.val,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
    }
    Ok(())
}

/// Compiles `` `Tag [pat] `` polymorphic variant patterns via 31-bit hash comparison.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `tag` - Polymorphic variant tag name.
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_poly_var_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    tag: &str,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let pv_hash = fb.hloml().poly_var_hash(scrut);
    let target_hash = fb.hloml().const_int(compute_tag_hash_i64(tag));
    emit_eq_check(fb, pv_hash, target_hash, fail_blk)?;
    if let Some(sub_pat) = arg {
        let idx1 = fb.hloml().const_int(1);
        let payload = fb
            .hloml()
            .project_field(scrut, idx1, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            sub_pat,
            ScrutineeSpec {
                val: payload,
                sem_ty: None,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Compiles fixed-length `[| p1; ... |]` array and OCaml 5.4 `[|: p1; ... :|]` `iarray` patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Sequence [`SsaVal`].
/// * `elems` - Element [`PatId`] slice.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_array_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    elems: &[PatId],
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let len_val = fb.hloml().array_len(scrut);
    let expected_len = fb
        .hloml()
        .const_int(i64::try_from(elems.len()).unwrap_or(0));
    emit_eq_check(fb, len_val, expected_len, fail_blk)?;
    for (i, &el_pat) in elems.iter().enumerate() {
        let idx = fb.hloml().const_int(i64::try_from(i).unwrap_or(0));
        let el_val = fb
            .hloml()
            .array_get(scrut, idx, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            el_pat,
            ScrutineeSpec {
                val: el_val,
                sem_ty: None,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Emits an equality check `scrut == expected`, branching to `fail_blk` on mismatch.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `expected` - Expected constant/tag [`SsaVal`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
fn emit_eq_check(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    expected: SsaVal,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, scrut, expected);
    let cond = fb.hloml().bool_to_i1(eq);
    let (cont_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(cond, cont_blk, &[], fail_blk, &[]);
    fb.switch_to_block(cont_blk)
}

/// Extracts a signed 63-bit scalar integer bound from a range [`Constant`].
///
/// # Arguments
/// * `constant` - Range endpoint [`Constant`].
///
/// # Returns
/// Signed 63-bit integer value widened to `i64`.
fn range_int_bound(constant: &Constant) -> i64 {
    if let Constant::Int(t, _) = constant {
        OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(t)).raw()
    } else {
        0
    }
}

/// Compiles `lo .. hi` range patterns incorporating **OCaml 5.5.2 Bugfix #2**.
///
/// Uses two explicit signed 63-bit immediate comparisons (`scrut >= lo` then `scrut <= hi`)
/// across short-circuiting blocks instead of `(scrut - lo) <=u (hi - lo)`, eliminating signed
/// 63-bit wraparound miscompilation near `Int.min_int` / `Int.max_int`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
fn compile_interval_pattern(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    lo: &Constant,
    hi: &Constant,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let (scrut_cmp, lo_val, hi_val) = match lo {
        Constant::Char(_) => {
            let sc = fb
                .hloml()
                .coerce_to(scrut, MlirType::Hloml(HlomlType::Char));
            (sc, lower_constant(fb, lo), lower_constant(fb, hi))
        }
        Constant::Int(_, _)
        | Constant::Float(_)
        | Constant::String(_)
        | Constant::RawString { .. }
        | Constant::Bool(_)
        | Constant::Unit => {
            let si = fb.hloml().coerce_to(scrut, MlirType::Hloml(HlomlType::Int));
            let lv = fb.hloml().const_int(range_int_bound(lo));
            let hv = fb.hloml().const_int(range_int_bound(hi));
            (si, lv, hv)
        }
    };

    let ge_lo = fb.hloml().cmp(HlomlCmpPred::Ge, scrut_cmp, lo_val);
    let ge_i1 = fb.hloml().bool_to_i1(ge_lo);
    let (mid_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(ge_i1, mid_blk, &[], fail_blk, &[]);
    fb.switch_to_block(mid_blk)?;

    let le_hi = fb.hloml().cmp(HlomlCmpPred::Le, scrut_cmp, hi_val);
    let le_i1 = fb.hloml().bool_to_i1(le_hi);
    let (ok_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(le_i1, ok_blk, &[], fail_blk, &[]);
    fb.switch_to_block(ok_blk)
}

/// Compiles closed and OCaml 5.4 open/reordered (`~y, ..`) labeled tuple patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `items` - Tuple `(optional_label, PatId)` items.
/// * `closed` - [`ClosedFlag`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_tuple_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    items: &[(Option<LabelIdent>, PatId)],
    closed: ClosedFlag,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let _ = closed;
    let sem_slots: Option<Vec<(Option<String>, Option<TypeId>)>> = scrut
        .sem_ty
        .and_then(|tid| ctx.typed.arena.repr(tid).ok())
        .and_then(|root| ctx.typed.arena.get(root).ok())
        .and_then(|ty_node| match ty_node {
            Ty::Tuple(elems) => Some(
                elems
                    .iter()
                    .map(|(lbl, ety)| (lbl.as_ref().map(|l| l.as_str().to_owned()), Some(*ety)))
                    .collect(),
            ),
            Ty::Var(_)
            | Ty::Prim(_)
            | Ty::Arrow { .. }
            | Ty::ModArrow { .. }
            | Ty::Constr { .. }
            | Ty::Skolem(_)
            | Ty::Poly(_)
            | Ty::PolyVariant(_)
            | Ty::Object(_)
            | Ty::Package { .. } => None,
        });
    let expected_slots = sem_slots.unwrap_or_else(|| {
        items
            .iter()
            .map(|(lbl, _)| (lbl.as_ref().map(|l| l.as_str().to_owned()), None))
            .collect()
    });

    let mut used = BTreeSet::new();
    for (pos, (pat_lbl, sub_pat)) in items.iter().enumerate() {
        let want_lbl = pat_lbl.as_ref().map(LabelIdent::as_str);
        let target_idx = expected_slots
            .iter()
            .enumerate()
            .find(|(i, (slot_lbl, _))| !used.contains(i) && slot_lbl.as_deref() == want_lbl)
            .map_or(pos, |(i, _)| i);
        let _ = used.insert(target_idx);
        let child_sem = expected_slots.get(target_idx).and_then(|(_, sty)| *sty);
        let idx_val = fb.hloml().const_int(i64::try_from(target_idx).unwrap_or(0));
        let elem = fb
            .hloml()
            .project_field(scrut.val, idx_val, MlirType::Hloml(HlomlType::Val));
        compile_single_pattern(
            ctx,
            fb,
            *sub_pat,
            ScrutineeSpec {
                val: elem,
                sem_ty: child_sem,
            },
            fail_blk,
            bindings,
        )?;
    }
    Ok(())
}

/// Emits a single-instruction physical equality check (`scrut == Val_int(runtime_tag)`) for nullary
/// ADT constructors (`[]`, `None`, `Empty`, `Nil`), avoiding multi-block `hloml.read_tag` header loads.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `runtime_tag` - 0-based immediate constructor tag.
/// * `fail_blk` - Mismatch branch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
fn emit_imm_ctor_tag_check(
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    runtime_tag: i64,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let s_val = fb.hloml().coerce_to(scrut, MlirType::Hloml(HlomlType::Val));
    let c_tag = fb.hloml().const_int(runtime_tag);
    let tag_val = fb.hloml().coerce_to(c_tag, MlirType::Hloml(HlomlType::Val));
    let eq = fb.hloml().cmp(HlomlCmpPred::PhysEq, s_val, tag_val);
    let cond = fb.hloml().bool_to_i1(eq);
    let (cont_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(cond, cont_blk, &[], fail_blk, &[]);
    fb.switch_to_block(cont_blk)
}

/// Compiles ADT, list, `[@@unboxed]`, inline-record, and extensible constructor patterns.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`PatId`].
/// * `check_ctl` - Pair `(fail_blk, tag_mode)` of mismatch [`BlockId`] and [`TagCheckMode`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_construct_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    check_ctl: (BlockId, TagCheckMode),
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (fail_blk, tag_mode) = check_ctl;
    match ctor {
        ConstructorHead::Nil => match tag_mode {
            TagCheckMode::CheckTag => emit_imm_ctor_tag_check(fb, scrut, 0, fail_blk),
            TagCheckMode::VerifiedFinalArm => Ok(()),
        },
        ConstructorHead::Cons(hd_pat, tl_pat) => {
            if tag_mode == TagCheckMode::CheckTag {
                let tag = fb.hloml().read_tag(scrut);
                let cons_disc = fb.hloml().const_int(4096);
                emit_eq_check(fb, tag, cons_disc, fail_blk)?;
            }
            let i0 = fb.hloml().const_int(0);
            let i1 = fb.hloml().const_int(1);
            let hd_v = fb
                .hloml()
                .project_field(scrut, i0, MlirType::Hloml(HlomlType::Val));
            let tl_v = fb
                .hloml()
                .project_field(scrut, i1, MlirType::Hloml(HlomlType::Adt));
            compile_single_pattern(
                ctx,
                fb,
                *hd_pat,
                ScrutineeSpec {
                    val: hd_v,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
            compile_single_pattern(
                ctx,
                fb,
                *tl_pat,
                ScrutineeSpec {
                    val: tl_v,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )
        }
        ConstructorHead::Named(qctor) => {
            let cname = qctor.name.as_str();
            let dyn_exn =
                crate::resolve_dynamic_exn_stamp(ctx, fb, qctor.module_path.as_ref(), cname);
            let default_desc = CtorDesc {
                runtime_tag: 0,
                arity: usize::from(arg.is_some()),
                unboxed: UnboxedFlag::Boxed,
                flavor: CtorFlavor::Adt,
                inline_fields: Vec::new(),
            };
            let desc = ctx.ctors.get(cname).cloned().unwrap_or(default_desc);
            if dyn_exn.is_none() && desc.unboxed == UnboxedFlag::Unboxed {
                if let Some(sub) = arg {
                    compile_single_pattern(
                        ctx,
                        fb,
                        sub,
                        ScrutineeSpec {
                            val: scrut,
                            sem_ty: None,
                        },
                        fail_blk,
                        bindings,
                    )?;
                }
                return Ok(());
            }
            if tag_mode == TagCheckMode::CheckTag {
                if desc.flavor == CtorFlavor::Adt && arg.is_none() {
                    emit_imm_ctor_tag_check(fb, scrut, desc.runtime_tag, fail_blk)?;
                } else {
                    let tag = fb.hloml().read_tag(scrut);
                    let target = if let Some(st_val) = dyn_exn {
                        st_val
                    } else {
                        let expected_tag = match desc.flavor {
                            CtorFlavor::Adt => desc.runtime_tag.saturating_add(4096),
                            CtorFlavor::Exn | CtorFlavor::Effect => compute_tag_hash_i64(cname),
                        };
                        fb.hloml().const_int(expected_tag)
                    };
                    emit_eq_check(fb, tag, target, fail_blk)?;
                }
            }
            compile_ctor_arg_pattern(
                ctx,
                fb,
                scrut,
                arg,
                (desc.arity, &desc.inline_fields),
                fail_blk,
                bindings,
            )
        }
    }
}

/// Destructures constructor payload sub-patterns (multi-arg tuples, inline records, or single payload).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Constructor block [`SsaVal`].
/// * `arg` - Optional payload [`PatId`].
/// * `ctor_shape` - Pair `(ctor_arity, inline_fields)` describing the constructor's declared payload shape.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_ctor_arg_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    arg: Option<PatId>,
    ctor_shape: (usize, &[String]),
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (ctor_arity, inline_fields) = ctor_shape;
    let Some(arg_pat) = arg else {
        return Ok(());
    };
    let arg_node = ctx.ast.get(arg_pat)?.clone();
    if !inline_fields.is_empty()
        && let Pattern::Record { fields, .. } = &arg_node.kind
    {
        for rf in fields {
            let fname = rf.field.name.as_str();
            let slot = inline_fields
                .iter()
                .position(|n| n == fname)
                .and_then(|p| i64::try_from(p).ok())
                .unwrap_or(0);
            let idx = fb.hloml().const_int(slot);
            let fv = fb
                .hloml()
                .project_field(scrut, idx, MlirType::Hloml(HlomlType::Val));
            if let Some(sub) = rf.pat {
                compile_single_pattern(
                    ctx,
                    fb,
                    sub,
                    ScrutineeSpec {
                        val: fv,
                        sem_ty: None,
                    },
                    fail_blk,
                    bindings,
                )?;
            } else {
                bindings.vals.insert(fname.to_owned(), fv);
            }
        }
        return Ok(());
    }
    if ctor_arity > 1
        && let Pattern::Tuple { items, .. } = &arg_node.kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        for (i, (_, sub_pat)) in items.iter().enumerate() {
            let idx = fb.hloml().const_int(i64::try_from(i).unwrap_or(0));
            let fv = fb
                .hloml()
                .project_field(scrut, idx, MlirType::Hloml(HlomlType::Val));
            compile_single_pattern(
                ctx,
                fb,
                *sub_pat,
                ScrutineeSpec {
                    val: fv,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        }
        return Ok(());
    }
    let fv = if inline_fields.is_empty() {
        let idx0 = fb.hloml().const_int(0);
        fb.hloml()
            .project_field(scrut, idx0, MlirType::Hloml(HlomlType::Val))
    } else {
        scrut
    };
    compile_single_pattern(
        ctx,
        fb,
        arg_pat,
        ScrutineeSpec {
            val: fv,
            sem_ty: None,
        },
        fail_blk,
        bindings,
    )
}

/// Compiles `#type_abbrev` polymorphic variant dispatch patterns into tag-hash disjunction checks.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Scrutinee [`SsaVal`].
/// * `type_name` - Polymorphic variant type abbreviation name.
/// * `fail_blk` - Mismatch target [`BlockId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on block switch failure.
fn compile_type_dispatch_pattern(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: SsaVal,
    type_name: &str,
    fail_blk: BlockId,
) -> OlangResult<()> {
    let tags = ctx
        .poly_type_tags
        .get(type_name)
        .cloned()
        .unwrap_or_default();
    if tags.is_empty() {
        return Ok(());
    }
    let pv_hash = fb.hloml().poly_var_hash(scrut);
    let (match_blk, _) = fb.create_block(&[]);
    let mut cur = fb.current_block();
    for tag in &tags {
        let (next_tag_blk, _) = fb.create_block(&[]);
        fb.switch_to_block(cur)?;
        let h = fb.hloml().const_int(compute_tag_hash_i64(tag));
        let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, pv_hash, h);
        let cond = fb.hloml().bool_to_i1(eq);
        fb.cf_cond_br(cond, match_blk, &[], next_tag_blk, &[]);
        cur = next_tag_blk;
    }
    fb.switch_to_block(cur)?;
    fb.cf_br(fail_blk, &[]);
    fb.switch_to_block(match_blk)
}

/// Compiles `{ x; y = p }` record destructuring patterns (including `[@@unboxed]` single-field erasure).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Record [`SsaVal`].
/// * `fields` - [`RecordPatField`] slice.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_record_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    fields: &[RecordPatField],
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    for rf in fields {
        let fname = rf.field.name.as_str();
        let meta = ctx.resolve_field_for_sem_ty(scrut.sem_ty, fname);
        let fv = if meta
            .as_ref()
            .is_some_and(|m| m.unboxed == UnboxedFlag::Unboxed)
        {
            scrut.val
        } else if meta.as_ref().is_some_and(|m| m.is_flat_float) {
            let slot = meta.as_ref().map_or(0, |m| m.slot_index);
            let idx = fb.hloml().const_int(slot);
            let fa = fb
                .hloml()
                .coerce_to(scrut.val, MlirType::Hloml(HlomlType::FloatArray));
            fb.hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds)
        } else {
            let slot = meta.as_ref().map_or(0, |m| m.slot_index);
            let idx = fb.hloml().const_int(slot);
            fb.hloml()
                .project_field(scrut.val, idx, MlirType::Hloml(HlomlType::Val))
        };
        if let Some(sub) = rf.pat {
            compile_single_pattern(
                ctx,
                fb,
                sub,
                ScrutineeSpec {
                    val: fv,
                    sem_ty: None,
                },
                fail_blk,
                bindings,
            )?;
        } else {
            bindings.vals.insert(fname.to_owned(), fv);
        }
    }
    Ok(())
}

/// Compiles `left | right` or-patterns using a **single shared join basic block** (`or_join_blk`).
///
/// Both `left` and `right` pattern paths jump to `or_join_blk` passing their bound variables
/// in deterministic sorted order as SSA block arguments, avoiding exponential RHS duplication.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - [`ScrutineeSpec`].
/// * `branches` - `(left_pat, right_pat)` pair.
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_shared_or_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    scrut: ScrutineeSpec,
    branches: (PatId, PatId),
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (left, right) = branches;
    let mut var_set = BTreeSet::new();
    collect_pattern_vars(ctx.ast, left, &mut var_set)?;
    let ordered_names: Vec<String> = var_set.into_iter().collect();
    let join_arg_tys = vec![MlirType::Hloml(HlomlType::Val); ordered_names.len()];

    let unit_fallback = fb.hloml().const_unit();
    let (try_right_blk, _) = fb.create_block(&[]);
    let (or_join_blk, join_params) = fb.create_block(&join_arg_tys);

    let mut left_binds = PatBindings::default();
    compile_single_pattern(ctx, fb, left, scrut, try_right_blk, &mut left_binds)?;
    let mut left_args = Vec::with_capacity(ordered_names.len());
    for name in &ordered_names {
        let v = left_binds.vals.get(name).copied().unwrap_or(unit_fallback);
        left_args.push(fb.hloml().ensure_val(v));
    }
    fb.cf_br(or_join_blk, &left_args);

    fb.switch_to_block(try_right_blk)?;
    let mut right_binds = PatBindings::default();
    compile_single_pattern(ctx, fb, right, scrut, fail_blk, &mut right_binds)?;
    let mut right_args = Vec::with_capacity(ordered_names.len());
    for name in &ordered_names {
        let v = right_binds.vals.get(name).copied().unwrap_or(unit_fallback);
        right_args.push(fb.hloml().ensure_val(v));
    }
    fb.cf_br(or_join_blk, &right_args);

    fb.switch_to_block(or_join_blk)?;
    for (name, param_ssa) in ordered_names.into_iter().zip(join_params) {
        bindings.vals.insert(name, param_ssa);
    }
    for (m_name, m_val) in left_binds.mods {
        bindings.mods.insert(m_name, m_val);
    }
    Ok(())
}
