// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_mlir::builder::{
    BlockId, FunctionBuilder, HlomlCmpPred, HlomlIntBinOp, HlomlType, MlirType, SsaVal,
};
use olang_sema::types::{
    CtorPayload, GadtFlag, SemTypeKind, Ty, TypeId, UnboxedFlag, builtin_stamps,
};
use olang_syntax::{
    ast::{
        AstArena, BoolLit, ClosedFlag, Constant, ConstructorHead, MatchArm, MatchRhs, ModPath,
        Pattern, QualIdent, RecordPatField,
    },
    lexer::IntSuffix,
};
use olang_types::{
    compiler::{BoundsCheckMode, ExprId, LabelIdent, PatId, UpperIdent},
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
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::Extension { .. } => {}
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
        | Pattern::Attributed { pat: inner, .. }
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
    while let Pattern::Constraint { pat, .. } | Pattern::Attributed { pat, .. } =
        &ctx.ast.get(unwrapped)?.kind
    {
        unwrapped = *pat;
    }
    match &ctx.ast.get(unwrapped)?.kind {
        Pattern::Any => return Ok(()),
        Pattern::Var(v) => {
            let name = value_name_str(v);
            record_bound_debug_var(ctx, fb, &name, scrut.val, span);
            ctx.val_env.insert(name, scrut.val);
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
        | Pattern::Open { .. }
        | Pattern::Attributed { .. }
        | Pattern::Extension { .. } => {}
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
        record_bound_debug_var(ctx, fb, &k, v, span);
        ctx.val_env.insert(k, v);
    }
    for (m, m_val) in &bindings.mods {
        bind_unpacked_module(ctx, m, *m_val);
    }
    Ok(())
}

/// Records a DWARF parameter or local variable binding on `fb` for user-visible OCaml identifiers.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Bound identifier name.
/// * `val` - Bound [`SsaVal`].
/// * `span` - Binding pattern [`SourceSpan`].
fn record_bound_debug_var(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    val: SsaVal,
    span: SourceSpan,
) {
    if name.starts_with('$') || name.starts_with('_') {
        return;
    }
    let kind = fb.entry_args().iter().position(|a| a.id == val.id).map_or(
        olang_mlir::builder::MlirDebugVarKind::Local,
        |p_idx| olang_mlir::builder::MlirDebugVarKind::Parameter {
            arg_no: u32::try_from(p_idx.saturating_add(1)).unwrap_or(1),
        },
    );
    let loc = ctx.span_to_mlir_loc(span);
    fb.record_debug_var(olang_mlir::builder::MlirDebugVar {
        name: name.to_owned(),
        ssa_id: val.id,
        kind,
        line: loc.line,
        col: loc.col,
    });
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
            | Pattern::Open { .. }
            | Pattern::Attributed { .. }
            | Pattern::Extension { .. } => {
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

/// Compiles `try body with arms` inline inside the enclosing CFG with zero heap allocations.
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
    let trap_tok = fb.hloml().push_try_trap();
    let is_caught = fb.hloml().try_trap_caught(trap_tok);
    let (try_body_blk, _) = fb.create_block(&[]);
    let (catch_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    fb.cf_cond_br(is_caught, catch_blk, &[], try_body_blk, &[]);

    fb.switch_to_block(try_body_blk)?;
    let raw_body = lower_expr(ctx, fb, body)?;
    let body_val = fb.hloml().coerce_to(raw_body, res_ty);
    fb.hloml().pop_try_trap(trap_tok);
    fb.cf_br(join_blk, &[body_val]);

    fb.switch_to_block(catch_blk)?;
    let exn_val = fb.hloml().caught_exn();
    let exn_pairs: Vec<(PatId, MatchArm)> = arms.iter().map(|a| (a.pat, a.clone())).collect();
    let handled_val = compile_exn_arms_or_reraise(ctx, fb, exn_val, &exn_pairs, res_ty)?;
    fb.cf_br(join_blk, &[handled_val]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(body_val))
}

/// Lowers `match scrutinee with val_arms | exception exn_arms` inline with zero heap allocations,
/// popping the exception trap before `val_arms` so value-arm calls remain in true tail position.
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
    let trap_tok = fb.hloml().push_try_trap();
    let is_caught = fb.hloml().try_trap_caught(trap_tok);
    let (scrut_blk, _) = fb.create_block(&[]);
    let (catch_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(is_caught, catch_blk, &[], scrut_blk, &[]);

    fb.switch_to_block(scrut_blk)?;
    let raw_scrut = lower_expr(ctx, fb, scrutinee)?;
    let scrut_val = fb.hloml().coerce_to(raw_scrut, scrut_mlir_ty);
    fb.hloml().pop_try_trap(trap_tok);
    let (val_blk, val_args) = fb.create_block(&[scrut_mlir_ty]);
    fb.cf_br(val_blk, &[scrut_val]);

    fb.switch_to_block(val_blk)?;
    let unpacked_scrut = val_args.first().copied().unwrap_or(scrut_val);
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
    let (join_blk, join_args) = fb.create_block(&[parts.res_ty]);
    fb.cf_br(join_blk, &[v_res]);

    fb.switch_to_block(catch_blk)?;
    let exn_val = fb.hloml().caught_exn();
    let e_res = compile_exn_arms_or_reraise(ctx, fb, exn_val, &parts.exn_arms, parts.res_ty)?;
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

/// Returns `(immediate_ctor_count, block_ctor_count)` when `sem_ty` resolves to a boxed, closed,
/// non-GADT algebraic variant (including built-in `'a list`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `sem_ty` - Optional scrutinee [`TypeId`].
///
/// # Returns
/// `Some((imm_count, blk_count))` for closed standard ADTs, or `None` for open/GADT/polymorphic types.
fn closed_adt_counts(ctx: &LowerCtx<'_>, sem_ty: Option<TypeId>) -> Option<(usize, usize)> {
    let ty_id = sem_ty?;
    let arena = &ctx.typed.arena;
    let Ty::Constr { stamp, .. } = arena.get(arena.peel_aliases_and_links(ty_id)).ok()? else {
        return None;
    };
    if *stamp == builtin_stamps::LIST {
        return Some((1, 1));
    }
    let decl = arena.get_type_decl(*stamp)?;
    let SemTypeKind::Variant(vctors) = &decl.kind else {
        return None;
    };
    if decl.unboxed == UnboxedFlag::Boxed
        && !vctors.is_empty()
        && vctors.iter().all(|c| c.gadt_flag == GadtFlag::StandardAdt)
    {
        let imm = vctors
            .iter()
            .filter(|c| matches!(c.payload, CtorPayload::Nullary))
            .count();
        let blk = vctors.len().saturating_sub(imm);
        Some((imm, blk))
    } else {
        None
    }
}

/// Checks whether `pat_id` transitively contains a side-effecting `lazy` pattern (`Pattern::Lazy`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Inspected [`PatId`].
///
/// # Returns
/// `Ok(true)` if `pat_id` contains `Pattern::Lazy`, else `Ok(false)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn pattern_contains_lazy(ast: &AstArena, pat_id: PatId) -> OlangResult<bool> {
    match &ast.get(pat_id)?.kind {
        Pattern::Lazy(_) => Ok(true),
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => Ok(false),
        Pattern::Alias { pat: inner, .. }
        | Pattern::Constraint { pat: inner, .. }
        | Pattern::Attributed { pat: inner, .. }
        | Pattern::Exception(inner)
        | Pattern::Open { pat: inner, .. } => pattern_contains_lazy(ast, *inner),
        Pattern::Or { left, right }
        | Pattern::Effect {
            eff_pat: left,
            cont_pat: right,
        } => Ok(pattern_contains_lazy(ast, *left)? || pattern_contains_lazy(ast, *right)?),
        Pattern::Tuple { items, .. } => {
            for (_, sub) in items {
                if pattern_contains_lazy(ast, *sub)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor
                && (pattern_contains_lazy(ast, *hd)? || pattern_contains_lazy(ast, *tl)?)
            {
                return Ok(true);
            }
            arg.map_or(Ok(false), |a| pattern_contains_lazy(ast, a))
        }
        Pattern::PolyVariant { arg, .. } => {
            arg.map_or(Ok(false), |a| pattern_contains_lazy(ast, a))
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat
                    && pattern_contains_lazy(ast, sub)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Pattern::Array { elems, .. } => {
            for &el in elems {
                if pattern_contains_lazy(ast, el)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

/// Immediate vs heap-block ADT constructor partition key in the Maranget pattern matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AdtTagKind {
    /// Immediate `Val_int(tag)` nullary constructor (`0..4095`).
    Immediate(i64),
    /// Heap-allocated block constructor with 8-bit header tag (`0..245`).
    Block(i64),
}

/// Classified head test of a peeled matrix cell `(row, col)`.
#[derive(Clone, Debug)]
enum MatrixCellHead {
    /// Wildcard cell requiring zero runtime checks.
    Wild,
    /// Empty interval (`'z'..'a'` or `10..0`) that is statically uninhabited.
    Dead,
    /// Unguarded, `Lazy`-free `Pattern::Or(left, right)` split into two rows sharing `arm_idx`.
    OrSplit(PatId, PatId),
    /// Product tuple pattern destructured into projected element columns.
    Tuple(Vec<(Option<LabelIdent>, PatId)>),
    /// Non-unboxed product record pattern destructured into projected field columns.
    Record(Vec<RecordPatField>),
    /// `lazy p` forcing column into a forced sub-column.
    Lazy(PatId),
    /// Standard algebraic data type constructor (`AdtTagKind` + `(slot_index, child_pat)` projections).
    AdtCtor {
        /// Immediate or block constructor tag discriminant.
        tag: AdtTagKind,
        /// Projected payload `(0-based_word_slot, sub_pat)` pairs on block constructors.
        sub_slots: Vec<(i64, PatId)>,
    },
    /// Switchable `63`-bit integer or boolean constants (`is_bool == true` for `bool` domain `0..=1`).
    IntCases {
        /// Sorted deduplicated `i64` case values.
        vals: Vec<i64>,
        /// Closed domain cardinality (`Some(2)` for `bool`, `None` for 63-bit `int`).
        closed_dom: Option<usize>,
    },
    /// Switchable `8`-bit `char` literal or `lo..=hi` byte interval (`closed_dom == 256`).
    CharCases(Vec<i64>),
    /// Switchable `31`-bit polymorphic variant tag hashes (`Pattern::PolyVariant` / `Pattern::TypeDispatch`).
    PolyVar {
        /// Sorted deduplicated 31-bit tag hash values.
        hashes: Vec<i64>,
        /// Optional payload sub-pattern at field `1` of a 2-word polymorphic variant block.
        arg: Option<PatId>,
    },
    /// Binary fallback test (wide 63-bit intervals, boxed floats/strings/ints, arrays, extensible exn, guarded `Or`).
    SingleTest(PatId),
}

/// Active row inside the Maranget pattern matrix.
#[derive(Clone, Debug)]
struct MatrixRow {
    /// Index into `val_arms`.
    arm_idx: usize,
    /// Optional `when` guard expression of the owning [`MatchArm`].
    guard: Option<ExprId>,
    /// Per-column pattern handle (`None` denotes an already-peeled wildcard).
    cells: Vec<Option<PatId>>,
    /// Variable and unpacked-module bindings accumulated along the path reaching this row.
    bindings: PatBindings,
}

impl MatrixRow {
    /// Checks whether this row has zero remaining column tests and no `when` guard.
    ///
    /// # Returns
    /// `true` if every cell in `self.cells` is `None` and `self.guard` is `None`.
    fn is_unguarded_all_wild(&self) -> bool {
        self.guard.is_none() && self.cells.iter().all(Option::is_none)
    }
}

/// Shared decision-tree accumulator recording leaf hits per arm and unmatched failure predecessors.
struct MarangetTreeAcc {
    /// Per-arm list of `(leaf_block_id, accumulated_bindings)` edges entering `val_arms[arm_idx]`.
    arm_hits: Vec<Vec<(BlockId, PatBindings)>>,
    /// Predecessor blocks where the remaining pattern matrix became empty (`Match_failure`).
    fail_preds: Vec<BlockId>,
}

/// Checks without mutating `fb` whether constructor `cname` under `mod_path` resolves to a dynamic
/// generative exception stamp in `ctx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `mod_path` - Optional qualifying [`ModPath`].
/// * `cname` - Unqualified constructor name.
///
/// # Returns
/// `true` if `(mod_path, cname)` references a runtime generative exception slot.
#[must_use]
pub fn has_dynamic_exn_stamp(ctx: &LowerCtx<'_>, mod_path: Option<&ModPath>, cname: &str) -> bool {
    let Some(mp) = mod_path else {
        return ctx.val_env.contains_key(&format!("$exn_stamp${cname}"));
    };
    let mut cur = mp;
    let mut chain = Vec::new();
    let root_name = loop {
        match cur {
            ModPath::Ident(u) => break u.as_str(),
            ModPath::Dot(base, sub) => {
                chain.push(sub.as_str());
                cur = base;
            }
            ModPath::Apply(_, _) => return true,
        }
    };
    let Some(mut mdesc) = ctx.mod_env.get(root_name) else {
        return false;
    };
    for &sub in chain.iter().rev() {
        let Some(next) = mdesc.sub_modules.get(sub) else {
            return mdesc.slot_names.iter().any(|s| s == sub);
        };
        mdesc = next;
    }
    mdesc.slot_names.iter().any(|s| s == cname)
}

/// Extracts `(0-based_word_slot, sub_pat)` payload projections for a boxed standard ADT constructor.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arg_pat` - Constructor payload [`PatId`].
/// * `ctor_arity` - Declared constructor arity.
/// * `inline_fields` - Declared inline-record field names (empty for non-inline-record constructors).
///
/// # Returns
/// Ordered `(slot_index, child_pat)` vector, or `None` if an inline-record payload uses punning or whole-record binding.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn extract_adt_ctor_sub_slots(
    ast: &AstArena,
    arg_pat: PatId,
    ctor_arity: usize,
    inline_fields: &[String],
) -> OlangResult<Option<Vec<(i64, PatId)>>> {
    let mut cur = arg_pat;
    while let Pattern::Constraint { pat, .. }
    | Pattern::Attributed { pat, .. }
    | Pattern::Open { pat, .. } = &ast.get(cur)?.kind
    {
        cur = *pat;
    }
    let arg_node = ast.get(cur)?;
    if !inline_fields.is_empty() {
        if let Pattern::Record { fields, .. } = &arg_node.kind {
            let mut slots = Vec::with_capacity(fields.len());
            for rf in fields {
                let Some(sub) = rf.pat else {
                    return Ok(None);
                };
                let fname = rf.field.name.as_str();
                let slot = inline_fields
                    .iter()
                    .position(|n| n == fname)
                    .and_then(|p| i64::try_from(p).ok())
                    .unwrap_or(0);
                slots.push((slot, sub));
            }
            return Ok(Some(slots));
        }
        if matches!(arg_node.kind, Pattern::Any) {
            return Ok(Some(Vec::new()));
        }
        return Ok(None);
    }
    if ctor_arity > 1
        && let Pattern::Tuple { items, .. } = &arg_node.kind
        && items.iter().all(|(lbl, _)| lbl.is_none())
    {
        let mut slots = Vec::with_capacity(items.len());
        for (i, (_, sub_pat)) in items.iter().enumerate() {
            slots.push((i64::try_from(i).unwrap_or(0), *sub_pat));
        }
        return Ok(Some(slots));
    }
    Ok(Some(vec![(0, arg_pat)]))
}

/// Zero-allocation fallback [`ScrutineeSpec`] used only when indexing a verified column position.
const DUMMY_SCRUT: ScrutineeSpec = ScrutineeSpec {
    val: SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Val),
    },
    sem_ty: None,
};

/// Indicates whether a pattern-matrix row carries a `when` guard expression.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowGuardPresence {
    /// Row has no `when` guard (`Or` patterns may expand eagerly into separate rows).
    Unguarded,
    /// Row has a `when` guard (`Or` patterns test sequentially to preserve guard evaluation count).
    Guarded,
}

/// Scalar domain configuration for [`compile_scalar_switch_column`].
#[derive(Clone, Copy)]
enum ScalarSwitchDomain {
    /// 8-bit `char` domain (`0..=255`, closed domain cardinality `256`).
    Char256,
    /// Tagged `int` (`closed_dom = None`) or `bool` (`closed_dom = Some(2)`) domain.
    IntOrBool {
        /// Closed domain cardinality when known (`Some(2)` for `bool`, `None` for open `int`).
        closed_dom: Option<usize>,
    },
}

/// Classifies a [`Constant`] pattern cell into its [`MatrixCellHead`].
///
/// # Arguments
/// * `cur` - Pattern [`PatId`] being classified.
/// * `c` - Borrowed [`Constant`].
///
/// # Returns
/// Classified `(remaining_opt_pat, MatrixCellHead)`.
fn classify_constant_cell(cur: PatId, c: &Constant) -> (Option<PatId>, MatrixCellHead) {
    match c {
        Constant::Bool(BoolLit::False) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![0],
                closed_dom: Some(2),
            },
        ),
        Constant::Bool(BoolLit::True) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![1],
                closed_dom: Some(2),
            },
        ),
        Constant::Int(lit, IntSuffix::Int63) => (
            Some(cur),
            MatrixCellHead::IntCases {
                vals: vec![OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(lit)).raw()],
                closed_dom: None,
            },
        ),
        Constant::Char(b) => (Some(cur), MatrixCellHead::CharCases(vec![i64::from(*b)])),
        Constant::Unit => (None, MatrixCellHead::Wild),
        Constant::Int(_, IntSuffix::Int32 | IntSuffix::Int64 | IntSuffix::NativeInt)
        | Constant::Float(_)
        | Constant::String(_)
        | Constant::RawString { .. } => (Some(cur), MatrixCellHead::SingleTest(cur)),
    }
}

/// Classifies a [`Pattern::Interval`] cell `lo ..= hi` into its [`MatrixCellHead`].
///
/// # Arguments
/// * `cur` - Pattern [`PatId`] being classified.
/// * `lo` - Lower bound [`Constant`].
/// * `hi` - Upper bound [`Constant`].
///
/// # Returns
/// Classified `(remaining_opt_pat, MatrixCellHead)`.
fn classify_interval_cell(
    cur: PatId,
    lo: &Constant,
    hi: &Constant,
) -> (Option<PatId>, MatrixCellHead) {
    let head = match (lo, hi) {
        (Constant::Char(lo_b), Constant::Char(hi_b)) => {
            if lo_b > hi_b {
                MatrixCellHead::Dead
            } else {
                MatrixCellHead::CharCases((*lo_b..=*hi_b).map(i64::from).collect())
            }
        }
        (Constant::Int(_, IntSuffix::Int63), Constant::Int(_, IntSuffix::Int63)) => {
            let lo_i = range_int_bound(lo);
            let hi_i = range_int_bound(hi);
            if lo_i > hi_i {
                MatrixCellHead::Dead
            } else if hi_i.checked_sub(lo_i).is_some_and(|span| span <= 64) {
                MatrixCellHead::IntCases {
                    vals: (lo_i..=hi_i).collect(),
                    closed_dom: None,
                }
            } else {
                MatrixCellHead::SingleTest(cur)
            }
        }
        _ => MatrixCellHead::SingleTest(cur),
    };
    (Some(cur), head)
}

/// Outcome of inspecting a named constructor pattern cell in [`classify_named_ctor_cell`].
enum NamedCtorPeelStep {
    /// Constructor was `[@@unboxed]` with an inner payload pattern that should continue peeling.
    ContinuePeeling(PatId, ScrutineeSpec),
    /// Constructor classification terminated with `(remaining_opt_pat, MatrixCellHead)`.
    Done(Option<PatId>, MatrixCellHead),
}

/// Classifies a [`ConstructorHead::Named`] cell or peels an `[@@unboxed]` single-payload wrapper.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cur` - Enclosing constructor [`PatId`].
/// * `qctor` - Qualified constructor identifier.
/// * `arg` - Optional payload [`PatId`].
/// * `scrut` - Current column [`ScrutineeSpec`].
///
/// # Returns
/// [`NamedCtorPeelStep`] indicating either an `[@@unboxed]` peel or final [`MatrixCellHead`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn classify_named_ctor_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cur: PatId,
    qctor: &QualIdent<UpperIdent>,
    arg: Option<PatId>,
    scrut: ScrutineeSpec,
) -> OlangResult<NamedCtorPeelStep> {
    let cname = qctor.name.as_str();
    let has_dyn_exn = has_dynamic_exn_stamp(ctx, qctor.module_path.as_ref(), cname);
    let default_desc = CtorDesc {
        runtime_tag: 0,
        arity: usize::from(arg.is_some()),
        unboxed: UnboxedFlag::Boxed,
        flavor: CtorFlavor::Adt,
        inline_fields: Vec::new(),
    };
    let sem_ty = scrut
        .sem_ty
        .or_else(|| ctx.typed.pat_types.get(&cur).copied());
    let desc = ctx
        .resolve_ctor_for_sem_ty(sem_ty, qctor.module_path.as_ref(), cname)
        .unwrap_or(default_desc);
    if !has_dyn_exn && desc.unboxed == UnboxedFlag::Unboxed {
        if let Some(sub) = arg {
            let sub_sem = ctx.typed.pat_types.get(&sub).copied();
            let coerced = sub_sem.map_or(scrut.val, |sty| {
                fb.hloml()
                    .coerce_to(scrut.val, crate::lower_type_id(&ctx.typed.arena, sty))
            });
            return Ok(NamedCtorPeelStep::ContinuePeeling(
                sub,
                ScrutineeSpec {
                    val: coerced,
                    sem_ty: sub_sem,
                },
            ));
        }
        return Ok(NamedCtorPeelStep::Done(None, MatrixCellHead::Wild));
    }
    if has_dyn_exn || desc.flavor != CtorFlavor::Adt {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::SingleTest(cur),
        ));
    }
    let Some(arg_pat) = arg else {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Immediate(desc.runtime_tag),
                sub_slots: Vec::new(),
            },
        ));
    };
    if let Some(sub_slots) =
        extract_adt_ctor_sub_slots(ctx.ast, arg_pat, desc.arity, &desc.inline_fields)?
    {
        return Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Block(desc.runtime_tag),
                sub_slots,
            },
        ));
    }
    Ok(NamedCtorPeelStep::Done(
        Some(cur),
        MatrixCellHead::SingleTest(cur),
    ))
}

/// Peels zero-test wrappers (`Var`, `Any`, `Unit`, `Alias`, `Constraint`, `UnpackModule`, `[@@unboxed]`)
/// on `opt_pat` against `col_scrut`, recording bindings into `bindings` and classifying the head test.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `opt_pat` - Cell pattern (`None` = already wildcard).
/// * `col_scrut` - Column [`ScrutineeSpec`].
/// * `guard_mode` - [`RowGuardPresence`] of the owning row.
/// * `bindings` - Mutable row [`PatBindings`] accumulating peeled bindings.
///
/// # Returns
/// Pair `(remaining_opt_pat, MatrixCellHead)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn peel_and_classify_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    opt_pat: Option<PatId>,
    col_scrut: ScrutineeSpec,
    guard_mode: RowGuardPresence,
    bindings: &mut PatBindings,
) -> OlangResult<(Option<PatId>, MatrixCellHead)> {
    let Some(mut cur) = opt_pat else {
        return Ok((None, MatrixCellHead::Wild));
    };
    let mut scrut = col_scrut;
    loop {
        let node = ctx.ast.get(cur)?;
        match &node.kind {
            Pattern::Any | Pattern::Extension { .. } => {
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Var(v) => {
                bindings.vals.insert(value_name_str(v), scrut.val);
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Alias { pat, alias } => {
                bindings.vals.insert(alias.as_str().to_owned(), scrut.val);
                cur = *pat;
            }
            Pattern::Constraint { pat: inner, .. }
            | Pattern::Attributed { pat: inner, .. }
            | Pattern::Open { pat: inner, .. } => {
                cur = *inner;
            }
            Pattern::UnpackModule { name, .. } => {
                if let Some(mod_ident) = name {
                    let mod_ssa = fb
                        .hloml()
                        .coerce_to(scrut.val, MlirType::Hloml(HlomlType::Module));
                    bindings.mods.insert(mod_ident.as_str().to_owned(), mod_ssa);
                }
                return Ok((None, MatrixCellHead::Wild));
            }
            Pattern::Or { left, right } => {
                if guard_mode == RowGuardPresence::Unguarded
                    && !pattern_contains_lazy(ctx.ast, *left)?
                    && !pattern_contains_lazy(ctx.ast, *right)?
                {
                    return Ok((Some(cur), MatrixCellHead::OrSplit(*left, *right)));
                }
                return Ok((Some(cur), MatrixCellHead::SingleTest(cur)));
            }
            Pattern::Tuple { items, .. } => {
                return Ok((Some(cur), MatrixCellHead::Tuple(items.clone())));
            }
            Pattern::Record { fields, .. } => {
                if let Some((next_pat, next_scrut)) =
                    try_peel_unboxed_record_cell(ctx, fb, fields, scrut, bindings)
                {
                    let Some(sub) = next_pat else {
                        return Ok((None, MatrixCellHead::Wild));
                    };
                    cur = sub;
                    scrut = next_scrut;
                    continue;
                }
                return Ok((Some(cur), MatrixCellHead::Record(fields.clone())));
            }
            Pattern::Lazy(inner) => return Ok((Some(cur), MatrixCellHead::Lazy(*inner))),
            Pattern::Constant(c) => return Ok(classify_constant_cell(cur, c)),
            Pattern::Interval { lo, hi } => return Ok(classify_interval_cell(cur, lo, hi)),
            Pattern::PolyVariant { tag, arg } => {
                return Ok((
                    Some(cur),
                    MatrixCellHead::PolyVar {
                        hashes: vec![compute_tag_hash_i64(tag.as_str())],
                        arg: *arg,
                    },
                ));
            }
            Pattern::TypeDispatch(qtype) => {
                return Ok(classify_type_dispatch_cell(ctx, cur, qtype.name.as_str()));
            }
            Pattern::Construct { ctor, arg, .. } => {
                match classify_ctor_head_cell(ctx, fb, cur, ctor, *arg, scrut)? {
                    NamedCtorPeelStep::ContinuePeeling(sub, next_scrut) => {
                        cur = sub;
                        scrut = next_scrut;
                    }
                    NamedCtorPeelStep::Done(rem, head) => return Ok((rem, head)),
                }
            }
            Pattern::Array { .. } | Pattern::Exception(_) | Pattern::Effect { .. } => {
                return Ok((Some(cur), MatrixCellHead::SingleTest(cur)));
            }
        }
    }
}

/// Classifies any [`ConstructorHead`] (`Nil`, `Cons`, or `Named`) into a [`NamedCtorPeelStep`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cur` - Enclosing constructor [`PatId`].
/// * `ctor` - [`ConstructorHead`] variant.
/// * `arg` - Optional payload [`PatId`].
/// * `scrut` - Current column [`ScrutineeSpec`].
///
/// # Returns
/// [`NamedCtorPeelStep`] indicating either an `[@@unboxed]` peel or final [`MatrixCellHead`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn classify_ctor_head_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cur: PatId,
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    scrut: ScrutineeSpec,
) -> OlangResult<NamedCtorPeelStep> {
    match ctor {
        ConstructorHead::Nil => Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Immediate(0),
                sub_slots: Vec::new(),
            },
        )),
        ConstructorHead::Cons(hd, tl) => Ok(NamedCtorPeelStep::Done(
            Some(cur),
            MatrixCellHead::AdtCtor {
                tag: AdtTagKind::Block(0),
                sub_slots: vec![(0, *hd), (1, *tl)],
            },
        )),
        ConstructorHead::Named(qctor) => classify_named_ctor_cell(ctx, fb, cur, qctor, arg, scrut),
    }
}

/// Peels empty or single-field `[@@unboxed]` record patterns before general record expansion.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fields` - Record field patterns on the cell.
/// * `scrut` - Current column [`ScrutineeSpec`].
/// * `bindings` - Mutable row [`PatBindings`].
///
/// # Returns
/// `Some((Some(sub_pat), next_scrut))` to continue peeling, `Some((None, scrut))` when fully discharged as `Wild`, or `None` for normal boxed records.
fn try_peel_unboxed_record_cell(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fields: &[RecordPatField],
    scrut: ScrutineeSpec,
    bindings: &mut PatBindings,
) -> Option<(Option<PatId>, ScrutineeSpec)> {
    if fields.is_empty() {
        return Some((None, scrut));
    }
    if let [rf] = fields {
        let fname = rf.field.name.as_str();
        if ctx
            .resolve_field_for_sem_ty(scrut.sem_ty, fname)
            .is_some_and(|m| m.unboxed == UnboxedFlag::Unboxed)
        {
            if let Some(sub) = rf.pat {
                let sub_sem = ctx.typed.pat_types.get(&sub).copied();
                let coerced = sub_sem.map_or(scrut.val, |sty| {
                    fb.hloml()
                        .coerce_to(scrut.val, crate::lower_type_id(&ctx.typed.arena, sty))
                });
                return Some((
                    Some(sub),
                    ScrutineeSpec {
                        val: coerced,
                        sem_ty: sub_sem,
                    },
                ));
            }
            bindings.vals.insert(fname.to_owned(), scrut.val);
            return Some((None, scrut));
        }
    }
    None
}

/// Classifies a `#poly_variant_type` [`Pattern::TypeDispatch`] cell into its sorted tag-hash [`MatrixCellHead`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `cur` - Enclosing [`PatId`].
/// * `type_name` - Dispatched polymorphic variant type name.
///
/// # Returns
/// Pair `(remaining_opt_pat, MatrixCellHead)`.
fn classify_type_dispatch_cell(
    ctx: &LowerCtx<'_>,
    cur: PatId,
    type_name: &str,
) -> (Option<PatId>, MatrixCellHead) {
    let tags = ctx
        .poly_type_tags
        .get(type_name)
        .cloned()
        .unwrap_or_default();
    if tags.is_empty() {
        return (None, MatrixCellHead::Wild);
    }
    let mut hashes: Vec<i64> = tags.iter().map(|t| compute_tag_hash_i64(t)).collect();
    hashes.sort_unstable();
    hashes.dedup();
    (Some(cur), MatrixCellHead::PolyVar { hashes, arg: None })
}

/// Normalizes all rows in `rows` across `cols`, expanding unguarded `OrSplit` cells in place and
/// pruning statically uninhabited `Dead` rows and rows following an unguarded all-wildcard row.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rows` - Input [`MatrixRow`] vector.
/// * `cols` - Active column [`ScrutineeSpec`] slice.
///
/// # Returns
/// Pair `(normalized_rows, per_row_per_col_heads)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
fn normalize_matrix_rows(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rows: Vec<MatrixRow>,
    cols: &[ScrutineeSpec],
) -> OlangResult<(Vec<MatrixRow>, Vec<Vec<MatrixCellHead>>)> {
    let mut work: Vec<MatrixRow> = rows.into_iter().rev().collect();
    let mut out_rows = Vec::new();
    let mut out_heads = Vec::new();

    'row_loop: while let Some(mut row) = work.pop() {
        let guard_mode = if row.guard.is_some() {
            RowGuardPresence::Guarded
        } else {
            RowGuardPresence::Unguarded
        };
        let mut heads = Vec::with_capacity(cols.len());
        let mut split_at: Option<(usize, PatId, PatId)> = None;
        for (j, (&col_scrut, cell_slot)) in cols.iter().zip(row.cells.iter_mut()).enumerate() {
            let (rem_pat, head) = peel_and_classify_cell(
                ctx,
                fb,
                *cell_slot,
                col_scrut,
                guard_mode,
                &mut row.bindings,
            )?;
            *cell_slot = rem_pat;
            match head {
                MatrixCellHead::Dead => continue 'row_loop,
                MatrixCellHead::OrSplit(left, right) => {
                    split_at = Some((j, left, right));
                    break;
                }
                other @ (MatrixCellHead::Wild
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::SingleTest(_)) => heads.push(other),
            }
        }
        if let Some((j, left, right)) = split_at {
            let mut right_row = row.clone();
            for slot in right_row.cells.iter_mut().skip(j).take(1) {
                *slot = Some(right);
            }
            for slot in row.cells.iter_mut().skip(j).take(1) {
                *slot = Some(left);
            }
            work.push(right_row);
            work.push(row);
            continue 'row_loop;
        }
        let stops_matrix = row.is_unguarded_all_wild();
        out_rows.push(row);
        out_heads.push(heads);
        if stops_matrix {
            break;
        }
    }
    Ok((out_rows, out_heads))
}

/// Removes columns that are `None` (`Wild`) across every row in `rows`.
///
/// # Arguments
/// * `rows` - Mutable [`MatrixRow`] vector.
/// * `cols` - Mutable [`ScrutineeSpec`] vector.
fn prune_all_wild_columns(rows: &mut [MatrixRow], cols: &mut Vec<ScrutineeSpec>) {
    if rows.is_empty() {
        return;
    }
    let keep: Vec<bool> = (0..cols.len())
        .map(|j| {
            rows.iter()
                .any(|r| r.cells.get(j).copied().flatten().is_some())
        })
        .collect();
    if keep.iter().all(|&k| k) {
        return;
    }
    let mut new_cols = Vec::with_capacity(cols.len());
    for (j, &c) in cols.iter().enumerate() {
        if keep.get(j).copied().unwrap_or(false) {
            new_cols.push(c);
        }
    }
    *cols = new_cols;
    for r in rows {
        let mut new_cells = Vec::with_capacity(cols.len());
        for (j, cell) in r.cells.drain(..).enumerate() {
            if keep.get(j).copied().unwrap_or(false) {
                new_cells.push(cell);
            }
        }
        r.cells = new_cells;
    }
}

/// Expands a `Tuple` column `col_idx` across `(rows, cols)`, aligning OCaml 5.4 labeled/reordered slots.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `top_items` - Top row's tuple element patterns.
/// * `rows` - Normalized [`MatrixRow`] vector.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
fn expand_tuple_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    top_items: &[(Option<LabelIdent>, PatId)],
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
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
        let max_arity = heads
            .iter()
            .filter_map(|rh| match rh.get(col_idx) {
                Some(MatrixCellHead::Tuple(it)) => Some(it.len()),
                _ => None,
            })
            .max()
            .unwrap_or(top_items.len());
        (0..max_arity)
            .map(|i| {
                let lbl = top_items
                    .get(i)
                    .and_then(|(l, _)| l.as_ref().map(|x| x.as_str().to_owned()));
                (lbl, None)
            })
            .collect()
    });
    let k = expected_slots.len();
    for (slot_i, (_, child_sem)) in expected_slots.iter().enumerate() {
        let idx_val = fb.hloml().const_int(i64::try_from(slot_i).unwrap_or(0));
        let elem = fb
            .hloml()
            .project_field(scrut.val, idx_val, MlirType::Hloml(HlomlType::Val));
        cols.push(ScrutineeSpec {
            val: elem,
            sem_ty: *child_sem,
        });
    }
    let mut new_rows = rows;
    for (r_idx, row) in new_rows.iter_mut().enumerate() {
        if let Some(MatrixCellHead::Tuple(items)) = heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                *slot = None;
            }
            let mut assigned: BTreeMap<usize, PatId> = BTreeMap::new();
            let mut used = BTreeSet::new();
            for (pos, (pat_lbl, sub_pat)) in items.iter().enumerate() {
                let want_lbl = pat_lbl.as_ref().map(LabelIdent::as_str);
                let target_idx = expected_slots
                    .iter()
                    .enumerate()
                    .find(|(i, (slot_lbl, _))| !used.contains(i) && slot_lbl.as_deref() == want_lbl)
                    .map_or(pos, |(i, _)| i);
                let _ = used.insert(target_idx);
                assigned.insert(target_idx, *sub_pat);
            }
            row.cells.extend((0..k).map(|i| assigned.get(&i).copied()));
        } else {
            row.cells.extend(std::iter::repeat_n(None, k));
        }
    }
    prune_all_wild_columns(&mut new_rows, &mut cols);
    (new_rows, cols)
}

/// Expands a `Record` column `col_idx` across `(rows, cols)`, projecting each referenced field once.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `rows` - Normalized [`MatrixRow`] vector.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
fn expand_record_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let mut field_order: Vec<String> = Vec::new();
    let mut field_seen: BTreeSet<String> = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::Record(rfs)) = rh.get(col_idx) {
            for rf in rfs {
                let fname = rf.field.name.as_str().to_owned();
                if field_seen.insert(fname.clone()) {
                    field_order.push(fname);
                }
            }
        }
    }
    let mut projected: Vec<(String, SsaVal)> = Vec::with_capacity(field_order.len());
    for fname in &field_order {
        let meta = ctx.resolve_field_for_sem_ty(scrut.sem_ty, fname);
        let slot = meta.as_ref().map_or(0, |m| m.slot_index);
        let idx = fb.hloml().const_int(slot);
        let fv = if meta.as_ref().is_some_and(|m| m.is_flat_float) {
            let fa = fb
                .hloml()
                .coerce_to(scrut.val, MlirType::Hloml(HlomlType::FloatArray));
            fb.hloml()
                .float_array_get(fa, idx, BoundsCheckMode::ProvablyInBounds)
        } else {
            fb.hloml()
                .project_field(scrut.val, idx, MlirType::Hloml(HlomlType::Val))
        };
        cols.push(ScrutineeSpec {
            val: fv,
            sem_ty: None,
        });
        projected.push((fname.clone(), fv));
    }
    let k = projected.len();
    let mut new_rows = rows;
    for (r_idx, row) in new_rows.iter_mut().enumerate() {
        if let Some(MatrixCellHead::Record(rfs)) = heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                *slot = None;
            }
            for rf in rfs {
                if rf.pat.is_none() {
                    let fname = rf.field.name.as_str();
                    for (n, fv) in &projected {
                        if n == fname {
                            row.bindings.vals.insert(fname.to_owned(), *fv);
                        }
                    }
                }
            }
            row.cells.extend(projected.iter().map(|(fname, _)| {
                rfs.iter()
                    .find(|rf| rf.field.name.as_str() == fname)
                    .and_then(|rf| rf.pat)
            }));
        } else {
            row.cells.extend(std::iter::repeat_n(None, k));
        }
    }
    prune_all_wild_columns(&mut new_rows, &mut cols);
    (new_rows, cols)
}

/// Product or `Lazy` column flavor selected for upfront expansion in [`compile_maranget_matrix`].
enum ExpandColKind {
    /// `lazy p` column requiring a single `hloml.force_lazy`.
    Lazy,
    /// Product tuple column with leading row items.
    Tuple(Vec<(Option<LabelIdent>, PatId)>),
    /// Boxed or flat-float product record column.
    Record,
}

/// Finds the first leading-row column in `heads` that expands a `Tuple`, `Record`, or `Lazy` cell.
///
/// # Arguments
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
///
/// # Returns
/// `Some((col_idx, ExpandColKind))` when row `0` contains a product or `Lazy` column.
fn find_expandable_column(heads: &[Vec<MatrixCellHead>]) -> Option<(usize, ExpandColKind)> {
    for top_heads in heads.iter().take(1) {
        for (idx, h) in top_heads.iter().enumerate() {
            match h {
                MatrixCellHead::Lazy(_) => return Some((idx, ExpandColKind::Lazy)),
                MatrixCellHead::Tuple(items) => {
                    return Some((idx, ExpandColKind::Tuple(items.clone())));
                }
                MatrixCellHead::Record(_) => return Some((idx, ExpandColKind::Record)),
                MatrixCellHead::Wild
                | MatrixCellHead::Dead
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::SingleTest(_) => {}
            }
        }
    }
    None
}

/// Expands a needed product (`Tuple`, `Record`) or `Lazy` column `col_idx` across the entire matrix,
/// projecting each tuple slot, record field, or `force_lazy` result **strictly once**.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `col_idx` - Column index in `cols` to expand.
/// * `kind` - [`ExpandColKind`] of `col_idx`.
/// * `rows` - Normalized [`MatrixRow`] slice.
/// * `heads` - Per-row [`MatrixCellHead`] matrix.
/// * `cols` - Active [`ScrutineeSpec`] vector.
///
/// # Returns
/// Expanded `(new_rows, new_cols)`.
fn expand_product_or_lazy_column(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    col_idx: usize,
    kind: &ExpandColKind,
    rows: Vec<MatrixRow>,
    heads: &[Vec<MatrixCellHead>],
    mut cols: Vec<ScrutineeSpec>,
) -> (Vec<MatrixRow>, Vec<ScrutineeSpec>) {
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    match kind {
        ExpandColKind::Lazy => {
            let forced_v = fb
                .hloml()
                .force_lazy(scrut.val, MlirType::Hloml(HlomlType::Val));
            cols.push(ScrutineeSpec {
                val: forced_v,
                sem_ty: None,
            });
            let mut new_rows = rows;
            for (r_idx, row) in new_rows.iter_mut().enumerate() {
                if let Some(MatrixCellHead::Lazy(inner)) =
                    heads.get(r_idx).and_then(|h| h.get(col_idx))
                {
                    for slot in row.cells.iter_mut().skip(col_idx).take(1) {
                        *slot = None;
                    }
                    row.cells.push(Some(*inner));
                } else {
                    row.cells.push(None);
                }
            }
            prune_all_wild_columns(&mut new_rows, &mut cols);
            (new_rows, cols)
        }
        ExpandColKind::Tuple(top_items) => {
            expand_tuple_column(ctx, fb, col_idx, top_items, rows, heads, cols)
        }
        ExpandColKind::Record => expand_record_column(ctx, fb, col_idx, rows, heads, cols),
    }
}

/// Dispatch strategy for a non-product, non-wild column selected by [`select_maranget_column`].
#[derive(Clone, Copy)]
enum SwitchColKind {
    /// Algebraic data type constructor tag switch.
    Adt,
    /// `63`-bit integer or `bool` switch (`closed_dom == Some(2)` for `bool`).
    Int {
        /// Closed domain cardinality when known.
        closed_dom: Option<usize>,
    },
    /// `8`-bit `char` switch (`closed_dom == 256`).
    Char,
    /// `31`-bit polymorphic variant tag-hash switch.
    PolyVar,
    /// Sequential binary pattern test on the leading row.
    SingleTest(PatId),
}

/// Selects the optimal needed column index via Maranget's prefix + branching (`P`) heuristic.
///
/// # Arguments
/// * `heads` - Non-empty per-row [`MatrixCellHead`] matrix whose row `0` has at least one non-wild cell.
///
/// # Returns
/// Pair `(selected_col_idx, SwitchColKind)`.
fn select_maranget_column(heads: &[Vec<MatrixCellHead>]) -> (usize, SwitchColKind) {
    let mut best_col = 0_usize;
    let mut best_kind = SwitchColKind::Int { closed_dom: None };
    let mut best_score = (0_usize, 0_usize);
    let mut found = false;
    for top_heads in heads.iter().take(1) {
        for (j, cell0) in top_heads.iter().enumerate() {
            let col_kind = match cell0 {
                MatrixCellHead::AdtCtor { .. } => SwitchColKind::Adt,
                MatrixCellHead::IntCases { closed_dom, .. } => SwitchColKind::Int {
                    closed_dom: *closed_dom,
                },
                MatrixCellHead::CharCases(_) => SwitchColKind::Char,
                MatrixCellHead::PolyVar { .. } => SwitchColKind::PolyVar,
                MatrixCellHead::SingleTest(pid) => SwitchColKind::SingleTest(*pid),
                MatrixCellHead::Wild
                | MatrixCellHead::Dead
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_) => continue,
            };
            let mut prefix_len = 0_usize;
            let mut prefix_open = true;
            let mut distinct_cases = BTreeSet::new();
            for rh in heads {
                for cell in rh.iter().skip(j).take(1) {
                    if matches!(cell, MatrixCellHead::Wild) {
                        prefix_open = false;
                        continue;
                    }
                    if prefix_open {
                        prefix_len = prefix_len.saturating_add(1);
                    }
                    match cell {
                        MatrixCellHead::AdtCtor {
                            tag: AdtTagKind::Immediate(t),
                            ..
                        } => {
                            distinct_cases.insert((0_u8, *t));
                        }
                        MatrixCellHead::AdtCtor {
                            tag: AdtTagKind::Block(t),
                            ..
                        } => {
                            distinct_cases.insert((1_u8, *t));
                        }
                        MatrixCellHead::IntCases { vals, .. } | MatrixCellHead::CharCases(vals) => {
                            for &v in vals {
                                distinct_cases.insert((2_u8, v));
                            }
                        }
                        MatrixCellHead::PolyVar { hashes, .. } => {
                            for &h in hashes {
                                distinct_cases.insert((3_u8, h));
                            }
                        }
                        MatrixCellHead::SingleTest(_)
                        | MatrixCellHead::Tuple(_)
                        | MatrixCellHead::Record(_)
                        | MatrixCellHead::Lazy(_)
                        | MatrixCellHead::OrSplit(_, _)
                        | MatrixCellHead::Dead
                        | MatrixCellHead::Wild => {}
                    }
                }
            }
            let score = (prefix_len, distinct_cases.len());
            if !found || score > best_score {
                found = true;
                best_col = j;
                best_kind = col_kind;
                best_score = score;
            }
        }
    }
    (best_col, best_kind)
}

/// Emits an optimal branch or multi-way `hloml.switch_int` -> `cf.switch` terminator over `case_entries`.
///
/// When `default_blk` is `None` (statically exhaustive closed domain), promotes the most frequent
/// target [`BlockId`] in `case_entries` to `default:` and elides all matching case entries.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut_imm` - Immediate `!hloml.int`, `!hloml.bool`, or `!hloml.char` selector [`SsaVal`].
/// * `case_entries` - Non-empty sorted `(case_val, target_blk)` dispatch entries.
/// * `default_blk` - Optional fallback [`BlockId`] (`None` iff `case_entries` exhausts the domain).
fn emit_domain_switch(
    fb: &mut FunctionBuilder,
    scrut_imm: SsaVal,
    case_entries: Vec<(i64, BlockId)>,
    default_blk: Option<BlockId>,
) {
    let effective_default = default_blk.unwrap_or_else(|| {
        let mut freq: BTreeMap<u32, (usize, BlockId)> = BTreeMap::new();
        for &(_, bid) in &case_entries {
            let entry = freq.entry(bid.raw()).or_insert((0, bid));
            entry.0 = entry.0.saturating_add(1);
        }
        let mut chosen = case_entries.last().map_or(BlockId::ENTRY, |&(_, bid)| bid);
        let mut best_cnt = 0_usize;
        for &(_, bid) in &case_entries {
            let cnt = freq.get(&bid.raw()).map_or(0, |&(c, _)| c);
            if cnt >= best_cnt {
                best_cnt = cnt;
                chosen = bid;
            }
        }
        chosen
    });

    let active: Vec<(i64, BlockId)> = case_entries
        .into_iter()
        .filter(|&(_, bid)| bid != effective_default)
        .collect();

    if active.is_empty() {
        fb.cf_br(effective_default, &[]);
        return;
    }
    if let [(val0, blk0)] = active.as_slice() {
        if scrut_imm.ty == MlirType::Hloml(HlomlType::Bool) {
            let cond = fb.hloml().bool_to_i1(scrut_imm);
            if *val0 == 1 {
                fb.cf_cond_br(cond, *blk0, &[], effective_default, &[]);
            } else {
                fb.cf_cond_br(cond, effective_default, &[], *blk0, &[]);
            }
            return;
        }
        let expected = if scrut_imm.ty == MlirType::Hloml(HlomlType::Char) {
            let byte = u8::try_from(*val0).unwrap_or(0);
            fb.hloml().const_char(byte)
        } else {
            fb.hloml().const_int(*val0)
        };
        let eq = fb.hloml().cmp(HlomlCmpPred::StructEq, scrut_imm, expected);
        let cond = fb.hloml().bool_to_i1(eq);
        fb.cf_cond_br(cond, *blk0, &[], effective_default, &[]);
        return;
    }

    let case_vals: Vec<i64> = active.iter().map(|(v, _)| *v).collect();
    let sel = fb.hloml().switch_int(scrut_imm, &case_vals);
    let cf_cases: Vec<(i64, BlockId, Vec<SsaVal>)> = active
        .into_iter()
        .map(|(v, b)| (v, b, Vec::new()))
        .collect();
    fb.cf_switch(sel, effective_default, &[], &cf_cases);
}

/// Key identifying a deduplicated specialized 0-arity scalar submatrix (`IntCases` / `CharCases`).
type ScalarSubmatrixKey = Vec<(
    usize,
    Vec<Option<PatId>>,
    Vec<(String, u32)>,
    Vec<(String, u32)>,
)>;

/// Computes the canonical deduplication key for a specialized scalar submatrix.
///
/// # Arguments
/// * `sub_rows` - Specialized [`MatrixRow`] slice.
///
/// # Returns
/// [`ScalarSubmatrixKey`] uniquely identifying control flow and SSA bindings of `sub_rows`.
fn scalar_submatrix_key(sub_rows: &[MatrixRow]) -> ScalarSubmatrixKey {
    sub_rows
        .iter()
        .map(|r| {
            let vals: Vec<(String, u32)> = r
                .bindings
                .vals
                .iter()
                .map(|(k, v)| (k.clone(), v.id))
                .collect();
            let mods: Vec<(String, u32)> = r
                .bindings
                .mods
                .iter()
                .map(|(k, v)| (k.clone(), v.id))
                .collect();
            (r.arm_idx, r.cells.clone(), vals, mods)
        })
        .collect()
}

/// Specializes `rows` at `col_idx` for a single scalar constant `cv` in `domain`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `domain` - [`ScalarSwitchDomain`] (`Char256` or `IntOrBool`).
/// * `cv` - Scalar constant being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Specialized [`MatrixRow`] vector for `cv`.
fn specialize_scalar_subrows(
    col_idx: usize,
    domain: ScalarSwitchDomain,
    cv: i64,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> Vec<MatrixRow> {
    let is_char = matches!(domain, ScalarSwitchDomain::Char256);
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        let keep_cleared = match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            None | Some(MatrixCellHead::Wild) => Some(true),
            Some(MatrixCellHead::CharCases(vs)) if is_char => vs.contains(&cv).then_some(true),
            Some(MatrixCellHead::IntCases { vals, .. }) if !is_char => {
                vals.contains(&cv).then_some(true)
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => Some(false),
        };
        if let Some(clear_col) = keep_cleared {
            let mut cloned = row.clone();
            if clear_col {
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
            }
            let stops = cloned.is_unguarded_all_wild();
            sub_rows.push(cloned);
            if stops {
                break;
            }
        }
    }
    sub_rows
}

/// Compiles a scalar (`int`, `bool`, or `char`) multi-way switch column `col_idx` in the Maranget tree.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `domain` - [`ScalarSwitchDomain`] (`Char256` or `IntOrBool`).
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
fn compile_scalar_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    domain: ScalarSwitchDomain,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let (is_char, closed_dom) = match domain {
        ScalarSwitchDomain::Char256 => (true, Some(256)),
        ScalarSwitchDomain::IntOrBool { closed_dom } => (false, closed_dom),
    };
    let mut all_vals = BTreeSet::new();
    for rh in heads {
        match rh.get(col_idx) {
            Some(MatrixCellHead::CharCases(vs)) if is_char => all_vals.extend(vs.iter().copied()),
            Some(MatrixCellHead::IntCases { vals, .. }) if !is_char => {
                all_vals.extend(vals.iter().copied());
            }
            _ => {}
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_blks: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut pending_submatrices: Vec<(BlockId, Vec<MatrixRow>, Vec<ScrutineeSpec>)> = Vec::new();
    let mut case_entries: Vec<(i64, BlockId)> = Vec::with_capacity(all_vals.len());

    for &cv in &all_vals {
        let mut sub_rows = specialize_scalar_subrows(col_idx, domain, cv, rows, heads);
        let key = scalar_submatrix_key(&sub_rows);
        let target_blk = if let Some(&existing) = dedup_blks.get(&key) {
            existing
        } else {
            let (b_id, _) = fb.create_block(&[]);
            dedup_blks.insert(key, b_id);
            let mut sub_cols = cols.to_vec();
            prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
            pending_submatrices.push((b_id, sub_rows, sub_cols));
            b_id
        };
        case_entries.push((cv, target_blk));
    }

    let default_blk = if closed_dom == Some(all_vals.len()) {
        None
    } else {
        let mut def_rows = Vec::new();
        for (r_idx, row) in rows.iter().enumerate() {
            let matched_domain = matches!(
                (is_char, heads.get(r_idx).and_then(|h| h.get(col_idx))),
                (true, Some(MatrixCellHead::CharCases(_)))
                    | (false, Some(MatrixCellHead::IntCases { .. }))
            );
            if !matched_domain {
                let cloned = row.clone();
                let stops = cloned.is_unguarded_all_wild();
                def_rows.push(cloned);
                if stops {
                    break;
                }
            }
        }
        let key = scalar_submatrix_key(&def_rows);
        if let Some(&existing) = dedup_blks.get(&key) {
            Some(existing)
        } else {
            let (b_id, _) = fb.create_block(&[]);
            let mut def_cols = cols.to_vec();
            prune_all_wild_columns(&mut def_rows, &mut def_cols);
            pending_submatrices.push((b_id, def_rows, def_cols));
            Some(b_id)
        }
    };

    fb.switch_to_block(entry_blk)?;
    let target_ty = if is_char {
        MlirType::Hloml(HlomlType::Char)
    } else if closed_dom == Some(2) {
        MlirType::Hloml(HlomlType::Bool)
    } else {
        MlirType::Hloml(HlomlType::Int)
    };
    let scrut_imm = fb.hloml().coerce_to(scrut.val, target_ty);
    emit_domain_switch(fb, scrut_imm, case_entries, default_blk);

    for (b_id, sub_rows, sub_cols) in pending_submatrices {
        fb.switch_to_block(b_id)?;
        compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
    }
    Ok(())
}

/// Collects the specialized submatrix rows and referenced payload slot offsets for `target_tag` at `col_idx`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `target_tag` - [`AdtTagKind`] being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Pair `(ordered_payload_slots, specialized_sub_rows)`.
fn collect_specialized_adt_subrows(
    col_idx: usize,
    target_tag: AdtTagKind,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> (Vec<i64>, Vec<MatrixRow>) {
    let mut needed_slots = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::AdtCtor { tag, sub_slots }) = rh.get(col_idx)
            && *tag == target_tag
        {
            for &(slot_i, _) in sub_slots {
                needed_slots.insert(slot_i);
            }
        }
    }
    let ordered_slots: Vec<i64> = needed_slots.into_iter().collect();
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            Some(MatrixCellHead::AdtCtor { tag, sub_slots }) => {
                if *tag != target_tag {
                    continue;
                }
                let mut cloned = row.clone();
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
                for &want_slot in &ordered_slots {
                    let sub_pat = sub_slots
                        .iter()
                        .find(|&&(s, _)| s == want_slot)
                        .map(|&(_, p)| p);
                    cloned.cells.push(sub_pat);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            None | Some(MatrixCellHead::Wild) => {
                let mut cloned = row.clone();
                cloned
                    .cells
                    .extend(std::iter::repeat_n(None, ordered_slots.len()));
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::PolyVar { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => {
                let mut cloned = row.clone();
                cloned
                    .cells
                    .extend(std::iter::repeat_n(None, ordered_slots.len()));
                sub_rows.push(cloned);
            }
        }
    }
    (ordered_slots, sub_rows)
}

/// Specializes `(rows, heads, cols)` at `col_idx` for a single [`AdtTagKind`] constructor into a new block.
///
/// Projects any referenced block payload slots **strictly once** inside the constructor's target block.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Switched column index.
/// * `target_tag` - [`AdtTagKind`] being specialized.
/// * `matrix` - `(rows, heads, cols)` parent matrix.
/// * `dedup_imm` - Deduplication cache for 0-arity immediate constructor submatrices.
///
/// # Returns
/// Target [`BlockId`] for `target_tag`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
fn specialize_adt_tag_arm(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    target_tag: AdtTagKind,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
    dedup_imm: &mut BTreeMap<ScalarSubmatrixKey, BlockId>,
) -> OlangResult<BlockId> {
    let (rows, heads, cols) = matrix;
    let scrut_val = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT).val;
    let (ordered_slots, mut sub_rows) =
        collect_specialized_adt_subrows(col_idx, target_tag, rows, heads);

    if ordered_slots.is_empty() {
        let key = scalar_submatrix_key(&sub_rows);
        if let Some(&existing) = dedup_imm.get(&key) {
            return Ok(existing);
        }
        let (arm_blk, _) = fb.create_block(&[]);
        dedup_imm.insert(key, arm_blk);
        fb.switch_to_block(arm_blk)?;
        let mut sub_cols = cols.to_vec();
        prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
        compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
        return Ok(arm_blk);
    }

    let (arm_blk, _) = fb.create_block(&[]);
    fb.switch_to_block(arm_blk)?;
    let mut sub_cols = cols.to_vec();
    for (ord_pos, &slot_i) in ordered_slots.iter().enumerate() {
        let pos = cols.len().saturating_add(ord_pos);
        let child_sem = sub_rows
            .iter()
            .filter_map(|r| r.cells.get(pos).copied().flatten())
            .find_map(|pid| ctx.typed.pat_types.get(&pid).copied());
        let idx_v = fb.hloml().const_int(slot_i);
        let fv = fb
            .hloml()
            .project_field(scrut_val, idx_v, MlirType::Hloml(HlomlType::Val));
        sub_cols.push(ScrutineeSpec {
            val: fv,
            sem_ty: child_sem,
        });
    }
    prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
    compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
    Ok(arm_blk)
}

/// Bundled immediate/block ADT dispatch tables and fallback targets for [`emit_adt_tag_partition_dispatch`].
struct AdtPartitionDispatch {
    /// Scrutinee [`SsaVal`].
    scrut_val: SsaVal,
    /// Closed ADT `(total_immediate_ctors, total_block_ctors)` counts when statically closed.
    adt_counts: Option<(usize, usize)>,
    /// Specialized `(imm_tag, target_blk)` arms.
    imm_entries: Vec<(i64, BlockId)>,
    /// Specialized `(blk_tag, target_blk)` arms.
    blk_entries: Vec<(i64, BlockId)>,
    /// Fallback block when neither immediate nor block arm matches.
    shared_default_blk: Option<BlockId>,
    /// Fallback block for immediate dispatch (`None` when immediate domain is exhausted).
    imm_def: Option<BlockId>,
    /// Fallback block for block dispatch (`None` when block domain is exhausted).
    blk_def: Option<BlockId>,
}

/// Emits the entry-block immediate-vs-block tag partition and `hloml.switch_int` jump tables for [`AdtPartitionDispatch`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `entry_blk` - Entry [`BlockId`] of the ADT switch node.
/// * `disp` - [`AdtPartitionDispatch`] specification.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if switching blocks fails.
fn emit_adt_tag_partition_dispatch(
    fb: &mut FunctionBuilder,
    entry_blk: BlockId,
    disp: AdtPartitionDispatch,
) -> OlangResult<()> {
    fb.switch_to_block(entry_blk)?;
    if disp.blk_entries.is_empty() {
        if disp.adt_counts.is_some_and(|(_, tb)| tb == 0) {
            let scrut_i = fb
                .hloml()
                .coerce_to(disp.scrut_val, MlirType::Hloml(HlomlType::Int));
            emit_domain_switch(fb, scrut_i, disp.imm_entries, disp.imm_def);
        } else {
            let tag = fb.hloml().read_tag(disp.scrut_val);
            emit_domain_switch(fb, tag, disp.imm_entries, disp.shared_default_blk);
        }
    } else if disp.imm_entries.is_empty() {
        let tag = fb.hloml().read_tag(disp.scrut_val);
        let c4096 = fb.hloml().const_int(4096);
        let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
        let only_blk_def = if disp.adt_counts.is_some_and(|(ti, _)| ti == 0) {
            disp.blk_def
        } else {
            disp.shared_default_blk
        };
        emit_domain_switch(fb, btag, disp.blk_entries, only_blk_def);
    } else if disp.imm_def.is_none() && disp.imm_entries.len() == 1 {
        let &(imm_t, imm_b) = disp.imm_entries.first().unwrap_or(&(0, entry_blk));
        let s_val = fb
            .hloml()
            .coerce_to(disp.scrut_val, MlirType::Hloml(HlomlType::Val));
        let c_tag = fb.hloml().const_int(imm_t);
        let t_val = fb.hloml().coerce_to(c_tag, MlirType::Hloml(HlomlType::Val));
        let eq = fb.hloml().cmp(HlomlCmpPred::PhysEq, s_val, t_val);
        let cond = fb.hloml().bool_to_i1(eq);
        if disp.blk_def.is_none() && disp.blk_entries.len() == 1 {
            let &(_, blk_b) = disp.blk_entries.first().unwrap_or(&(0, entry_blk));
            fb.cf_cond_br(cond, imm_b, &[], blk_b, &[]);
        } else {
            let (blk_disp, _) = fb.create_block(&[]);
            fb.cf_cond_br(cond, imm_b, &[], blk_disp, &[]);
            fb.switch_to_block(blk_disp)?;
            let tag = fb.hloml().read_tag(disp.scrut_val);
            let c4096 = fb.hloml().const_int(4096);
            let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
            emit_domain_switch(fb, btag, disp.blk_entries, disp.blk_def);
        }
    } else {
        let tag = fb.hloml().read_tag(disp.scrut_val);
        let c4096 = fb.hloml().const_int(4096);
        let is_imm = fb.hloml().cmp(HlomlCmpPred::Lt, tag, c4096);
        let is_imm_i1 = fb.hloml().bool_to_i1(is_imm);
        let (imm_disp, _) = fb.create_block(&[]);
        let (blk_disp, _) = fb.create_block(&[]);
        fb.cf_cond_br(is_imm_i1, imm_disp, &[], blk_disp, &[]);

        fb.switch_to_block(imm_disp)?;
        emit_domain_switch(fb, tag, disp.imm_entries, disp.imm_def);

        fb.switch_to_block(blk_disp)?;
        let btag = fb.hloml().int_binop(HlomlIntBinOp::Sub, tag, c4096);
        emit_domain_switch(fb, btag, disp.blk_entries, disp.blk_def);
    }
    Ok(())
}

/// Compiles an ADT constructor column `col_idx`, partitioning immediate vs block constructors **once**
/// and emitting dense `0`-based `hloml.switch_int` -> `cf.switch` (`llvm.switch`) jump tables.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
fn compile_adt_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let adt_counts = closed_adt_counts(ctx, scrut.sem_ty);

    let mut imm_tags = BTreeSet::new();
    let mut blk_tags = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::AdtCtor { tag, .. }) = rh.get(col_idx) {
            match *tag {
                AdtTagKind::Immediate(t) => {
                    imm_tags.insert(t);
                }
                AdtTagKind::Block(t) => {
                    blk_tags.insert(t);
                }
            }
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_imm: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut imm_entries = Vec::with_capacity(imm_tags.len());
    for &t in &imm_tags {
        let tag = AdtTagKind::Immediate(t);
        let b_id = specialize_adt_tag_arm(ctx, fb, acc, col_idx, tag, matrix, &mut dedup_imm)?;
        imm_entries.push((t, b_id));
    }
    let mut blk_entries = Vec::with_capacity(blk_tags.len());
    for &t in &blk_tags {
        let tag = AdtTagKind::Block(t);
        let b_id = specialize_adt_tag_arm(ctx, fb, acc, col_idx, tag, matrix, &mut dedup_imm)?;
        blk_entries.push((t, b_id));
    }

    let imm_exhausted = adt_counts.is_some_and(|(ti, _)| imm_tags.len() == ti);
    let blk_exhausted = adt_counts.is_some_and(|(_, tb)| blk_tags.len() == tb);
    let shared_default_blk = if imm_exhausted && blk_exhausted {
        None
    } else {
        let mut def_rows = Vec::new();
        for (r_idx, row) in rows.iter().enumerate() {
            if !matches!(
                heads.get(r_idx).and_then(|h| h.get(col_idx)),
                Some(MatrixCellHead::AdtCtor { .. })
            ) {
                let cloned = row.clone();
                let stops = cloned.is_unguarded_all_wild();
                def_rows.push(cloned);
                if stops {
                    break;
                }
            }
        }
        let key = scalar_submatrix_key(&def_rows);
        if let Some(&existing) = dedup_imm.get(&key) {
            Some(existing)
        } else {
            let (def_b, _) = fb.create_block(&[]);
            fb.switch_to_block(def_b)?;
            let mut def_cols = cols.to_vec();
            prune_all_wild_columns(&mut def_rows, &mut def_cols);
            compile_maranget_matrix(ctx, fb, acc, def_rows, def_cols)?;
            Some(def_b)
        }
    };

    emit_adt_tag_partition_dispatch(
        fb,
        entry_blk,
        AdtPartitionDispatch {
            scrut_val: scrut.val,
            adt_counts,
            imm_entries,
            blk_entries,
            shared_default_blk,
            imm_def: if imm_exhausted {
                None
            } else {
                shared_default_blk
            },
            blk_def: if blk_exhausted {
                None
            } else {
                shared_default_blk
            },
        },
    )
}

/// Collects the specialized submatrix rows for polymorphic-variant hash `hv` at `col_idx`.
///
/// # Arguments
/// * `col_idx` - Switched column index.
/// * `hv` - 31-bit polymorphic variant tag hash being specialized.
/// * `rows` - Parent [`MatrixRow`] slice.
/// * `heads` - Parent [`MatrixCellHead`] matrix.
///
/// # Returns
/// Pair `(has_payload_column, specialized_sub_rows)`.
fn collect_specialized_poly_var_subrows(
    col_idx: usize,
    hv: i64,
    rows: &[MatrixRow],
    heads: &[Vec<MatrixCellHead>],
) -> (bool, Vec<MatrixRow>) {
    let has_payload = heads.iter().any(|rh| {
        matches!(
            rh.get(col_idx),
            Some(MatrixCellHead::PolyVar { hashes, arg: Some(_) }) if hashes.contains(&hv)
        )
    });
    let mut sub_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        match heads.get(r_idx).and_then(|h| h.get(col_idx)) {
            Some(MatrixCellHead::PolyVar { hashes, arg }) => {
                if !hashes.contains(&hv) {
                    continue;
                }
                let mut cloned = row.clone();
                for slot in cloned.cells.iter_mut().skip(col_idx).take(1) {
                    *slot = None;
                }
                if has_payload {
                    cloned.cells.push(*arg);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            None | Some(MatrixCellHead::Wild) => {
                let mut cloned = row.clone();
                if has_payload {
                    cloned.cells.push(None);
                }
                let stops = cloned.is_unguarded_all_wild();
                sub_rows.push(cloned);
                if stops {
                    break;
                }
            }
            Some(
                MatrixCellHead::SingleTest(_)
                | MatrixCellHead::IntCases { .. }
                | MatrixCellHead::CharCases(_)
                | MatrixCellHead::AdtCtor { .. }
                | MatrixCellHead::Tuple(_)
                | MatrixCellHead::Record(_)
                | MatrixCellHead::Lazy(_)
                | MatrixCellHead::OrSplit(_, _)
                | MatrixCellHead::Dead,
            ) => {
                let mut cloned = row.clone();
                if has_payload {
                    cloned.cells.push(None);
                }
                sub_rows.push(cloned);
            }
        }
    }
    (has_payload, sub_rows)
}

/// Compiles a 31-bit polymorphic variant hash switch column `col_idx` via `hloml.poly_var_hash` + `hloml.switch_int`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `matrix` - `(rows, heads, cols)` matrix state.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if recursive matrix compilation fails.
fn compile_poly_var_switch_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    matrix: (&[MatrixRow], &[Vec<MatrixCellHead>], &[ScrutineeSpec]),
) -> OlangResult<()> {
    let (rows, heads, cols) = matrix;
    let scrut_val = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT).val;

    let mut all_hashes = BTreeSet::new();
    for rh in heads {
        if let Some(MatrixCellHead::PolyVar { hashes, .. }) = rh.get(col_idx) {
            all_hashes.extend(hashes.iter().copied());
        }
    }

    let entry_blk = fb.current_block();
    let mut dedup_nullary: BTreeMap<ScalarSubmatrixKey, BlockId> = BTreeMap::new();
    let mut case_entries = Vec::with_capacity(all_hashes.len());

    for &hv in &all_hashes {
        let (has_payload, mut sub_rows) =
            collect_specialized_poly_var_subrows(col_idx, hv, rows, heads);
        let target_blk = if has_payload {
            let (b_id, _) = fb.create_block(&[]);
            fb.switch_to_block(b_id)?;
            let idx1 = fb.hloml().const_int(1);
            let payload =
                fb.hloml()
                    .project_field(scrut_val, idx1, MlirType::Hloml(HlomlType::Val));
            let child_sem = sub_rows
                .iter()
                .filter_map(|r| r.cells.get(cols.len()).copied().flatten())
                .find_map(|pid| ctx.typed.pat_types.get(&pid).copied());
            let mut sub_cols = cols.to_vec();
            sub_cols.push(ScrutineeSpec {
                val: payload,
                sem_ty: child_sem,
            });
            prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
            compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
            b_id
        } else {
            let key = scalar_submatrix_key(&sub_rows);
            if let Some(&existing) = dedup_nullary.get(&key) {
                existing
            } else {
                let (b_id, _) = fb.create_block(&[]);
                dedup_nullary.insert(key, b_id);
                fb.switch_to_block(b_id)?;
                let mut sub_cols = cols.to_vec();
                prune_all_wild_columns(&mut sub_rows, &mut sub_cols);
                compile_maranget_matrix(ctx, fb, acc, sub_rows, sub_cols)?;
                b_id
            }
        };
        case_entries.push((hv, target_blk));
    }

    let mut def_rows = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        if !matches!(
            heads.get(r_idx).and_then(|h| h.get(col_idx)),
            Some(MatrixCellHead::PolyVar { .. })
        ) {
            let cloned = row.clone();
            let stops = cloned.is_unguarded_all_wild();
            def_rows.push(cloned);
            if stops {
                break;
            }
        }
    }
    let def_key = scalar_submatrix_key(&def_rows);
    let def_blk = if let Some(&existing) = dedup_nullary.get(&def_key) {
        existing
    } else {
        let (b_id, _) = fb.create_block(&[]);
        fb.switch_to_block(b_id)?;
        let mut def_cols = cols.to_vec();
        prune_all_wild_columns(&mut def_rows, &mut def_cols);
        compile_maranget_matrix(ctx, fb, acc, def_rows, def_cols)?;
        b_id
    };

    fb.switch_to_block(entry_blk)?;
    let pv_hash = fb.hloml().poly_var_hash(scrut_val);
    emit_domain_switch(fb, pv_hash, case_entries, Some(def_blk));
    Ok(())
}

/// Compiles a single-row test cell (`MatrixCellHead::SingleTest`) on the leading row of `full_rows` at `col_idx`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `col_idx` - Selected column index.
/// * `pat_id` - Single-test [`PatId`] in the leading row.
/// * `full_rows` - Non-empty normalized [`MatrixRow`] vector.
/// * `cols` - Active [`ScrutineeSpec`] column vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern lowering fails.
fn compile_single_test_column(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    col_idx: usize,
    pat_id: PatId,
    mut full_rows: Vec<MatrixRow>,
    cols: Vec<ScrutineeSpec>,
) -> OlangResult<()> {
    let rest_rows: Vec<MatrixRow> = full_rows.drain(1..).collect();
    let scrut = cols.get(col_idx).copied().unwrap_or(DUMMY_SCRUT);
    let (miss_blk, _) = fb.create_block(&[]);
    let mut hit_rows = Vec::with_capacity(rest_rows.len().saturating_add(1));
    let mut stops = false;
    for mut top_row in full_rows {
        compile_single_pattern(ctx, fb, pat_id, scrut, miss_blk, &mut top_row.bindings)?;
        for slot in top_row.cells.iter_mut().skip(col_idx).take(1) {
            *slot = None;
        }
        stops = top_row.is_unguarded_all_wild();
        hit_rows.push(top_row);
    }
    if !stops {
        hit_rows.extend(rest_rows.clone());
    }
    let mut hit_cols = cols.clone();
    prune_all_wild_columns(&mut hit_rows, &mut hit_cols);
    compile_maranget_matrix(ctx, fb, acc, hit_rows, hit_cols)?;

    fb.switch_to_block(miss_blk)?;
    let mut miss_rows = rest_rows;
    let mut miss_cols = cols;
    prune_all_wild_columns(&mut miss_rows, &mut miss_cols);
    compile_maranget_matrix(ctx, fb, acc, miss_rows, miss_cols)
}

/// Recursively compiles a Maranget pattern matrix `(rows, cols)` into an optimal decision-tree CFG.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `acc` - Mutable [`MarangetTreeAcc`].
/// * `rows` - Active [`MatrixRow`] vector.
/// * `cols` - Active [`ScrutineeSpec`] column vector.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern or guard lowering fails.
fn compile_maranget_matrix(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    acc: &mut MarangetTreeAcc,
    rows: Vec<MatrixRow>,
    cols: Vec<ScrutineeSpec>,
) -> OlangResult<()> {
    let (norm_rows, heads) = normalize_matrix_rows(ctx, fb, rows, &cols)?;
    let mut row_iter = norm_rows.into_iter();
    let Some(top_row) = row_iter.next() else {
        acc.fail_preds.push(fb.current_block());
        return Ok(());
    };
    let rest_rows: Vec<MatrixRow> = row_iter.collect();

    if top_row.cells.iter().all(Option::is_none) {
        if let Some(guard_id) = top_row.guard {
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            install_bindings(ctx, &top_row.bindings);
            let g_res = lower_expr(ctx, fb, guard_id);
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            let g_val = g_res?;
            let g_i1 = fb.hloml().bool_to_i1(g_val);
            let (hit_blk, _) = fb.create_block(&[]);
            let (miss_blk, _) = fb.create_block(&[]);
            fb.cf_cond_br(g_i1, hit_blk, &[], miss_blk, &[]);
            for hits in acc.arm_hits.iter_mut().skip(top_row.arm_idx).take(1) {
                hits.push((hit_blk, top_row.bindings.clone()));
            }
            fb.switch_to_block(miss_blk)?;
            return compile_maranget_matrix(ctx, fb, acc, rest_rows, cols);
        }
        for hits in acc.arm_hits.iter_mut().skip(top_row.arm_idx).take(1) {
            hits.push((fb.current_block(), top_row.bindings.clone()));
        }
        return Ok(());
    }

    let mut full_rows = Vec::with_capacity(rest_rows.len().saturating_add(1));
    full_rows.push(top_row);
    full_rows.extend(rest_rows);

    if let Some((expand_col, expand_kind)) = find_expandable_column(&heads) {
        let (exp_rows, exp_cols) = expand_product_or_lazy_column(
            ctx,
            fb,
            expand_col,
            &expand_kind,
            full_rows,
            &heads,
            cols,
        );
        return compile_maranget_matrix(ctx, fb, acc, exp_rows, exp_cols);
    }

    let (col_idx, col_kind) = select_maranget_column(&heads);
    match col_kind {
        SwitchColKind::Adt => {
            compile_adt_switch_column(ctx, fb, acc, col_idx, (&full_rows, &heads, &cols))
        }
        SwitchColKind::Int { closed_dom } => compile_scalar_switch_column(
            ctx,
            fb,
            acc,
            col_idx,
            ScalarSwitchDomain::IntOrBool { closed_dom },
            (&full_rows, &heads, &cols),
        ),
        SwitchColKind::Char => compile_scalar_switch_column(
            ctx,
            fb,
            acc,
            col_idx,
            ScalarSwitchDomain::Char256,
            (&full_rows, &heads, &cols),
        ),
        SwitchColKind::PolyVar => {
            compile_poly_var_switch_column(ctx, fb, acc, col_idx, (&full_rows, &heads, &cols))
        }
        SwitchColKind::SingleTest(pat_id) => {
            compile_single_test_column(ctx, fb, acc, col_idx, pat_id, full_rows, cols)
        }
    }
}

/// Materializes a shared multi-predecessor RHS block with SSA block arguments for a single [`MatchArm`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arm_pat` - Arm pattern [`PatId`] used to collect bound variable names.
/// * `rhs_id` - Arm RHS [`ExprId`].
/// * `hits` - Multi-predecessor `(pred_blk, bindings)` hits reaching this arm.
/// * `join_target` - Pair `(join_blk, res_ty)` receiving the coerced RHS value.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if pattern variable traversal or RHS lowering fails.
fn materialize_multi_hit_arm_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arm_pat: PatId,
    rhs_id: ExprId,
    hits: &[(BlockId, PatBindings)],
    join_target: (BlockId, MlirType),
) -> OlangResult<()> {
    let (join_blk, res_ty) = join_target;
    let mut val_names_set = BTreeSet::new();
    let mut mod_names_set = BTreeSet::new();
    collect_pattern_vars(ctx.ast, arm_pat, &mut val_names_set)?;
    for (_, b) in hits {
        val_names_set.extend(b.vals.keys().cloned());
        mod_names_set.extend(b.mods.keys().cloned());
    }
    let val_names: Vec<String> = val_names_set.into_iter().collect();
    let mod_names: Vec<String> = mod_names_set.into_iter().collect();

    let mut param_tys = Vec::with_capacity(val_names.len().saturating_add(mod_names.len()));
    for name in &val_names {
        let mut common_ty: Option<MlirType> = None;
        let mut mixed = false;
        for (_, b) in hits {
            if let Some(sv) = b.vals.get(name) {
                match common_ty {
                    None => common_ty = Some(sv.ty),
                    Some(prev) if prev != sv.ty => mixed = true,
                    Some(_) => {}
                }
            } else {
                mixed = true;
            }
        }
        let chosen_ty = if mixed {
            MlirType::Hloml(HlomlType::Val)
        } else {
            common_ty.unwrap_or(MlirType::Hloml(HlomlType::Val))
        };
        param_tys.push(chosen_ty);
    }
    param_tys.extend(std::iter::repeat_n(
        MlirType::Hloml(HlomlType::Module),
        mod_names.len(),
    ));

    let (arm_rhs_blk, arm_params) = fb.create_block(&param_tys);
    for (pred_blk, binds) in hits {
        fb.switch_to_block(*pred_blk)?;
        let mut edge_args = Vec::with_capacity(param_tys.len());
        for (idx, name) in val_names.iter().enumerate() {
            let want_ty = param_tys
                .get(idx)
                .copied()
                .unwrap_or(MlirType::Hloml(HlomlType::Val));
            let raw_v = binds
                .vals
                .get(name)
                .copied()
                .unwrap_or_else(|| fb.hloml().const_unit());
            edge_args.push(fb.hloml().coerce_to(raw_v, want_ty));
        }
        for mname in &mod_names {
            let raw_m = binds
                .mods
                .get(mname)
                .copied()
                .unwrap_or_else(|| fb.hloml().const_unit());
            edge_args.push(
                fb.hloml()
                    .coerce_to(raw_m, MlirType::Hloml(HlomlType::Module)),
            );
        }
        fb.cf_br(arm_rhs_blk, &edge_args);
    }

    fb.switch_to_block(arm_rhs_blk)?;
    let mut joined_binds = PatBindings::default();
    let val_cnt = val_names.len();
    for (name, &p_ssa) in val_names.into_iter().zip(arm_params.iter()) {
        joined_binds.vals.insert(name, p_ssa);
    }
    for (mname, m_ssa) in mod_names
        .into_iter()
        .zip(arm_params.into_iter().skip(val_cnt))
    {
        joined_binds.mods.insert(mname, m_ssa);
    }
    let saved_vals = ctx.val_env.clone();
    let saved_mods = ctx.mod_env.clone();
    install_bindings(ctx, &joined_binds);
    let rhs_res = lower_expr(ctx, fb, rhs_id);
    ctx.val_env = saved_vals;
    ctx.mod_env = saved_mods;
    let v = rhs_res?;
    let coerced = fb.hloml().coerce_to(v, res_ty);
    fb.cf_br(join_blk, &[coerced]);
    Ok(())
}

/// Emits shared per-arm RHS blocks and optional `Match_failure` fallback block from `acc`, joining into `res_ty`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `val_arms` - Original value [`MatchArm`] slice.
/// * `acc` - Completed [`MarangetTreeAcc`].
/// * `res_ty` - Joined result [`MlirType`].
/// * `match_span` - Source [`SourceSpan`] for `Match_failure`.
/// * `fallback_ssa` - Fallback [`SsaVal`] used only if `join_args` were empty.
///
/// # Returns
/// Joined match result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any arm RHS fails to lower.
fn materialize_maranget_arm_rhses(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    val_arms: &[MatchArm],
    acc: MarangetTreeAcc,
    res_ty: MlirType,
    match_span: SourceSpan,
    fallback_ssa: SsaVal,
) -> OlangResult<SsaVal> {
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    for (arm, hits) in val_arms.iter().zip(acc.arm_hits) {
        let MatchRhs::Expr(rhs_id) = arm.rhs else {
            continue;
        };
        if hits.is_empty() {
            continue;
        }
        if let [(sole_blk, sole_binds)] = hits.as_slice() {
            fb.switch_to_block(*sole_blk)?;
            let saved_vals = ctx.val_env.clone();
            let saved_mods = ctx.mod_env.clone();
            install_bindings(ctx, sole_binds);
            let rhs_res = lower_expr(ctx, fb, rhs_id);
            ctx.val_env = saved_vals;
            ctx.mod_env = saved_mods;
            let v = rhs_res?;
            let coerced = fb.hloml().coerce_to(v, res_ty);
            fb.cf_br(join_blk, &[coerced]);
            continue;
        }
        materialize_multi_hit_arm_rhs(ctx, fb, arm.pat, rhs_id, &hits, (join_blk, res_ty))?;
    }

    if !acc.fail_preds.is_empty() {
        let (fail_blk, _) = fb.create_block(&[]);
        for pred in acc.fail_preds {
            fb.switch_to_block(pred)?;
            fb.cf_br(fail_blk, &[]);
        }
        fb.switch_to_block(fail_blk)?;
        let fail_val = emit_match_failure(ctx, fb, match_span, res_ty);
        fb.cf_br(join_blk, &[fail_val]);
    }

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(fallback_ssa))
}

/// Compiles value arms into a Maranget column-selecting pattern-matrix decision tree.
///
/// Supports shared RHS blocks, `when`-guard backtracking, immediate-vs-block constructor
/// partitioning, and multi-way `hloml.switch_int` -> `llvm.switch` jump tables.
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
    let mut initial_rows = Vec::with_capacity(val_arms.len());
    for (arm_idx, arm) in val_arms.iter().enumerate() {
        if matches!(arm.rhs, MatchRhs::Expr(_)) {
            initial_rows.push(MatrixRow {
                arm_idx,
                guard: arm.guard,
                cells: vec![Some(arm.pat)],
                bindings: PatBindings::default(),
            });
        }
    }
    let mut acc = MarangetTreeAcc {
        arm_hits: vec![Vec::new(); val_arms.len()],
        fail_preds: Vec::new(),
    };
    compile_maranget_matrix(ctx, fb, &mut acc, initial_rows, vec![scrut])?;
    materialize_maranget_arm_rhses(ctx, fb, val_arms, acc, res_ty, match_span, scrut.val)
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
    let node = ctx.ast.get(pat_id)?.clone();
    match &node.kind {
        Pattern::Any | Pattern::Constant(Constant::Unit) | Pattern::Extension { .. } => {}
        Pattern::Var(v) => {
            bindings.vals.insert(value_name_str(v), scrut.val);
        }
        Pattern::Alias { pat, alias } => {
            compile_single_pattern(ctx, fb, *pat, scrut, fail_blk, bindings)?;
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
            compile_construct_pattern(ctx, fb, (pat_id, scrut), ctor, *arg, fail_blk, bindings)?;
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
        Pattern::Constraint { pat: inner, .. }
        | Pattern::Attributed { pat: inner, .. }
        | Pattern::Open { pat: inner, .. } => {
            compile_single_pattern(ctx, fb, *inner, scrut, fail_blk, bindings)?;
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
/// * `pat_scrut` - Pair `(pat_id, scrut)` supplying [`PatId`] and [`ScrutineeSpec`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch target [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_construct_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_scrut: (PatId, ScrutineeSpec),
    ctor: &ConstructorHead<PatId>,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (_, scrut_spec) = pat_scrut;
    let scrut = scrut_spec.val;
    match ctor {
        ConstructorHead::Nil => emit_imm_ctor_tag_check(fb, scrut, 0, fail_blk),
        ConstructorHead::Cons(hd_pat, tl_pat) => {
            let tag = fb.hloml().read_tag(scrut);
            let cons_disc = fb.hloml().const_int(4096);
            emit_eq_check(fb, tag, cons_disc, fail_blk)?;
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
            compile_named_construct_pattern(ctx, fb, pat_scrut, qctor, arg, fail_blk, bindings)
        }
    }
}

/// Compiles a named ADT, `[@@unboxed]`, exception, or effect constructor pattern.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `pat_scrut` - Pair `(pat_id, scrut_spec)` of pattern [`PatId`] and [`ScrutineeSpec`].
/// * `qctor` - Qualified constructor identifier.
/// * `arg` - Optional payload [`PatId`].
/// * `fail_blk` - Mismatch [`BlockId`].
/// * `bindings` - Output [`PatBindings`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-pattern lowering failure.
fn compile_named_construct_pattern(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pat_scrut: (PatId, ScrutineeSpec),
    qctor: &QualIdent<UpperIdent>,
    arg: Option<PatId>,
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (pat_id, scrut_spec) = pat_scrut;
    let scrut = scrut_spec.val;
    let cname = qctor.name.as_str();
    let dyn_exn = crate::resolve_dynamic_exn_stamp(ctx, fb, qctor.module_path.as_ref(), cname);
    let default_desc = CtorDesc {
        runtime_tag: 0,
        arity: usize::from(arg.is_some()),
        unboxed: UnboxedFlag::Boxed,
        flavor: CtorFlavor::Adt,
        inline_fields: Vec::new(),
    };
    let sem_ty = scrut_spec
        .sem_ty
        .or_else(|| ctx.typed.pat_types.get(&pat_id).copied());
    let desc = ctx
        .resolve_ctor_for_sem_ty(sem_ty, qctor.module_path.as_ref(), cname)
        .unwrap_or(default_desc);
    if dyn_exn.is_none() && desc.unboxed == UnboxedFlag::Unboxed {
        if let Some(sub) = arg {
            let sub_sem_ty = ctx.typed.pat_types.get(&sub).copied();
            let coerced_scrut = sub_sem_ty.map_or(scrut, |sty| {
                fb.hloml()
                    .coerce_to(scrut, crate::lower_type_id(&ctx.typed.arena, sty))
            });
            compile_single_pattern(
                ctx,
                fb,
                sub,
                ScrutineeSpec {
                    val: coerced_scrut,
                    sem_ty: sub_sem_ty,
                },
                fail_blk,
                bindings,
            )?;
        }
        return Ok(());
    }
    if desc.flavor == CtorFlavor::Adt && arg.is_none() {
        emit_imm_ctor_tag_check(fb, scrut, desc.runtime_tag, fail_blk)?;
    } else {
        let tag = match desc.flavor {
            CtorFlavor::Adt => fb.hloml().read_tag(scrut),
            CtorFlavor::Exn | CtorFlavor::Effect => fb.hloml().read_exn_tag(scrut),
        };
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
    let slot_offset = usize::from(desc.flavor != CtorFlavor::Adt);
    compile_ctor_arg_pattern(
        ctx,
        fb,
        scrut,
        arg,
        (desc.arity, &desc.inline_fields, slot_offset),
        fail_blk,
        bindings,
    )
}

/// Destructures constructor payload sub-patterns (multi-arg tuples, inline records, or single payload).
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `scrut` - Constructor block [`SsaVal`].
/// * `arg` - Optional payload [`PatId`].
/// * `ctor_shape` - Triple `(ctor_arity, inline_fields, slot_offset)` (`slot_offset == 1` for tag-`0` `[slot, ...]` exceptions/effects).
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
    ctor_shape: (usize, &[String], usize),
    fail_blk: BlockId,
    bindings: &mut PatBindings,
) -> OlangResult<()> {
    let (ctor_arity, inline_fields, slot_offset) = ctor_shape;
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
                .and_then(|p| i64::try_from(p.saturating_add(slot_offset)).ok())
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
            let idx = fb
                .hloml()
                .const_int(i64::try_from(i.saturating_add(slot_offset)).unwrap_or(0));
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
        let idx0 = fb
            .hloml()
            .const_int(i64::try_from(slot_offset).unwrap_or(0));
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
