// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Maranget pattern-matrix compiler, shared `|` join blocks, `when` guards, and 5.3 `effect` arms.

/// Guarded arm materialization, single-pattern compilers, interval checks, and shared or-pattern joins.
mod leaf_checks;
/// Heuristic column selection, scalar/ADT/poly-variant switch specialization, and decision-tree compilation.
mod maranget_driver;
/// Maranget pattern-matrix cell classification, unboxed peeling, and tuple/record column expansion.
mod matrix_norm;

use crate::LowerCtx;
use crate::closure_lower::lift_unary_closure;
use crate::lower_expr;
use crate::module_object_lower::bind_unpacked_module;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::CtorPayload;
use olang_sema::types::GadtFlag;
use olang_sema::types::SemTypeKind;
use olang_sema::types::Ty;
use olang_sema::types::TypeId;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::Pattern;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

use self::leaf_checks::emit_guarded_arm_rhs;
pub use self::leaf_checks::{compile_single_pattern, compile_value_arms};
pub use self::matrix_norm::has_dynamic_exn_stamp;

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

/// Normal value-return disposition for a partitioned `match ... with` or `try ... with` handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValueReturnDisposition {
    /// `match scrutinee with val_arms | ...`: match normal value return against `val_arms`.
    DispatchValueArms,
    /// `try body with ...`: pass the normal value of `body` straight through (`Fun.id`).
    IdentityPassthrough,
}

/// Partitioned match/try arm channels (`value`, `exception`, and OCaml 5.3+ `effect`).
struct PartitionedArms {
    /// Normal value-return disposition (`DispatchValueArms` for `match`, `IdentityPassthrough` for `try`).
    ret_disp: ValueReturnDisposition,
    /// Standard value [`MatchArm`]s (`match` only; empty for `try`).
    val_arms: Vec<MatchArm>,
    /// `(inner_pat, arm)` exception-handler clauses.
    exn_arms: Vec<(PatId, MatchArm)>,
    /// `(eff_pat, cont_pat, arm)` OCaml 5.3+ deep effect-handler clauses.
    eff_arms: Vec<(PatId, PatId, MatchArm)>,
    /// Joined result [`MlirType`].
    res_ty: MlirType,
    /// Span of the enclosing `match` or `try` expression.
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
        ret_disp: ValueReturnDisposition::DispatchValueArms,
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

/// Compiles `try body with arms` for synchronous exception traps and OCaml 5.3+ `effect` handlers.
///
/// Pure exception traps lower inline inside the enclosing CFG with zero heap allocations, whereas
/// `try ... with | effect ...` lowers via `hloml.match_with_deep` with identity value-passthrough.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - [`FunctionBuilder`].
/// * `body` - Protected [`ExprId`].
/// * `arms` - Exception and/or OCaml 5.3+ `effect` handler [`MatchArm`]s.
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
    let mut parts = PartitionedArms {
        ret_disp: ValueReturnDisposition::IdentityPassthrough,
        val_arms: Vec::new(),
        exn_arms: Vec::new(),
        eff_arms: Vec::new(),
        res_ty,
        span,
    };
    for arm in arms {
        let pat_node = ctx.ast.get(arm.pat)?.clone();
        if let Pattern::Effect { eff_pat, cont_pat } = &pat_node.kind {
            parts.eff_arms.push((*eff_pat, *cont_pat, arm.clone()));
        } else {
            parts.exn_arms.push((arm.pat, arm.clone()));
        }
    }
    if !parts.eff_arms.is_empty() {
        let body_sem_ty = ctx.typed.expr_types.get(&body).copied();
        return lower_deep_effect_match(ctx, fb, body, body_sem_ty, &parts);
    }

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
    let handled_val = compile_exn_arms_or_reraise(ctx, fb, exn_val, &parts.exn_arms, res_ty)?;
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
        |c, b, v_arg| match parts.ret_disp {
            ValueReturnDisposition::DispatchValueArms => compile_value_arms(
                c,
                b,
                ScrutineeSpec {
                    val: v_arg,
                    sem_ty: scrut_sem_ty,
                },
                &parts.val_arms,
                parts.res_ty,
                parts.span,
            ),
            ValueReturnDisposition::IdentityPassthrough => {
                Ok(b.hloml().coerce_to(v_arg, parts.res_ty))
            }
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
