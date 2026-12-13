// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5 `[@tail_mod_cons]` (TMC) destination-passing transformation for `hloml`.
//!
//! Transforms `let[@tail_mod_cons] rec` functions whose recursive calls appear inside algebraic
//! variant or list constructors (`f x :: map f xs`, `Node (l, insert x r)`) into an `O(1)`-stack
//! destination-passing companion (`@<Unit>__tmc_dps_<fn>_<id>`) lowered to a `^tail_loop_header`
//! loop by `oml_to_llvm`, while keeping the entry function zero-overhead on base cases (`[]`).

use std::collections::BTreeSet;

use olang_error::OlangResult;
use olang_mlir::builder::{
    FunctionBuilder, FunctionSpec, HlomlType, MlirType, SsaVal, SymbolVisibility,
};
use olang_sema::types::UnboxedFlag;
use olang_syntax::ast::{
    AstArena, AstNode, Attribute, CallArg, ConstructorHead, Expr, FuncParam, FunctionExpr,
    LetBinding, MatchArm, MatchRhs, ParamLabel, Pattern,
};
use olang_types::{
    compiler::{ExprId, PatId},
    span::SourceSpan,
};

use crate::{
    CtorFlavor, DirectRecPeer, LowerCtx,
    closure_lower::{
        SavedScope, bind_runtime_func_params, classify_direct_params, extract_param_specs,
        peel_let_rhs_expr, runtime_param_types, scan_arms_free_vars, scan_expr_free_vars,
        scan_params_free_vars, single_pat_var_name,
    },
    lower_expr,
    ocmx_lower::{DirectEntryEligibility, ZeroCapFn, try_synthesize_direct_rec_fn},
    pattern_compile::{ScrutineeSpec, collect_pattern_vars, compile_value_arms},
    value_name_str,
};

/// Active destination-passing TMC lowering state installed on [`LowerCtx`] while compiling a TMC body.
#[derive(Clone, Debug)]
pub struct ActiveTmcContext {
    /// Source OCaml recursive binding identifier.
    pub fn_name: String,
    /// Lifted entry `func.func` symbol name (`@Unit__rec_map_0`).
    pub entry_sym: String,
    /// Lifted destination-passing `func.func` symbol name (`@Unit__tmc_dps_map_1`).
    pub dps_sym: String,
    /// Formal parameter [`MlirType`]s of `entry_sym`.
    pub entry_arg_tys: Vec<MlirType>,
    /// Formal parameter [`MlirType`]s of `dps_sym`.
    pub dps_arg_tys: Vec<MlirType>,
    /// Prefix capture + self-closure [`SsaVal`]s forwarded to `entry_sym`.
    pub entry_prefix_args: Vec<SsaVal>,
    /// Prefix capture (+ optional self-closure) [`SsaVal`]s forwarded to `dps_sym`.
    pub dps_prefix_args: Vec<SsaVal>,
    /// Total flattened runtime parameter arity (`>= 1`).
    pub arity: usize,
    /// Return [`MlirType`] of `entry_sym`.
    pub entry_ret_ty: MlirType,
    /// Active destination `(dst_block, dst_field_idx)` inside `dps_sym` (`None` in `entry_sym`).
    pub dst: Option<(SsaVal, SsaVal)>,
    /// All [`ExprId`]s in tail context (including enclosing `match`/`if`/`let` frames).
    pub all_tail_ids: BTreeSet<ExprId>,
    /// Leaf tail [`ExprId`]s intercepted by [`lower_tmc_leaf_expr`].
    pub leaf_tail_ids: BTreeSet<ExprId>,
}

/// Flattened body shape of an uncurried `let[@tail_mod_cons] rec` function.
enum TmcBody {
    /// Expression body (`let[@tail_mod_cons] rec f x y = body`).
    Expr(ExprId),
    /// Trailing unary `function | p -> e` body (`let[@tail_mod_cons] rec map f = function ...`).
    Cases(Vec<MatchArm>),
}

/// Extracted TMC constructor decomposition `C(e_0, ..., e_{rec_slot}, ..., e_{m-1})`.
struct TmcCtorCall {
    /// Runtime constructor block tag (`0` for `(::)`).
    runtime_tag: i64,
    /// Ordered constructor payload argument [`ExprId`]s.
    field_exprs: Vec<ExprId>,
    /// 0-based index in `field_exprs` carrying the recursive TMC subexpression.
    rec_slot: usize,
}

/// Checks whether `attrs` contains `[@tail_mod_cons]` or `[@ocaml.tail_mod_cons]`.
///
/// # Arguments
/// * `attrs` - Slice of AST [`Attribute`]s.
///
/// # Returns
/// `true` iff a TMC attribute is present.
#[must_use]
pub fn has_tmc_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        let n = a.name.as_str();
        n == "tail_mod_cons" || n == "ocaml.tail_mod_cons"
    })
}

/// Checks whether `expr_id` (or its callee node inside an application chain) carries a call-site TMC attribute.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// `true` when `expr_id` or an inner applied node is annotated with `[@tail_mod_cons]`.
fn expr_has_call_tmc_attr(ast: &AstArena, expr_id: ExprId) -> bool {
    ast.get(expr_id).is_ok_and(|node| {
        if let Expr::Attributed { attr, expr } = &node.kind {
            has_tmc_attr(std::slice::from_ref(attr)) || expr_has_call_tmc_attr(ast, *expr)
        } else if let Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Apply { func: expr, .. } = &node.kind
        {
            expr_has_call_tmc_attr(ast, *expr)
        } else {
            false
        }
    })
}

/// Flattens curried applications `((f a) b)` into `(callee_expr_id, ordered_call_args)`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate application [`ExprId`].
///
/// # Returns
/// Pair `(head_expr_id, flattened_args)`.
fn flatten_apply_chain(ast: &AstArena, mut expr_id: ExprId) -> (ExprId, Vec<CallArg>) {
    let mut segments: Vec<Vec<CallArg>> = Vec::new();
    while let Ok(node) = ast.get(expr_id) {
        if let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &node.kind
        {
            expr_id = *expr;
        } else if let Expr::Apply { func, args } = &node.kind {
            segments.push(args.clone());
            expr_id = *func;
        } else {
            break;
        }
    }
    let mut flat = Vec::new();
    for seg in segments.into_iter().rev() {
        flat.extend(seg);
    }
    (expr_id, flat)
}

/// Checks whether `expr_id` is an exact-arity positional call `fn_name a_1 ... a_arity`, returning `[a_1, ..., a_arity]`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `fn_name` - Target recursive function identifier.
/// * `arity` - Expected positional argument count.
/// * `expr_id` - Candidate call [`ExprId`].
///
/// # Returns
/// `Some(arg_expr_ids)` when `expr_id` is a direct exact-arity positional call to `fn_name`.
fn match_direct_self_call(
    ast: &AstArena,
    fn_name: &str,
    arity: usize,
    expr_id: ExprId,
) -> Option<Vec<ExprId>> {
    let (head_id, args) = flatten_apply_chain(ast, expr_id);
    if args.len() != arity
        || args
            .iter()
            .any(|ca| !matches!(ca.label, ParamLabel::Nolabel))
    {
        return None;
    }
    let head_node = ast.get(head_id).ok()?;
    if let Expr::Ident(q) = &head_node.kind
        && q.module_path.is_none()
        && value_name_str(&q.name) == fn_name
    {
        return Some(args.into_iter().map(|ca| ca.expr).collect());
    }
    None
}

/// Checks whether `pat_id` is a pure value pattern (neither `exception` nor `effect`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Candidate [`PatId`].
///
/// # Returns
/// `Ok(true)` when `pat_id` has no top-level `exception` or `effect` handler wrapper.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn is_pure_value_arm_pat(ast: &AstArena, pat_id: PatId) -> OlangResult<bool> {
    Ok(!matches!(
        ast.get(pat_id)?.kind,
        Pattern::Exception(_) | Pattern::Effect { .. }
    ))
}

/// Collects `all_tail_ids` and `leaf_tail_ids` reachable in tail position from `expr_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `fn_name` - Recursive function identifier (used to detect local `let` shadowing).
/// * `expr_id` - Tail-position [`ExprId`].
/// * `all_tail` - Output set of all tail-context [`ExprId`]s.
/// * `leaf_tail` - Output set of leaf tail [`ExprId`]s.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn collect_tail_exprs(
    ast: &AstArena,
    fn_name: &str,
    expr_id: ExprId,
    all_tail: &mut BTreeSet<ExprId>,
    leaf_tail: &mut BTreeSet<ExprId>,
) -> OlangResult<()> {
    let _ = all_tail.insert(expr_id);
    let kind = ast.get(expr_id)?.kind.clone();
    match kind {
        Expr::Let { bindings, body, .. } => {
            let mut bound = BTreeSet::new();
            for lb in &bindings {
                collect_pattern_vars(ast, lb.pat, &mut bound)?;
            }
            if bound.contains(fn_name) {
                let _ = leaf_tail.insert(expr_id);
            } else {
                collect_tail_exprs(ast, fn_name, body, all_tail, leaf_tail)?;
            }
        }
        Expr::Sequence { second, .. } => {
            collect_tail_exprs(ast, fn_name, second, all_tail, leaf_tail)?;
        }
        Expr::IfThenElse {
            then_br,
            else_br: Some(eb),
            ..
        } => {
            collect_tail_exprs(ast, fn_name, then_br, all_tail, leaf_tail)?;
            collect_tail_exprs(ast, fn_name, eb, all_tail, leaf_tail)?;
        }
        Expr::Match { arms, .. } => {
            let mut all_pure = true;
            for arm in &arms {
                if !is_pure_value_arm_pat(ast, arm.pat)? {
                    all_pure = false;
                }
            }
            if all_pure {
                for arm in &arms {
                    if let MatchRhs::Expr(rhs) = arm.rhs {
                        collect_tail_exprs(ast, fn_name, rhs, all_tail, leaf_tail)?;
                    }
                }
            } else {
                let _ = leaf_tail.insert(expr_id);
            }
        }
        Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } => {
            collect_tail_exprs(ast, fn_name, expr, all_tail, leaf_tail)?;
        }
        Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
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
        | Expr::IfThenElse { else_br: None, .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. } => {
            let _ = leaf_tail.insert(expr_id);
        }
    }
    Ok(())
}

/// Decomposes `expr_id` as a boxed ADT or `(::)` constructor with one unique (or `[@tail_mod_cons]`-selected)
/// recursive TMC argument slot.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fn_name` - Target recursive function identifier.
/// * `arity` - Flattened positional arity of `fn_name`.
/// * `expr_id` - Candidate constructor [`ExprId`].
///
/// # Returns
/// `Some(TmcCtorCall)` when `expr_id` is a valid TMC constructor application.
fn extract_tmc_ctor_call(
    ctx: &LowerCtx<'_>,
    fn_name: &str,
    arity: usize,
    mut expr_id: ExprId,
) -> Option<TmcCtorCall> {
    while let Ok(n) = ctx.ast.get(expr_id) {
        if let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &n.kind
        {
            expr_id = *expr;
        } else {
            break;
        }
    }
    let node = ctx.ast.get(expr_id).ok()?;
    let Expr::Construct { ctor, arg } = &node.kind else {
        return None;
    };
    let (runtime_tag, field_exprs) = match ctor {
        ConstructorHead::Cons(hd, tl) => (0_i64, vec![*hd, *tl]),
        ConstructorHead::Named(qual) if qual.module_path.is_none() => {
            let desc = ctx.ctors.get(qual.name.as_str())?;
            if desc.flavor != CtorFlavor::Adt
                || desc.unboxed != UnboxedFlag::Boxed
                || !desc.inline_fields.is_empty()
                || desc.arity == 0
            {
                return None;
            }
            let aid = (*arg)?;
            let fields = if let Expr::Tuple(items) = &ctx.ast.get(aid).ok()?.kind
                && desc.arity > 1
            {
                items.iter().map(|(_, eid)| *eid).collect()
            } else {
                vec![aid]
            };
            (desc.runtime_tag, fields)
        }
        ConstructorHead::Nil | ConstructorHead::Named(_) => return None,
    };

    let productive: Vec<usize> = field_exprs
        .iter()
        .enumerate()
        .filter_map(|(idx, &feid)| {
            let is_prod = match_direct_self_call(ctx.ast, fn_name, arity, feid).is_some()
                || extract_tmc_ctor_call(ctx, fn_name, arity, feid).is_some();
            is_prod.then_some(idx)
        })
        .collect();
    let explicit: Vec<usize> = productive
        .iter()
        .copied()
        .filter(|&idx| {
            field_exprs
                .get(idx)
                .is_some_and(|&feid| expr_has_call_tmc_attr(ctx.ast, feid))
        })
        .collect();
    let rec_slot = if let [sole_exp] = explicit.as_slice() {
        *sole_exp
    } else if let [sole_prod] = productive.as_slice() {
        *sole_prod
    } else {
        return None;
    };
    Some(TmcCtorCall {
        runtime_tag,
        field_exprs,
        rec_slot,
    })
}

/// Evaluates a leaf tail expression inside an active `[@tail_mod_cons]` entry or DPS companion function.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Leaf tail [`ExprId`].
/// * `node` - Cloned [`AstNode<Expr>`] for `expr_id`.
///
/// # Returns
/// `!hloml.unit` inside `dps_sym`, or `entry_ret_ty` inside `entry_sym`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn lower_tmc_leaf_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    node: &AstNode<Expr>,
) -> OlangResult<SsaVal> {
    let _ = node;
    let Some(tmc) = ctx.active_tmc.take() else {
        return lower_expr(ctx, fb, expr_id);
    };
    let res = lower_tmc_target_expr(ctx, fb, expr_id, &tmc);
    ctx.active_tmc = Some(tmc);
    res
}

/// Recursively lowers a TMC constructor chain, direct tail call, or base expression with `active_tmc` suspended.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`] (`ctx.active_tmc` is `None` during subexpression evaluation).
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Target [`ExprId`].
/// * `tmc` - Suspended [`ActiveTmcContext`].
///
/// # Returns
/// `!hloml.unit` when `tmc.dst.is_some()`, or `tmc.entry_ret_ty` when `tmc.dst.is_none()`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
fn lower_tmc_target_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    tmc: &ActiveTmcContext,
) -> OlangResult<SsaVal> {
    let u_ty = MlirType::Hloml(HlomlType::Unit);
    if let Some(ctor_call) = extract_tmc_ctor_call(ctx, &tmc.fn_name, tmc.arity, expr_id) {
        let dummy_u = fb.hloml().const_unit();
        let mut field_vals = Vec::with_capacity(ctor_call.field_exprs.len());
        for (idx, &feid) in ctor_call.field_exprs.iter().enumerate() {
            if idx == ctor_call.rec_slot {
                field_vals.push(dummy_u);
            } else {
                field_vals.push(lower_expr(ctx, fb, feid)?);
            }
        }
        let tag_v = fb.hloml().const_int(ctor_call.runtime_tag);
        let cell = fb.hloml().construct_adt(tag_v, &field_vals);
        let rec_idx_v = fb
            .hloml()
            .const_int(i64::try_from(ctor_call.rec_slot).unwrap_or(0));
        let rec_feid = ctor_call
            .field_exprs
            .get(ctor_call.rec_slot)
            .copied()
            .unwrap_or(expr_id);
        let mut child_tmc = tmc.clone();
        child_tmc.dst = Some((cell, rec_idx_v));
        if let Some((dst_blk, dst_idx)) = tmc.dst {
            let _ = fb.hloml().mutate_field(dst_blk, dst_idx, cell);
            return lower_tmc_target_expr(ctx, fb, rec_feid, &child_tmc);
        }
        let _ = lower_tmc_target_expr(ctx, fb, rec_feid, &child_tmc)?;
        return Ok(fb.hloml().coerce_to(cell, tmc.entry_ret_ty));
    }

    if let Some(arg_eids) = match_direct_self_call(ctx.ast, &tmc.fn_name, tmc.arity, expr_id) {
        let mut eval_args = Vec::with_capacity(arg_eids.len());
        for aeid in arg_eids {
            eval_args.push(lower_expr(ctx, fb, aeid)?);
        }
        if let Some((dst_blk, dst_idx)) = tmc.dst {
            let mut raw = tmc.dps_prefix_args.clone();
            raw.push(dst_blk);
            raw.push(dst_idx);
            raw.extend(eval_args);
            let coerced = coerce_call_args(fb, &raw, &tmc.dps_arg_tys);
            return Ok(fb.func_call(&tmc.dps_sym, &coerced, u_ty));
        }
        let mut raw = tmc.entry_prefix_args.clone();
        raw.extend(eval_args);
        let coerced = coerce_call_args(fb, &raw, &tmc.entry_arg_tys);
        return Ok(fb.func_call(&tmc.entry_sym, &coerced, tmc.entry_ret_ty));
    }

    let base_val = lower_expr(ctx, fb, expr_id)?;
    if let Some((dst_blk, dst_idx)) = tmc.dst {
        return Ok(fb.hloml().mutate_field(dst_blk, dst_idx, base_val));
    }
    Ok(fb.hloml().coerce_to(base_val, tmc.entry_ret_ty))
}

/// Coerces each call argument in `args` to the formal [`MlirType`] in `expected_tys`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `args` - Raw call operand [`SsaVal`]s.
/// * `expected_tys` - Target formal parameter [`MlirType`]s.
///
/// # Returns
/// Coerced [`SsaVal`] vector.
fn coerce_call_args(
    fb: &mut FunctionBuilder,
    args: &[SsaVal],
    expected_tys: &[MlirType],
) -> Vec<SsaVal> {
    args.iter()
        .enumerate()
        .map(|(i, &v)| {
            let ty = expected_tys.get(i).copied().unwrap_or(v.ty);
            fb.hloml().coerce_to(v, ty)
        })
        .collect()
}

/// Validated uncurried parameters, body, return type, and tail-expression sets for a TMC `let rec` binding.
struct AnalyzedTmcBinding {
    /// Flattened formal parameters.
    params: Vec<FuncParam>,
    /// Flattened [`TmcBody`].
    body: TmcBody,
    /// Return [`MlirType`] of `entry_sym`.
    ret_ty: MlirType,
    /// All [`ExprId`]s in tail context.
    all_tail: BTreeSet<ExprId>,
    /// Leaf tail [`ExprId`]s intercepted by [`lower_tmc_leaf_expr`].
    leaf_tail: BTreeSet<ExprId>,
}

/// Uncurries trailing `fun` / `function` layers of `binding` and extracts its [`AnalyzedTmcBinding`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `binding` - Candidate `let[@tail_mod_cons] rec` [`LetBinding`].
/// * `fn_name` - Bound function name.
///
/// # Returns
/// `Ok(Some(AnalyzedTmcBinding))` if `binding` has at least one TMC constructor call.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn analyze_tmc_binding(
    ctx: &LowerCtx<'_>,
    binding: &LetBinding,
    fn_name: &str,
) -> OlangResult<Option<AnalyzedTmcBinding>> {
    let mut params = binding.params.clone();
    let mut rhs = peel_let_rhs_expr(ctx.ast, binding.expr);
    while let Expr::Function(FunctionExpr::Fun {
        params: more, body, ..
    }) = &ctx.ast.get(rhs)?.kind
    {
        params.extend(more.iter().cloned());
        rhs = peel_let_rhs_expr(ctx.ast, *body);
    }
    let (opt_labels, elig) = classify_direct_params(&params);
    if elig != DirectEntryEligibility::Eligible
        || !opt_labels.is_empty()
        || params.iter().any(|p| matches!(p, FuncParam::Module { .. }))
    {
        return Ok(None);
    }
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut all_tail = BTreeSet::new();
    let mut leaf_tail = BTreeSet::new();
    let (body, ret_ty, arity) =
        if let Expr::Function(FunctionExpr::Cases(arms)) = &ctx.ast.get(rhs)?.kind {
            for arm in arms {
                if !is_pure_value_arm_pat(ctx.ast, arm.pat)? {
                    return Ok(None);
                }
                if let MatchRhs::Expr(eid) = arm.rhs {
                    collect_tail_exprs(ctx.ast, fn_name, eid, &mut all_tail, &mut leaf_tail)?;
                }
            }
            let rty = arms
                .iter()
                .find_map(|a| match a.rhs {
                    MatchRhs::Expr(eid) => Some(ctx.expr_mlir_type(eid)),
                    MatchRhs::RefutationDot => None,
                })
                .unwrap_or(v_ty);
            let ar = runtime_param_types(&params).len().saturating_add(1);
            (TmcBody::Cases(arms.clone()), rty, ar)
        } else {
            let ar = runtime_param_types(&params).len();
            collect_tail_exprs(ctx.ast, fn_name, rhs, &mut all_tail, &mut leaf_tail)?;
            (TmcBody::Expr(rhs), ctx.expr_mlir_type(rhs), ar)
        };
    let has_ctor_tmc = leaf_tail
        .iter()
        .any(|&eid| extract_tmc_ctor_call(ctx, fn_name, arity, eid).is_some());
    if !has_ctor_tmc {
        return Ok(None);
    }
    Ok(Some(AnalyzedTmcBinding {
        params,
        body,
        ret_ty,
        all_tail,
        leaf_tail,
    }))
}

/// Emits the body of either `dps_sym` (`is_dps == true`) or `entry_sym` (`is_dps == false`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Captured [`SavedScope`].
/// * `params` - Flattened [`FuncParam`]s.
/// * `body` - Flattened [`TmcBody`].
/// * `tmc_template` - Base [`ActiveTmcContext`].
/// * `is_dps` - `true` to build `dps_sym`, `false` to build `entry_sym`.
/// * `span` - Binding [`SourceSpan`].
///
/// # Returns
/// Completed [`FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn compile_tmc_function_variant(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    params: &[FuncParam],
    body: &TmcBody,
    tmc_template: &ActiveTmcContext,
    is_dps: bool,
    span: SourceSpan,
) -> OlangResult<FunctionSpec> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let u_ty = MlirType::Hloml(HlomlType::Unit);
    let sym = if is_dps {
        &tmc_template.dps_sym
    } else {
        &tmc_template.entry_sym
    };
    let arg_tys = if is_dps {
        &tmc_template.dps_arg_tys
    } else {
        &tmc_template.entry_arg_tys
    };
    let out_ty = if is_dps {
        u_ty
    } else {
        tmc_template.entry_ret_ty
    };
    let mut sub_fb = FunctionBuilder::new(sym, SymbolVisibility::Private, arg_tys, &[out_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);

    let cap_cnt = saved.captures.len();
    let self_cl = entry
        .get(cap_cnt)
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: v_ty });
    let entry_prefix: Vec<SsaVal> = entry
        .iter()
        .take(cap_cnt.saturating_add(1))
        .copied()
        .collect();
    ctx.val_env.insert(tmc_template.fn_name.clone(), self_cl);
    ctx.rec_peers.clear();
    ctx.rec_peers.insert(
        tmc_template.fn_name.clone(),
        DirectRecPeer {
            sym: tmc_template.entry_sym.clone(),
            prefix_args: entry_prefix.clone(),
            arity: tmc_template.arity,
            ret_ty: tmc_template.entry_ret_ty,
        },
    );

    let mut active = tmc_template.clone();
    active.entry_prefix_args = entry_prefix;
    let param_start = if is_dps {
        active.dps_prefix_args.clone_from(&active.entry_prefix_args);
        let dst_blk = entry
            .get(cap_cnt.saturating_add(1))
            .copied()
            .unwrap_or(self_cl);
        let dst_idx = entry
            .get(cap_cnt.saturating_add(2))
            .copied()
            .unwrap_or(self_cl);
        active.dst = Some((dst_blk, dst_idx));
        cap_cnt.saturating_add(3)
    } else {
        let dps_pref_len = active
            .dps_arg_tys
            .len()
            .saturating_sub(tmc_template.arity.saturating_add(2));
        active.dps_prefix_args = entry.iter().take(dps_pref_len).copied().collect();
        active.dst = None;
        cap_cnt.saturating_add(1)
    };
    bind_runtime_func_params(ctx, &mut sub_fb, params, &entry, param_start, span)?;
    ctx.active_tmc = Some(active);
    let raw_out = match body {
        TmcBody::Expr(eid) => lower_expr(ctx, &mut sub_fb, *eid)?,
        TmcBody::Cases(arms) => {
            let scrut = entry.last().copied().unwrap_or(self_cl);
            compile_value_arms(
                ctx,
                &mut sub_fb,
                ScrutineeSpec {
                    val: scrut,
                    sem_ty: None,
                },
                arms,
                out_ty,
                span,
            )?
        }
    };
    ctx.active_tmc = None;
    let coerced = sub_fb.hloml().coerce_to(raw_out, out_ty);
    sub_fb.func_return(&[coerced]);
    Ok(sub_fb.finish())
}

/// Attempts to lower a single-binding `let[@tail_mod_cons] rec` group into constant-stack DPS form.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `bindings` - Recursive [`LetBinding`] slice.
///
/// # Returns
/// `Ok(Some(exported_names))` when TMC lowering succeeded, or `Ok(None)` to fall back to standard `let rec`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on AST or body lowering failure.
pub fn try_lower_tmc_rec_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bindings: &[LetBinding],
) -> OlangResult<Option<Vec<String>>> {
    let [binding] = bindings else {
        return Ok(None);
    };
    if !has_tmc_attr(&binding.attrs) {
        return Ok(None);
    }
    let Some(fn_name) = single_pat_var_name(ctx.ast, binding.pat) else {
        return Ok(None);
    };
    let Some(AnalyzedTmcBinding {
        params,
        body,
        ret_ty,
        all_tail,
        leaf_tail,
    }) = analyze_tmc_binding(ctx, binding, &fn_name)?
    else {
        return Ok(None);
    };

    let mut bset = BTreeSet::from([fn_name.clone()]);
    let mut free = BTreeSet::new();
    scan_params_free_vars(ctx.ast, &params, &mut bset, &mut free)?;
    match &body {
        TmcBody::Expr(eid) => scan_expr_free_vars(ctx.ast, *eid, &mut bset, &mut free)?,
        TmcBody::Cases(arms) => scan_arms_free_vars(ctx.ast, arms, &bset, &mut free)?,
    }

    let (saved, outer_caps, arity, entry_arg_tys, dps_arg_tys) =
        register_tmc_signature_types(ctx, &fn_name, &params, &body, &free);
    let entry_sym = ctx.fresh_symbol(&format!("rec_{fn_name}"));
    let dps_sym = ctx.fresh_symbol(&format!("tmc_dps_{fn_name}"));

    let mut tmc_template = ActiveTmcContext {
        fn_name: fn_name.clone(),
        entry_sym: entry_sym.clone(),
        dps_sym,
        entry_arg_tys,
        dps_arg_tys,
        entry_prefix_args: Vec::new(),
        dps_prefix_args: Vec::new(),
        arity,
        entry_ret_ty: ret_ty,
        dst: None,
        all_tail_ids: all_tail,
        leaf_tail_ids: leaf_tail,
    };

    let mut dps_spec = compile_tmc_function_variant(
        ctx,
        &saved,
        &params,
        &body,
        &tmc_template,
        true,
        binding.span,
    )?;
    if outer_caps.is_empty()
        && let Some(stripped_dps) = try_synthesize_direct_rec_fn(&dps_spec, &tmc_template.dps_sym)
    {
        tmc_template.dps_arg_tys.clone_from(&stripped_dps.arg_types);
        dps_spec = stripped_dps;
    }
    ctx.register_finished_fn(dps_spec, binding.span);

    let entry_spec = compile_tmc_function_variant(
        ctx,
        &saved,
        &params,
        &body,
        &tmc_template,
        false,
        binding.span,
    )?;
    ctx.register_finished_fn(entry_spec.clone(), binding.span);
    saved.restore(ctx);

    register_tmc_closure_and_direct_entry(
        ctx,
        fb,
        &fn_name,
        &entry_sym,
        &entry_spec,
        &outer_caps,
        ret_ty,
    );
    Ok(Some(vec![fn_name]))
}

/// Registers `ctx.fn_params` for `fn_name`, captures outer lexical bindings, and builds `(arity, entry_arg_tys, dps_arg_tys)`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fn_name` - Bound recursive OCaml function identifier.
/// * `params` - Flattened [`FuncParam`] slice.
/// * `body` - Analyzed [`TmcBody`].
/// * `free` - Free lexical variable names referenced by `body`.
///
/// # Returns
/// Tuple `(saved_scope, outer_caps, arity, entry_arg_tys, dps_arg_tys)`.
fn register_tmc_signature_types(
    ctx: &mut LowerCtx<'_>,
    fn_name: &str,
    params: &[FuncParam],
    body: &TmcBody,
    free: &BTreeSet<String>,
) -> (SavedScope, Vec<SsaVal>, usize, Vec<MlirType>, Vec<MlirType>) {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let i_ty = MlirType::Hloml(HlomlType::Int);
    let mut eff_param_tys = runtime_param_types(params);
    if matches!(body, TmcBody::Cases(_)) {
        eff_param_tys.push(v_ty);
    }
    let arity = eff_param_tys.len();
    let mut param_specs = extract_param_specs(params);
    if matches!(body, TmcBody::Cases(_)) {
        param_specs.push(crate::closure_lower::ClosureParamSpec {
            label: ParamLabel::Nolabel,
            has_default: olang_mlir::builder::AttrFlag::Disabled,
        });
    }
    ctx.fn_params.insert(fn_name.to_owned(), param_specs);

    let saved = SavedScope::capture(ctx, Some(free));
    let outer_caps = saved.outer_capture_vals();
    let mut prefix_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    prefix_tys.push(MlirType::Hloml(HlomlType::Closure));
    let mut entry_arg_tys = prefix_tys.clone();
    entry_arg_tys.extend_from_slice(&eff_param_tys);
    let mut dps_arg_tys = prefix_tys;
    dps_arg_tys.push(v_ty);
    dps_arg_tys.push(i_ty);
    dps_arg_tys.extend_from_slice(&eff_param_tys);
    (saved, outer_caps, arity, entry_arg_tys, dps_arg_tys)
}

/// Allocates the `make_rec_closures` SSA value for `fn_name` and registers a `_direct` zero-capture companion when `outer_caps` is empty.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `fn_name` - Bound recursive OCaml function identifier.
/// * `entry_sym` - Lifted closure entry symbol name.
/// * `entry_spec` - Compiled entry [`FunctionSpec`].
/// * `outer_caps` - Outer captured [`SsaVal`] slice.
/// * `ret_ty` - Entry return [`MlirType`].
fn register_tmc_closure_and_direct_entry(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_name: &str,
    entry_sym: &str,
    entry_spec: &FunctionSpec,
    outer_caps: &[SsaVal],
    ret_ty: MlirType,
) {
    let entry_sym_owned = entry_sym.to_owned();
    let rec_closures = fb
        .hloml()
        .make_rec_closures(std::slice::from_ref(&entry_sym_owned), outer_caps);
    let cl_val = rec_closures.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Closure),
    });
    ctx.val_env.insert(fn_name.to_owned(), cl_val);
    if outer_caps.is_empty() {
        let direct_sym = format!("{entry_sym}_direct");
        if let Some(dspec) = try_synthesize_direct_rec_fn(entry_spec, &direct_sym) {
            let param_tys = dspec.arg_types.clone();
            ctx.module_builder.add_function(dspec);
            ctx.zero_cap_fns.insert(
                fn_name.to_owned(),
                ZeroCapFn {
                    sym: direct_sym,
                    leading_opt_labels: Vec::new(),
                    param_tys,
                    ret_ty,
                    eligibility: DirectEntryEligibility::Eligible,
                    defining_ssa_id: Some(cl_val.id),
                },
            );
        }
    }
}
