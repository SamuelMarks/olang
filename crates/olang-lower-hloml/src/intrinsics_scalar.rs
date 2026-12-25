// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Scalar binary/unary operator intrinsics and inline List/Queue/Hashtbl/try-effect helpers.

use crate::expr_lower::{
    ShortCircuitKind, format_mod_path_resolved, lower_constant, lower_expr,
    lower_short_circuit_bool,
};
use crate::ffi_and_types::emit_hloml_external_call;
use crate::intrinsics_array_mem::{
    HandlerIntrinsic, QualifiedIntrinsic, classify_qualified_intrinsic, emit_immediate_scalar_cmp,
    emit_simple_qualified_intrinsic, lower_queue_add_inline, try_lower_array_storage_intrinsic,
};
use crate::{LowerCtx, value_name_str};
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlFloatBinOp;
use olang_mlir::builder::HlomlIntBinOp;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ParamLabel;
use olang_types::compiler::ExprId;
use olang_types::compiler::ScalarEqHint;

/// Attempts to lower built-in OCaml 5.5.2 operators and stdlib intrinsics directly into `hloml` ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `func_id` - Callee [`ExprId`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(val))` if handled as an intrinsic `hloml` operation, or `Ok(None)` for general call lowering.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn try_lower_builtin_call(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    func_id: ExprId,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let Expr::Ident(qual) = &ctx.ast.get(func_id)?.kind.clone() else {
        return Ok(None);
    };
    let name = value_name_str(&qual.name);
    let mod_prefix = qual
        .module_path
        .as_ref()
        .map(|mp| format_mod_path_resolved(ctx, mp));

    if mod_prefix.is_none()
        && let Some(ext) = ctx.externals.get(&name).cloned()
        && args.len() == ext.arity
    {
        let mut eval_args = Vec::with_capacity(args.len());
        for a in args {
            eval_args.push(lower_expr(ctx, fb, a.expr)?);
        }
        return Ok(Some(emit_hloml_external_call(fb, &ext, &eval_args, res_ty)));
    }

    if mod_prefix.is_none() && !ctx.val_env.contains_key(&name) {
        if let [a0, a1] = args {
            if name == "&&" {
                return lower_short_circuit_bool(
                    ctx,
                    fb,
                    ShortCircuitKind::LogicalAnd,
                    a0.expr,
                    a1.expr,
                )
                .map(Some);
            }
            if name == "||" || name == "or" {
                return lower_short_circuit_bool(
                    ctx,
                    fb,
                    ShortCircuitKind::LogicalOr,
                    a0.expr,
                    a1.expr,
                )
                .map(Some);
            }
            if let Some(res) = try_lower_binary_op(ctx, fb, &name, a0.expr, a1.expr, res_ty)? {
                return Ok(Some(res));
            }
        }
        if let [a0] = args
            && let Some(res) = try_lower_unary_op(ctx, fb, &name, a0.expr, res_ty)?
        {
            return Ok(Some(res));
        }
    }

    if let Some(prefix) = &mod_prefix {
        let root = prefix.split('.').next().unwrap_or(prefix);
        if !ctx.mod_env.contains_key(root) && !ctx.val_env.contains_key(root) {
            return try_lower_qualified_intrinsic(
                ctx,
                fb,
                call_expr_id,
                prefix,
                &name,
                args,
                res_ty,
            );
        }
    }
    Ok(None)
}

/// Lowers core binary arithmetic, bitwise, comparison, ref `:=`, and pipe `|>` / `@@` operators.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op` - Operator name.
/// * `lhs_id` - Left [`ExprId`].
/// * `rhs_id` - Right [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn try_lower_binary_op(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op: &str,
    lhs_id: ExprId,
    rhs_id: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let int_op = match op {
        "+" => Some(HlomlIntBinOp::Add),
        "-" => Some(HlomlIntBinOp::Sub),
        "*" => Some(HlomlIntBinOp::Mul),
        "/" => Some(HlomlIntBinOp::Div),
        "mod" => Some(HlomlIntBinOp::Rem),
        "land" => Some(HlomlIntBinOp::And),
        "lor" => Some(HlomlIntBinOp::Or),
        "lxor" => Some(HlomlIntBinOp::Xor),
        "lsl" => Some(HlomlIntBinOp::Shl),
        "lsr" => Some(HlomlIntBinOp::Lshr),
        "asr" => Some(HlomlIntBinOp::Ashr),
        _ => None,
    };
    if let Some(iop) = int_op {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        return Ok(Some(fb.hloml().int_binop(iop, l, r)));
    }
    let float_op = match op {
        "+." => Some(HlomlFloatBinOp::Add),
        "-." => Some(HlomlFloatBinOp::Sub),
        "*." => Some(HlomlFloatBinOp::Mul),
        "/." => Some(HlomlFloatBinOp::Div),
        _ => None,
    };
    if let Some(fop) = float_op {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        return Ok(Some(fb.hloml().float_binop(fop, l, r)));
    }
    let cmp_pred = match op {
        "=" => Some(HlomlCmpPred::StructEq),
        "<>" => Some(HlomlCmpPred::StructNe),
        "==" => Some(HlomlCmpPred::PhysEq),
        "!=" => Some(HlomlCmpPred::PhysNe),
        "<" => Some(HlomlCmpPred::Lt),
        "<=" => Some(HlomlCmpPred::Le),
        ">" => Some(HlomlCmpPred::Gt),
        ">=" => Some(HlomlCmpPred::Ge),
        _ => None,
    };
    if let Some(pred) = cmp_pred {
        let l = lower_expr(ctx, fb, lhs_id)?;
        let r = lower_expr(ctx, fb, rhs_id)?;
        if matches!(pred, HlomlCmpPred::StructEq | HlomlCmpPred::StructNe)
            && (ctx.typed.expr_scalar_eq_hint(lhs_id) == ScalarEqHint::ImmediateScalar
                || ctx.typed.expr_scalar_eq_hint(rhs_id) == ScalarEqHint::ImmediateScalar)
        {
            return Ok(Some(emit_immediate_scalar_cmp(fb, pred, l, r)));
        }
        return Ok(Some(fb.hloml().cmp(pred, l, r)));
    }
    match op {
        ":=" => {
            let cell = lower_expr(ctx, fb, lhs_id)?;
            let val = lower_expr(ctx, fb, rhs_id)?;
            let zero = fb.hloml().const_int(0);
            Ok(Some(fb.hloml().mutate_field(cell, zero, val)))
        }
        "|>" => {
            let v = lower_expr(ctx, fb, lhs_id)?;
            let f = lower_expr(ctx, fb, rhs_id)?;
            Ok(Some(fb.hloml().apply(f, &[v], res_ty)))
        }
        "@@" => {
            let f = lower_expr(ctx, fb, lhs_id)?;
            let v = lower_expr(ctx, fb, rhs_id)?;
            Ok(Some(fb.hloml().apply(f, &[v], res_ty)))
        }
        _ => Ok(None),
    }
}

/// Lowers unary operators (`~-`, `-`, `lnot`, `~-.`, `-.`, `not`, `ref`, `!`, `raise`, `raise_notrace`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op` - Unary operator or function name.
/// * `arg_id` - Operand [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn try_lower_unary_op(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op: &str,
    arg_id: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if matches!(op, "-" | "-.") && res_ty == MlirType::Hloml(HlomlType::Closure) {
        return Ok(None);
    }
    match op {
        "~-" | "-" => {
            if let Expr::Constant(Constant::Int(raw_txt, suffix)) = &ctx.ast.get(arg_id)?.kind {
                let negated = raw_txt
                    .strip_prefix('-')
                    .map_or_else(|| format!("-{raw_txt}"), str::to_owned);
                return Ok(Some(lower_constant(fb, &Constant::Int(negated, *suffix))));
            }
            let v = lower_expr(ctx, fb, arg_id)?;
            let out = if res_ty == MlirType::Hloml(HlomlType::Float) {
                fb.hloml().float_neg(v)
            } else if res_ty == MlirType::Hloml(HlomlType::Int32) {
                fb.hloml()
                    .external_call("%int32_neg", AttrFlag::Disabled, &[v], res_ty)
            } else if res_ty == MlirType::Hloml(HlomlType::Int64) {
                fb.hloml()
                    .external_call("%int64_neg", AttrFlag::Disabled, &[v], res_ty)
            } else if res_ty == MlirType::Hloml(HlomlType::Nativeint) {
                fb.hloml()
                    .external_call("%nativeint_neg", AttrFlag::Disabled, &[v], res_ty)
            } else {
                fb.hloml().int_neg(v)
            };
            Ok(Some(out))
        }
        "lnot" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            let m1 = fb.hloml().const_int(-1);
            Ok(Some(fb.hloml().int_binop(HlomlIntBinOp::Xor, v, m1)))
        }
        "~-." | "-." => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().float_neg(v)))
        }
        "not" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            let f_val = fb.hloml().const_bool(AttrFlag::Disabled);
            Ok(Some(fb.hloml().cmp(HlomlCmpPred::StructEq, v, f_val)))
        }
        "ref" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().construct_record(&[v])))
        }
        "!" => {
            let cell = lower_expr(ctx, fb, arg_id)?;
            let zero = fb.hloml().const_int(0);
            Ok(Some(fb.hloml().project_field(cell, zero, res_ty)))
        }
        "incr" | "decr" => {
            let cell = lower_expr(ctx, fb, arg_id)?;
            let zero = fb.hloml().const_int(0);
            let cur = fb
                .hloml()
                .project_field(cell, zero, MlirType::Hloml(HlomlType::Int));
            let one = fb.hloml().const_int(1);
            let bin = if op == "incr" {
                HlomlIntBinOp::Add
            } else {
                HlomlIntBinOp::Sub
            };
            let next = fb.hloml().int_binop(bin, cur, one);
            Ok(Some(fb.hloml().mutate_field(cell, zero, next)))
        }
        "raise" | "raise_notrace" => {
            let exn = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().raise(exn, res_ty)))
        }
        "float_of_int" | "float" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().external_call(
                "%floatofint",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Float),
            )))
        }
        "int_of_float" | "truncate" => {
            let v = lower_expr(ctx, fb, arg_id)?;
            Ok(Some(fb.hloml().external_call(
                "%intoffloat",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Int),
            )))
        }
        _ => Ok(None),
    }
}

/// Wraps an OCaml 5 `effc : 'a Effect.t -> (('a, 'b) continuation -> 'c) option` closure into a
/// `(eff, cont)` tuple-accepting closure forwarding `None` via `%reperform`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `user_effc` - User `effc` closure [`SsaVal`].
/// * `cont_ty` - Continuation [`MlirType`] (`ContDeep` or `ContShallow`).
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Wrapped `!hloml.closure` [`SsaVal`].
pub(super) fn wrap_option_effc_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    user_effc: SsaVal,
    cont_ty: MlirType,
    res_ty: MlirType,
) -> SsaVal {
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    let tuple_ty = MlirType::Hloml(HlomlType::Tuple);
    let adt_ty = MlirType::Hloml(HlomlType::Adt);
    let sym = ctx.fresh_symbol("opt_effc");
    let mut sub_fb = FunctionBuilder::new(
        &sym,
        SymbolVisibility::Private,
        &[cl_ty, tuple_ty],
        &[res_ty],
    );
    let entry = sub_fb.entry_args().to_vec();
    let ec_cap = entry
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: cl_ty });
    let pair_arg = entry.get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: tuple_ty,
    });

    let i0 = sub_fb.hloml().const_int(0);
    let i1 = sub_fb.hloml().const_int(1);
    let eff_v = sub_fb
        .hloml()
        .project_field(pair_arg, i0, MlirType::Hloml(HlomlType::Effect));
    let cont_v = sub_fb.hloml().project_field(pair_arg, i1, cont_ty);
    let opt = sub_fb.hloml().apply(ec_cap, &[eff_v], adt_ty);
    let tag = sub_fb.hloml().read_tag(opt);
    let some_disc = sub_fb.hloml().const_int(4096);
    let is_some = sub_fb.hloml().cmp(HlomlCmpPred::StructEq, tag, some_disc);
    let is_some_i1 = sub_fb.hloml().bool_to_i1(is_some);

    let (some_blk, _) = sub_fb.create_block(&[]);
    let (none_blk, _) = sub_fb.create_block(&[]);
    let (join_blk, join_args) = sub_fb.create_block(&[res_ty]);
    sub_fb.cf_cond_br(is_some_i1, some_blk, &[], none_blk, &[]);

    let _ = sub_fb.switch_to_block(some_blk);
    let clause = sub_fb.hloml().project_field(opt, i0, cl_ty);
    let some_ans = sub_fb.hloml().apply(clause, &[cont_v], res_ty);
    sub_fb.cf_br(join_blk, &[some_ans]);

    let _ = sub_fb.switch_to_block(none_blk);
    let none_ans =
        sub_fb
            .hloml()
            .external_call("%reperform", AttrFlag::Disabled, &[eff_v, cont_v], res_ty);
    sub_fb.cf_br(join_blk, &[none_ans]);

    let _ = sub_fb.switch_to_block(join_blk);
    let final_ans = join_args.first().copied().unwrap_or(some_ans);
    sub_fb.func_return(&[final_ans]);
    ctx.module_builder.add_function(sub_fb.finish());

    fb.hloml().make_closure(&sym, 1, &[user_effc])
}

/// Lowers `List.init len f` inline via single-pass tail-modulo-cons left-to-right iteration.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `len_expr` - Length [`ExprId`].
/// * `fn_expr` - Generator closure [`ExprId`].
/// * `res_ty` - Expected list result [`MlirType`].
///
/// # Returns
/// Constructed list [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub(super) fn lower_list_init_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    len_expr: ExprId,
    fn_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let len_raw = lower_expr(ctx, fb, len_expr)?;
    let len_v = fb
        .hloml()
        .coerce_to(len_raw, MlirType::Hloml(HlomlType::Int));
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let nil_v = fb.hloml().coerce_to(c0, res_ty);
    let nil_val = fb.hloml().coerce_to(c0, val_ty);

    let is_neg = fb.hloml().cmp(HlomlCmpPred::Lt, len_v, c0);
    let neg_i1 = fb.hloml().bool_to_i1(is_neg);
    let (err_blk, _) = fb.create_block(&[]);
    let (non_neg_blk, _) = fb.create_block(&[]);
    let (pos_blk, _) = fb.create_block(&[]);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(neg_i1, err_blk, &[], non_neg_blk, &[]);

    let _ = fb.switch_to_block(err_blk);
    let msg = fb.hloml().const_string("List.init");
    let exn = fb.hloml().make_exn("Invalid_argument", &[msg]);
    let raised = fb.hloml().raise(exn, res_ty);
    fb.cf_br(join_blk, &[raised]);

    let _ = fb.switch_to_block(non_neg_blk);
    let is_zero = fb.hloml().cmp(HlomlCmpPred::StructEq, len_v, c0);
    let zero_i1 = fb.hloml().bool_to_i1(is_zero);
    fb.cf_cond_br(zero_i1, join_blk, &[nil_v], pos_blk, &[]);

    let _ = fb.switch_to_block(pos_blk);
    let c0_boxed = fb.hloml().coerce_to(c0, val_ty);
    let first_v = fb.hloml().apply(fn_cl, &[c0_boxed], val_ty);
    let head_adt = fb.hloml().construct_adt(c0, &[first_v, nil_val]);
    let head_cell = fb.hloml().coerce_to(head_adt, res_ty);
    fb.cf_br(hdr_blk, &[c1, head_cell]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c1);
    let tail_phi = hdr_args.get(1).copied().unwrap_or(head_cell);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], join_blk, &[head_cell]);

    let _ = fb.switch_to_block(body_blk);
    let idx_boxed = fb.hloml().coerce_to(idx_phi, val_ty);
    let elem_v = fb.hloml().apply(fn_cl, &[idx_boxed], val_ty);
    let next_adt = fb.hloml().construct_adt(c0, &[elem_v, nil_val]);
    let next_cell = fb.hloml().coerce_to(next_adt, res_ty);
    let _ = fb.hloml().mutate_field(tail_phi, c1, next_cell);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, next_cell]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(nil_v))
}

/// Lowers `List.fold_left f init l` inline over standard `[]` / `hd :: tl` cons cells.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_expr` - Step function [`ExprId`].
/// * `init_expr` - Initial accumulator [`ExprId`].
/// * `list_expr` - Input list [`ExprId`].
/// * `res_ty` - Expected accumulator result [`MlirType`].
///
/// # Returns
/// Final folded accumulator [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub(super) fn lower_list_fold_left_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_expr: ExprId,
    init_expr: ExprId,
    list_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let adt_ty = MlirType::Hloml(HlomlType::Adt);
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));
    let init_raw = lower_expr(ctx, fb, init_expr)?;
    let init_v = fb.hloml().coerce_to(init_raw, res_ty);
    let list_raw = lower_expr(ctx, fb, list_expr)?;
    let list_v = fb.hloml().coerce_to(list_raw, adt_ty);

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let nil_val = fb.hloml().coerce_to(c0, val_ty);

    let (hdr_blk, hdr_args) = fb.create_block(&[adt_ty, res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, exit_args) = fb.create_block(&[res_ty]);
    fb.cf_br(hdr_blk, &[list_v, init_v]);

    let _ = fb.switch_to_block(hdr_blk);
    let cur_phi = hdr_args.first().copied().unwrap_or(list_v);
    let acc_phi = hdr_args.get(1).copied().unwrap_or(init_v);
    let cur_val = fb.hloml().coerce_to(cur_phi, val_ty);
    let is_nil = fb.hloml().cmp(HlomlCmpPred::PhysEq, cur_val, nil_val);
    let nil_i1 = fb.hloml().bool_to_i1(is_nil);
    fb.cf_cond_br(nil_i1, exit_blk, &[acc_phi], body_blk, &[]);

    let _ = fb.switch_to_block(body_blk);
    let hd_v = fb.hloml().project_field(cur_phi, c0, val_ty);
    let tl_v = fb.hloml().project_field(cur_phi, c1, adt_ty);
    let acc_boxed = fb.hloml().coerce_to(acc_phi, val_ty);
    let next_acc = fb.hloml().apply(fn_cl, &[acc_boxed, hd_v], res_ty);
    fb.cf_br(hdr_blk, &[tl_v, next_acc]);

    let _ = fb.switch_to_block(exit_blk);
    Ok(exit_args.first().copied().unwrap_or(init_v))
}

/// Lowers `Float`/`Int` scalar conversions and `Queue`/`List` inline container intrinsics.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `prefix` - Qualified module prefix.
/// * `name` - Member function name.
/// * `args` - Call arguments.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if lowered inline, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn try_lower_scalar_and_container_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if args.iter().any(|a| !matches!(a.label, ParamLabel::Nolabel)) {
        return Ok(None);
    }
    let norm_p = prefix.strip_prefix("Stdlib.").unwrap_or(prefix);
    match (norm_p, name, args) {
        ("Float", "of_int", [arg]) | ("Int", "to_float", [arg]) => {
            let v = lower_expr(ctx, fb, arg.expr)?;
            Ok(Some(fb.hloml().external_call(
                "%floatofint",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Float),
            )))
        }
        ("Int", "of_float", [arg]) | ("Float", "to_int", [arg]) => {
            let v = lower_expr(ctx, fb, arg.expr)?;
            Ok(Some(fb.hloml().external_call(
                "%intoffloat",
                AttrFlag::Disabled,
                &[v],
                MlirType::Hloml(HlomlType::Int),
            )))
        }
        ("Queue", "create", [unit_arg]) if ctx.typed.unit_name != "Queue" => {
            let _ = lower_expr(ctx, fb, unit_arg.expr)?;
            let z0 = fb.hloml().const_int(0);
            let z1 = fb.hloml().const_int(0);
            let z2 = fb.hloml().const_int(0);
            let rec = fb.hloml().construct_record(&[z0, z1, z2]);
            Ok(Some(fb.hloml().coerce_to(rec, res_ty)))
        }
        ("Queue", "add" | "push", [val_arg, q_arg]) if ctx.typed.unit_name != "Queue" => Ok(Some(
            lower_queue_add_inline(ctx, fb, val_arg.expr, q_arg.expr)?,
        )),
        ("Queue", "length", [q_arg]) if ctx.typed.unit_name != "Queue" => {
            let q_raw = lower_expr(ctx, fb, q_arg.expr)?;
            let q_rec = fb
                .hloml()
                .coerce_to(q_raw, MlirType::Hloml(HlomlType::Record));
            let c0 = fb.hloml().const_int(0);
            let len_v = fb
                .hloml()
                .project_field(q_rec, c0, MlirType::Hloml(HlomlType::Int));
            Ok(Some(fb.hloml().coerce_to(len_v, res_ty)))
        }
        ("Queue", "take" | "pop", [q_arg]) if ctx.typed.unit_name != "Queue" => {
            let Some(sym) = ctx
                .imported_ocmx
                .lookup("Queue", "take")
                .map(|s| s.direct_entry_symbol.as_str().to_owned())
            else {
                return Ok(None);
            };
            Ok(Some(lower_queue_take_inline(
                ctx, fb, q_arg.expr, &sym, res_ty,
            )?))
        }
        ("Hashtbl", "find_opt", [tbl_arg, key_arg]) if ctx.typed.unit_name != "Hashtbl" => {
            let Some(sym) = ctx
                .imported_ocmx
                .lookup("Hashtbl", "find_opt")
                .map(|s| s.direct_entry_symbol.as_str().to_owned())
            else {
                return Ok(None);
            };
            Ok(Some(lower_hashtbl_find_opt_inline(
                ctx,
                fb,
                tbl_arg.expr,
                key_arg.expr,
                &sym,
                res_ty,
            )?))
        }
        ("List", "init", [len_arg, fn_arg]) if ctx.typed.unit_name != "List" => Ok(Some(
            lower_list_init_inline(ctx, fb, len_arg.expr, fn_arg.expr, res_ty)?,
        )),
        ("List", "fold_left", [fn_arg, init_arg, list_arg]) if ctx.typed.unit_name != "List" => {
            Ok(Some(lower_list_fold_left_inline(
                ctx,
                fb,
                fn_arg.expr,
                init_arg.expr,
                list_arg.expr,
                res_ty,
            )?))
        }
        _ => Ok(None),
    }
}

/// Lowers `Queue.take q` / `Queue.pop q` inline on non-empty queues, delegating empty-queue
/// `Queue.Empty` exception raising to `take_sym` (`@Queue__take`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `q_expr` - Queue receiver [`ExprId`].
/// * `take_sym` - Direct `.ocmx` symbol for `Queue.take`.
/// * `res_ty` - Expected element result [`MlirType`].
///
/// # Returns
/// Dequeued head element [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub(super) fn lower_queue_take_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    q_expr: ExprId,
    take_sym: &str,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let q_raw = lower_expr(ctx, fb, q_expr)?;
    let q_rec = fb
        .hloml()
        .coerce_to(q_raw, MlirType::Hloml(HlomlType::Record));
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let first_v = fb.hloml().project_field(q_rec, c1, val_ty);
    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, first_v, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (empty_blk, _) = fb.create_block(&[]);
    let (pop_blk, _) = fb.create_block(&[]);
    let (single_blk, _) = fb.create_block(&[]);
    let (multi_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    fb.cf_cond_br(empty_i1, empty_blk, &[], pop_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let q_boxed = fb.hloml().coerce_to(q_rec, val_ty);
    let raised_v = fb.hloml().direct_call(take_sym, &[q_boxed], val_ty);
    let raised_res = fb.hloml().coerce_to(raised_v, res_ty);
    fb.cf_br(join_blk, &[raised_res]);

    let _ = fb.switch_to_block(pop_blk);
    let content_res = fb.hloml().project_field(first_v, c0, res_ty);
    let next_v = fb.hloml().project_field(first_v, c1, val_ty);
    let next_is_nil = fb.hloml().cmp(HlomlCmpPred::PhysEq, next_v, nil_v);
    let next_nil_i1 = fb.hloml().bool_to_i1(next_is_nil);
    fb.cf_cond_br(next_nil_i1, single_blk, &[], multi_blk, &[]);

    let _ = fb.switch_to_block(single_blk);
    let _ = fb.hloml().mutate_field(q_rec, c0, c0);
    let _ = fb.hloml().mutate_field(q_rec, c1, nil_v);
    let _ = fb.hloml().mutate_field(q_rec, c2, nil_v);
    fb.cf_br(join_blk, &[content_res]);

    let _ = fb.switch_to_block(multi_blk);
    let old_len = fb.hloml().project_field(q_rec, c0, int_ty);
    let new_len = fb.hloml().int_binop(HlomlIntBinOp::Sub, old_len, c1);
    let _ = fb.hloml().mutate_field(q_rec, c0, new_len);
    let _ = fb.hloml().mutate_field(q_rec, c1, next_v);
    fb.cf_br(join_blk, &[content_res]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(content_res))
}

/// Lowers `Hashtbl.find_opt tbl key` with an inline empty/first-bucket probe (`caml_hash` + `=`),
/// falling back to `find_opt_sym` (`@Hashtbl__find_opt`) only when a bucket chain has depth `>= 2`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tbl_expr` - Hash table [`ExprId`].
/// * `key_expr` - Lookup key [`ExprId`].
/// * `find_opt_sym` - Direct `.ocmx` symbol for `Hashtbl.find_opt`.
/// * `res_ty` - Expected `'b option` [`MlirType`].
///
/// # Returns
/// Optional lookup result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub(super) fn lower_hashtbl_find_opt_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    tbl_expr: ExprId,
    key_expr: ExprId,
    find_opt_sym: &str,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let tbl_raw = lower_expr(ctx, fb, tbl_expr)?;
    let key_raw = lower_expr(ctx, fb, key_expr)?;
    let tbl_rec = fb
        .hloml()
        .coerce_to(tbl_raw, MlirType::Hloml(HlomlType::Record));

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let c10 = fb.hloml().const_int(10);
    let c100 = fb.hloml().const_int(100);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let none_adt = fb.hloml().coerce_to(c0, MlirType::Hloml(HlomlType::Adt));
    let none_res = fb.hloml().coerce_to(none_adt, res_ty);

    let data_arr = fb
        .hloml()
        .project_field(tbl_rec, c1, MlirType::Hloml(HlomlType::Array));
    let seed_int = fb.hloml().project_field(tbl_rec, c2, int_ty);
    let nb = fb.hloml().array_len(data_arr);
    let key_val = fb.hloml().coerce_to(key_raw, val_ty);
    let h_int = fb.hloml().external_call(
        "caml_hash",
        AttrFlag::Enabled,
        &[c10, c100, seed_int, key_val],
        int_ty,
    );
    let mask = fb.hloml().int_binop(HlomlIntBinOp::Sub, nb, c1);
    let idx = fb.hloml().int_binop(HlomlIntBinOp::And, h_int, mask);
    let b_val = fb.hloml().project_field(data_arr, idx, val_ty);

    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, b_val, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (cons_blk, _) = fb.create_block(&[]);
    let (hit_blk, _) = fb.create_block(&[]);
    let (miss1_blk, _) = fb.create_block(&[]);
    let (chain_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);
    fb.cf_cond_br(empty_i1, join_blk, &[none_res], cons_blk, &[]);

    let _ = fb.switch_to_block(cons_blk);
    let k1 = fb.hloml().project_field(b_val, c0, key_raw.ty);
    let d1 = fb.hloml().project_field(b_val, c1, val_ty);
    let eq_b = fb.hloml().cmp(HlomlCmpPred::StructEq, k1, key_raw);
    let eq_i1 = fb.hloml().bool_to_i1(eq_b);
    fb.cf_cond_br(eq_i1, hit_blk, &[], miss1_blk, &[]);

    let _ = fb.switch_to_block(hit_blk);
    let some_adt = fb.hloml().construct_adt(c0, &[d1]);
    let some_res = fb.hloml().coerce_to(some_adt, res_ty);
    fb.cf_br(join_blk, &[some_res]);

    let _ = fb.switch_to_block(miss1_blk);
    let next1 = fb.hloml().project_field(b_val, c2, val_ty);
    let next_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, next1, nil_v);
    let next_empty_i1 = fb.hloml().bool_to_i1(next_empty);
    fb.cf_cond_br(next_empty_i1, join_blk, &[none_res], chain_blk, &[]);

    let _ = fb.switch_to_block(chain_blk);
    let tbl_val = fb.hloml().coerce_to(tbl_rec, val_ty);
    let slow_v = fb
        .hloml()
        .direct_call(find_opt_sym, &[tbl_val, key_val], val_ty);
    let slow_res = fb.hloml().coerce_to(slow_v, res_ty);
    fb.cf_br(join_blk, &[slow_res]);

    let _ = fb.switch_to_block(join_blk);
    Ok(join_args.first().copied().unwrap_or(none_res))
}

/// Lowers OCaml 5 `Effect`, `Domain`, `Atomic`, `Atomic.Loc`, `Lazy`, `Array`, `Float.Array`, `Iarray`, and `Oo` module intrinsics.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `prefix` - Dotted module prefix (`"Effect"`, `"Effect.Deep"`, `"Atomic.Loc"`, `"Float.Array"`).
/// * `name` - Function name.
/// * `args` - Call arguments.
/// * `res_ty` - Result [`MlirType`].
///
/// # Returns
/// Optional lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn try_lower_qualified_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if let Some(arr_val) =
        try_lower_array_storage_intrinsic(ctx, fb, call_expr_id, prefix, name, args, res_ty)?
    {
        return Ok(Some(arr_val));
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(sc_val) =
        try_lower_scalar_and_container_intrinsic(ctx, fb, prefix, name, args, res_ty)?
    {
        return Ok(Some(sc_val));
    }
    let Some(kind) = classify_qualified_intrinsic(prefix, name, args.len()) else {
        return Ok(None);
    };
    let has_stdlib = ctx
        .typed
        .arena
        .type_decls_iter()
        .any(|(_, d)| d.display_name == "in_channel" || d.display_name == "Stdlib.in_channel");
    if has_stdlib
        && (prefix == "Effect.Shallow" || prefix == "Domain" || prefix.starts_with("Domain."))
    {
        return Ok(None);
    }
    let mut vals = Vec::with_capacity(args.len());
    for a in args {
        vals.push(lower_expr(ctx, fb, a.expr)?);
    }
    let fallback = SsaVal { id: 0, ty: res_ty };
    let a0 = vals.first().copied().unwrap_or(fallback);
    let a1 = vals.get(1).copied().unwrap_or(a0);
    let a2 = vals.get(2).copied().unwrap_or(a1);
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    match kind {
        QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepTry) => {
            let c0 = fb.hloml().const_int(0);
            let ec_raw = fb.hloml().project_field(a2, c0, cl_ty);
            let (rc, xc) = synthesize_try_with_retc_exnc(ctx, fb, res_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContDeep),
                res_ty,
            );
            Ok(Some(fb.hloml().match_with_deep(a0, a1, rc, xc, ec, res_ty)))
        }
        QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepMatch) => {
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let c2 = fb.hloml().const_int(2);
            let rc = fb.hloml().project_field(a2, c0, cl_ty);
            let xc = fb.hloml().project_field(a2, c1, cl_ty);
            let ec_raw = fb.hloml().project_field(a2, c2, cl_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContDeep),
                res_ty,
            );
            Ok(Some(fb.hloml().match_with_deep(a0, a1, rc, xc, ec, res_ty)))
        }
        QualifiedIntrinsic::Handler(HandlerIntrinsic::ShallowContinue) => {
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let c2 = fb.hloml().const_int(2);
            let rc = fb.hloml().project_field(a2, c0, cl_ty);
            let xc = fb.hloml().project_field(a2, c1, cl_ty);
            let ec_raw = fb.hloml().project_field(a2, c2, cl_ty);
            let ec = wrap_option_effc_closure(
                ctx,
                fb,
                ec_raw,
                MlirType::Hloml(HlomlType::ContShallow),
                res_ty,
            );
            Ok(Some(
                fb.hloml().continue_with_shallow(a0, a1, rc, xc, ec, res_ty),
            ))
        }
        QualifiedIntrinsic::Simple(skind) => Ok(Some(emit_simple_qualified_intrinsic(
            fb, skind, a0, a1, a2, res_ty,
        ))),
    }
}

/// Synthesizes identity `retc = fun v -> v` and re-raising `exnc = fun e -> raise e` closures for `Effect.Deep.try_with`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `res_ty` - Handler result [`MlirType`].
///
/// # Returns
/// Pair `(retc_closure, exnc_closure)`.
pub(super) fn synthesize_try_with_retc_exnc(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    res_ty: MlirType,
) -> (SsaVal, SsaVal) {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let retc_sym = ctx.fresh_symbol("try_with_retc");
    let mut rfb = FunctionBuilder::new(&retc_sym, SymbolVisibility::Private, &[res_ty], &[res_ty]);
    let rv = rfb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: res_ty });
    rfb.func_return(&[rv]);
    ctx.module_builder.add_function(rfb.finish());

    let exnc_sym = ctx.fresh_symbol("try_with_exnc");
    let mut xfb = FunctionBuilder::new(&exnc_sym, SymbolVisibility::Private, &[val_ty], &[res_ty]);
    let ev = xfb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: val_ty });
    let raised = xfb.hloml().raise(ev, res_ty);
    xfb.func_return(&[raised]);
    ctx.module_builder.add_function(xfb.finish());

    (
        fb.hloml().make_closure(&retc_sym, 1, &[]),
        fb.hloml().make_closure(&exnc_sym, 1, &[]),
    )
}
