// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Core expression lowering, constants, identifiers, short-circuit booleans, loops, and `let*` bindings.

use crate::closure_lower::apply_expression;
use crate::closure_lower::collect_free_vars_expr;
use crate::closure_lower::lift_zero_arg_thunk;
use crate::closure_lower::lower_function_expr;
use crate::closure_lower::lower_let_group;
use crate::data_and_containers::{
    lower_array_expr, lower_construct_expr, lower_field_proj_expr, lower_field_set_expr,
    lower_index_expr, lower_poly_variant_expr, lower_record_expr, lower_tuple_expr,
};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::module_object_lower::lower_clone_object;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::module_object_lower::lower_immediate_object;
use crate::module_object_lower::lower_let_local_item;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::module_object_lower::lower_new_instance;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::module_object_lower::lower_send_method;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::module_object_lower::lower_set_inst_var;
use crate::module_object_lower::resolve_mod_path_val;
use crate::ocmx_lower::resolve_zero_cap_fn;
use crate::pattern_compile::bind_irrefutable_pattern;
use crate::pattern_compile::collect_pattern_vars;
use crate::pattern_compile::lower_match_expr;
use crate::pattern_compile::lower_try_expr;
use crate::{LowerCtx, module_object_lower, sanitize_symbol, value_name_str};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::{format_lower, tmc_lower};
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
use olang_sema::types::SemSig;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::BoolLit;
use olang_syntax::ast::Constant;
use olang_syntax::ast::DirectionFlag;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::ValueName;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use olang_types::ocaml_abi::OcamlInt63;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Short-circuit boolean operator mode (`&&` vs `||`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShortCircuitKind {
    /// Logical conjunction `&&` (short-circuits to `false` when LHS is `false`).
    LogicalAnd,
    /// Logical disjunction `||` / `or` (short-circuits to `true` when LHS is `true`).
    LogicalOr,
}

/// First-class binary arithmetic operator classification for curried 2-argument closure synthesis.
#[derive(Clone, Copy)]
pub(super) enum FirstClassArithBinOp {
    /// Binary integer arithmetic or bitwise operator (`+`, `-`, `*`, `/`, `mod`, `land`, `lor`, `lxor`, `lsl`, `lsr`, `asr`).
    Int(HlomlIntBinOp),
    /// Binary IEEE-754 floating-point operator (`+.`, `-.`, `*.`, `/.`).
    Float(HlomlFloatBinOp),
}

/// Maps a standard OCaml binary arithmetic operator name to its [`FirstClassArithBinOp`].
///
/// # Arguments
/// * `key` - Unqualified or `Stdlib.`-stripped operator name.
///
/// # Returns
/// `Some(FirstClassArithBinOp)` for built-in binary int/float operators, else `None`.
pub(super) fn classify_first_class_arith_binop(key: &str) -> Option<FirstClassArithBinOp> {
    match key {
        "+" | "Stdlib.+" | "Int.add" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Add)),
        "-" | "Stdlib.-" | "Int.sub" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Sub)),
        "*" | "Stdlib.*" | "Int.mul" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Mul)),
        "/" | "Stdlib./" | "Int.div" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Div)),
        "mod" | "Stdlib.mod" | "Int.rem" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Rem)),
        "land" | "Stdlib.land" | "Int.logand" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::And))
        }
        "lor" | "Stdlib.lor" | "Int.logor" => Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Or)),
        "lxor" | "Stdlib.lxor" | "Int.logxor" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Xor))
        }
        "lsl" | "Stdlib.lsl" | "Int.shift_left" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Shl))
        }
        "lsr" | "Stdlib.lsr" | "Int.shift_right_logical" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Lshr))
        }
        "asr" | "Stdlib.asr" | "Int.shift_right" => {
            Some(FirstClassArithBinOp::Int(HlomlIntBinOp::Ashr))
        }
        "+." | "Stdlib.+." | "Float.add" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Add)),
        "-." | "Stdlib.-." | "Float.sub" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Sub)),
        "*." | "Stdlib.*." | "Float.mul" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Mul)),
        "/." | "Stdlib./." | "Float.div" => Some(FirstClassArithBinOp::Float(HlomlFloatBinOp::Div)),
        _ => None,
    }
}

/// Splits an unsigned OCaml integer body into `(radix, digits)` (`0x`, `0o`, `0b`, or decimal).
///
/// # Arguments
/// * `body` - Unsigned digit string after sign stripping.
///
/// # Returns
/// Pair `(radix, digits_slice)`.
pub(super) fn split_int_radix(body: &str) -> (u32, &str) {
    if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        return (16, h);
    }
    if let Some(o) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
        return (8, o);
    }
    if let Some(b) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        return (2, b);
    }
    (10, body)
}

/// Parses an OCaml integer literal string (supporting `-`, `+`, `_`, `0x`, `0o`, `0b`) into `i64`.
///
/// # Arguments
/// * `raw` - Surface integer literal text.
///
/// # Returns
/// Parsed `i64` (wrapping on 64-bit bounds).
#[must_use]
pub fn parse_ocaml_int_lit(raw: &str) -> i64 {
    let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
    let (neg, body) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned.as_str()), |rest| (true, rest));
    let body = body.strip_prefix('+').unwrap_or(body);
    let (radix, digits) = split_int_radix(body);
    let mag = u64::from_str_radix(digits, radix).unwrap_or(0);
    if neg {
        0_i64.wrapping_sub(mag.cast_signed())
    } else {
        mag.cast_signed()
    }
}

/// Parses an OCaml decimal or hexadecimal (`0x1.fp-3`) float literal into `f64`.
///
/// # Arguments
/// * `raw` - Surface float literal text.
///
/// # Returns
/// IEEE-754 `f64` value.
#[must_use]
pub fn parse_ocaml_float_lit(raw: &str) -> f64 {
    let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
    if let Ok(v) = cleaned.parse::<f64>() {
        return v;
    }
    let (neg, rest) = cleaned
        .strip_prefix('-')
        .map_or((false, cleaned.as_str()), |r| (true, r));
    let hex_body = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .unwrap_or(rest);
    let (mant_str, exp_str) = hex_body.split_once(['p', 'P']).unwrap_or((hex_body, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    let (int_part, frac_part) = mant_str.split_once('.').unwrap_or((mant_str, ""));
    let mut acc = 0.0_f64;
    for ch in int_part.chars() {
        acc = acc.mul_add(16.0, f64::from(ch.to_digit(16).unwrap_or(0)));
    }
    let mut scale = 1.0_f64 / 16.0;
    for ch in frac_part.chars() {
        acc = f64::from(ch.to_digit(16).unwrap_or(0)).mul_add(scale, acc);
        scale /= 16.0;
    }
    let val = acc * 2.0_f64.powi(exp);
    if neg { -val } else { val }
}

/// Lowers a surface [`Constant`] literal into an `hloml` [`SsaVal`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `constant` - Surface [`Constant`].
///
/// # Returns
/// Materialized [`SsaVal`].
pub fn lower_constant(fb: &mut FunctionBuilder, constant: &Constant) -> SsaVal {
    let mut hb = fb.hloml();
    match constant {
        Constant::Unit => hb.const_unit(),
        Constant::Bool(BoolLit::False) => hb.const_bool(AttrFlag::Disabled),
        Constant::Bool(BoolLit::True) => hb.const_bool(AttrFlag::Enabled),
        Constant::Char(b) => hb.const_char(*b),
        Constant::String(bytes) => {
            let text = String::from_utf8_lossy(bytes);
            hb.const_string(&text)
        }
        Constant::RawString { body, .. } => hb.const_string(body),
        Constant::Float(text) => hb.const_float(parse_ocaml_float_lit(text)),
        Constant::Int(text, suffix) => {
            let parsed = parse_ocaml_int_lit(text);
            match suffix {
                IntSuffix::Int63 => hb.const_int(OcamlInt63::from_wrapping_i64(parsed).raw()),
                IntSuffix::Int32 => {
                    let low32 =
                        u32::try_from(parsed.cast_unsigned() & 0xFFFF_FFFF_u64).unwrap_or(0);
                    hb.box_int32(low32.cast_signed())
                }
                IntSuffix::Int64 => hb.box_int64(parsed),
                IntSuffix::NativeInt => hb.box_nativeint(parsed),
            }
        }
    }
}

/// Resolves a qualified or unqualified value identifier in `ctx` (projecting module/ivar slots if needed).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `qual` - Qualified [`ValueName`].
/// * `span` - Reference [`SourceSpan`] used for `#line`-resolved `__LINE__` / `__FILE__` / `__LOC__` / `__POS__`.
/// * `expected_ty` - Expected [`MlirType`] at the reference site.
///
/// # Returns
/// Resolved [`SsaVal`].
pub fn lower_ident_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    qual: &QualIdent<ValueName>,
    span: SourceSpan,
    expected_ty: MlirType,
) -> SsaVal {
    let key = value_name_str(&qual.name);
    if let Some(mp) = &qual.module_path
        && let Some(mdesc) = resolve_mod_path_val(ctx, fb, mp)
    {
        let pos = mdesc.slot_names.iter().position(|s| s == &key).unwrap_or(0);
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        return fb.hloml().unpack_module(mdesc.ssa, idx, expected_ty);
    }
    if qual.module_path.is_none() {
        if let Some(&v) = ctx.val_env.get(&key) {
            return fb.hloml().coerce_to(v, expected_ty);
        }
        if let Some(z) = resolve_zero_cap_fn(ctx, &key).cloned() {
            let arity = i64::try_from(z.param_tys.len()).unwrap_or(1);
            let cl = fb.hloml().make_closure(&z.sym, arity, &[]);
            return fb.hloml().coerce_to(cl, expected_ty);
        }
        if let Some((c, None)) = ctx.const_bindings.get(&key).cloned() {
            let cv = lower_constant(fb, &c);
            return fb.hloml().coerce_to(cv, expected_ty);
        }
        if let Some(self_ctx) = &ctx.active_self
            && let Some(&slot) = self_ctx.ivar_slots.get(&key)
        {
            let base_idx = fb.hloml().const_int(slot);
            let idx = self_ctx.slot_delta.map_or(base_idx, |d| {
                fb.hloml().int_binop(HlomlIntBinOp::Add, base_idx, d)
            });
            return fb
                .hloml()
                .project_field(self_ctx.self_obj, idx, expected_ty);
        }
        if let Some(loc_val) = try_lower_location_macro(ctx, fb, &key, span, expected_ty) {
            return loc_val;
        }
    }
    let full_key = match &qual.module_path {
        Some(mp) => format!("{}.{key}", format_mod_path_resolved(ctx, mp)),
        None => key,
    };
    synthesize_builtin_value(ctx, fb, &full_key, expected_ty)
}

/// Lowers OCaml built-in `#line`-aware location identifiers (`__LINE__`, `__FILE__`, `__MODULE__`, `__LOC__`, `__FUNCTION__`, `__POS__`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `key` - Unqualified identifier name.
/// * `span` - Reference [`SourceSpan`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// `Some(SsaVal)` when `key` is a built-in location identifier, else `None`.
pub(super) fn try_lower_location_macro(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    key: &str,
    span: SourceSpan,
    expected_ty: MlirType,
) -> Option<SsaVal> {
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let end_loc = ctx.typed.source_map.resolve_offset(span.end());
    let file_s = loc.file.display().to_string();
    let line_i = i64::try_from(loc.line.get()).unwrap_or(1);
    let col_start = i64::try_from(loc.column.get().saturating_sub(1)).unwrap_or(0);
    let col_end = i64::try_from(end_loc.column.get().saturating_sub(1)).unwrap_or(col_start);
    let raw = match key {
        "__LINE__" => fb.hloml().const_int(line_i),
        "__FILE__" => fb.hloml().const_string(&file_s),
        "__MODULE__" | "__FUNCTION__" => fb.hloml().const_string(&ctx.typed.unit_name),
        "__LOC__" => fb.hloml().const_string(&format!(
            "File \"{file_s}\", line {line_i}, characters {col_start}-{col_end}"
        )),
        "__POS__" => {
            let fs = fb.hloml().const_string(&file_s);
            let li = fb.hloml().const_int(line_i);
            let cs = fb.hloml().const_int(col_start);
            let ce = fb.hloml().const_int(col_end);
            fb.hloml().construct_tuple(&[fs, li, cs, ce])
        }
        _ => return None,
    };
    Some(fb.hloml().coerce_to(raw, expected_ty))
}

/// Synthesizes a first-class closure or runtime global lookup for stdlib primitives (`+`, `Int.max_int`, etc.).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `key` - Qualified or unqualified value/operator name.
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// Materialized [`SsaVal`].
pub fn synthesize_builtin_value(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    key: &str,
    expected_ty: MlirType,
) -> SsaVal {
    match key {
        "max_int" | "Int.max_int" => {
            let v = fb.hloml().const_int(OcamlInt63::MAX);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "min_int" | "Int.min_int" => {
            let v = fb.hloml().const_int(OcamlInt63::MIN);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "infinity" | "Float.infinity" => {
            let v = fb.hloml().const_float(f64::INFINITY);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "neg_infinity" | "Float.neg_infinity" => {
            let v = fb.hloml().const_float(f64::NEG_INFINITY);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        "nan" | "Float.nan" => {
            let v = fb.hloml().const_float(f64::NAN);
            return fb.hloml().coerce_to(v, expected_ty);
        }
        _ => {}
    }
    if expected_ty == MlirType::Hloml(HlomlType::Closure) {
        if let Some(binop) = classify_first_class_arith_binop(key) {
            let sym = ctx.fresh_symbol("prim_fn");
            let elem_ty = match binop {
                FirstClassArithBinOp::Float(_) => MlirType::Hloml(HlomlType::Float),
                FirstClassArithBinOp::Int(_) => MlirType::Hloml(HlomlType::Int),
            };
            let mut pfb = FunctionBuilder::new(
                &sym,
                SymbolVisibility::Private,
                &[elem_ty, elem_ty],
                &[elem_ty],
            );
            let args = pfb.entry_args().to_vec();
            let a0 = args
                .first()
                .copied()
                .unwrap_or(SsaVal { id: 0, ty: elem_ty });
            let a1 = args.get(1).copied().unwrap_or(a0);
            let out = match binop {
                FirstClassArithBinOp::Float(fop) => pfb.hloml().float_binop(fop, a0, a1),
                FirstClassArithBinOp::Int(iop) => pfb.hloml().int_binop(iop, a0, a1),
            };
            pfb.func_return(&[out]);
            ctx.module_builder.add_function(pfb.finish());
            return fb.hloml().make_closure(&sym, 2, &[]);
        }
        let sym = ctx.fresh_symbol("prim_fn");
        let v_ty = MlirType::Hloml(HlomlType::Val);
        let mut pfb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &[v_ty], &[v_ty]);
        let p0 = pfb
            .entry_args()
            .first()
            .copied()
            .unwrap_or(SsaVal { id: 0, ty: v_ty });
        let out = pfb.hloml().external_call(
            &format!("olang_prim_{}", sanitize_symbol(key)),
            AttrFlag::Disabled,
            &[p0],
            v_ty,
        );
        pfb.func_return(&[out]);
        ctx.module_builder.add_function(pfb.finish());
        return fb.hloml().make_closure(&sym, 1, &[]);
    }
    fb.hloml().external_call(
        &format!("olang_global_{}", sanitize_symbol(key)),
        AttrFlag::Disabled,
        &[],
        expected_ty,
    )
}

/// Lowers short-circuit boolean `&&` or `||` via CFG blocks.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - [`ShortCircuitKind`] (`LogicalAnd` or `LogicalOr`).
/// * `lhs_id` - Left operand [`ExprId`].
/// * `rhs_id` - Right operand [`ExprId`].
///
/// # Returns
/// `!hloml.bool` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_short_circuit_bool(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    kind: ShortCircuitKind,
    lhs_id: ExprId,
    rhs_id: ExprId,
) -> OlangResult<SsaVal> {
    let lhs_val = lower_expr(ctx, fb, lhs_id)?;
    let lhs_bool = fb
        .hloml()
        .coerce_to(lhs_val, MlirType::Hloml(HlomlType::Bool));
    let pred_i1 = fb.hloml().bool_to_i1(lhs_bool);
    let (rhs_blk, _) = fb.create_block(&[]);
    let (short_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Bool)]);

    let short_flag = match kind {
        ShortCircuitKind::LogicalAnd => {
            fb.cf_cond_br(pred_i1, rhs_blk, &[], short_blk, &[]);
            AttrFlag::Disabled
        }
        ShortCircuitKind::LogicalOr => {
            fb.cf_cond_br(pred_i1, short_blk, &[], rhs_blk, &[]);
            AttrFlag::Enabled
        }
    };

    fb.switch_to_block(short_blk)?;
    let short_const = fb.hloml().const_bool(short_flag);
    fb.cf_br(join_blk, &[short_const]);

    fb.switch_to_block(rhs_blk)?;
    let rhs_val = lower_expr(ctx, fb, rhs_id)?;
    let rhs_bool = fb
        .hloml()
        .coerce_to(rhs_val, MlirType::Hloml(HlomlType::Bool));
    fb.cf_br(join_blk, &[rhs_bool]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(lhs_bool))
}

/// Formats a [`ModPath`] as a dotted string (`"Effect.Deep"`).
///
/// # Arguments
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Dotted path string.
#[must_use]
pub fn format_mod_path_flat(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => u.as_str().to_owned(),
        ModPath::Dot(base, sub) => format!("{}.{}", format_mod_path_flat(base), sub.as_str()),
        ModPath::Apply(f, a) => format!("{}({})", format_mod_path_flat(f), format_mod_path_flat(a)),
    }
}

/// Formats a [`ModPath`] as a dotted string after expanding `-no-alias-deps` root module aliases
/// (`Stdlib.List` -> `"List"`, `UserLib.Foo` -> `"UserLib__Foo"`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Canonical dotted module path string.
#[must_use]
pub fn format_mod_path_resolved(ctx: &LowerCtx<'_>, mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => {
            if !ctx.mod_env.contains_key(u.as_str())
                && !ctx.val_env.contains_key(u.as_str())
                && let Some(target) = ctx.typed.sig_body.module_aliases.get(u.as_str())
            {
                return target.clone();
            }
            u.as_str().to_owned()
        }
        ModPath::Dot(base, sub) => {
            let base_s = format_mod_path_resolved(ctx, base);
            if !base_s.contains('.')
                && !ctx.mod_env.contains_key(base_s.as_str())
                && !ctx.val_env.contains_key(base_s.as_str())
                && let Some(&sid) = ctx.typed.external_modules.get(base_s.as_str())
                && let Ok(SemSig::Structure(body)) = ctx.typed.arena.get_sig(sid)
                && let Some(target) = body.module_aliases.get(sub.as_str())
            {
                return target.clone();
            }
            format!("{base_s}.{}", sub.as_str())
        }
        ModPath::Apply(f, a) => format!(
            "{}({})",
            format_mod_path_resolved(ctx, f),
            format_mod_path_resolved(ctx, a)
        ),
    }
}

/// Lowers any surface [`ExprId`] into an `hloml` [`SsaVal`].
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Surface [`ExprId`].
///
/// # Returns
/// Produced [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn lower_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
) -> OlangResult<SsaVal> {
    let node = ctx.ast.get(expr_id)?.clone();
    ctx.record_expr_span(node.span);
    let prev_loc = fb.set_current_loc(Some(ctx.span_to_mlir_loc(node.span)));
    let res = lower_expr_node(ctx, fb, expr_id, &node).map(|val| {
        if let Some(&erased_opts) = ctx.typed.erased_optional_args.get(&expr_id) {
            let zero = fb.hloml().const_int(0);
            let none_val = fb.hloml().construct_adt(zero, &[]);
            let none_args = vec![none_val; erased_opts];
            let clos_ty = MlirType::Hloml(HlomlType::Closure);
            let coerced = fb.hloml().coerce_to(val, clos_ty);
            fb.hloml().apply(coerced, &none_args, clos_ty)
        } else {
            val
        }
    });
    let _ = fb.set_current_loc(prev_loc);
    res
}

/// Dispatches an already-fetched [`olang_syntax::ast::AstNode<Expr>`] into `hloml` operations.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Surface [`ExprId`].
/// * `node` - Cloned expression node.
///
/// # Returns
/// Produced [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub(super) fn lower_expr_node(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    node: &olang_syntax::ast::AstNode<Expr>,
) -> OlangResult<SsaVal> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if ctx
        .active_tmc
        .as_ref()
        .is_some_and(|tmc| tmc.leaf_tail_ids.contains(&expr_id))
    {
        return tmc_lower::lower_tmc_leaf_expr(ctx, fb, expr_id, node);
    }
    let expected_ty = resolve_expr_expected_ty(ctx, expr_id);
    let val = match &node.kind {
        Expr::Constant(c) => lower_constant_or_format_expr(ctx, fb, expr_id, c),
        Expr::Ident(q) => lower_ident_expr(ctx, fb, q, node.span, expected_ty),
        Expr::Let {
            rec_flag,
            bindings,
            body,
        } => lower_scoped_let_expr(ctx, fb, *rec_flag, bindings, *body)?,
        Expr::LetOp {
            let_op,
            first,
            ands,
            body,
        } => lower_let_op_expr(ctx, fb, let_op, first, ands, *body, expected_ty)?,
        Expr::LetLocalItem { item, body } => lower_let_local_item(ctx, fb, item, *body)?,
        Expr::Function(fexpr) => lower_function_expr(ctx, fb, fexpr, expected_ty)?,
        Expr::Apply { func, args } => apply_expression(ctx, fb, expr_id, *func, args, expected_ty)?,
        Expr::Match { scrutinee, arms } => {
            lower_match_expr(ctx, fb, *scrutinee, arms, expected_ty, node.span)?
        }
        Expr::Try { body, arms } => lower_try_expr(ctx, fb, *body, arms, expected_ty, node.span)?,
        Expr::Tuple(items) => lower_tuple_expr(ctx, fb, items)?,
        Expr::Construct { ctor, arg } => {
            lower_construct_expr(ctx, fb, expr_id, ctor, *arg, expected_ty)?
        }
        Expr::PolyVariant { tag, arg } => lower_poly_variant_expr(ctx, fb, tag.as_str(), *arg)?,
        Expr::Record { base, fields } => lower_record_expr(ctx, fb, expr_id, *base, fields)?,
        Expr::Field { base, field } => {
            lower_field_proj_expr(ctx, fb, *base, &field.name, expected_ty)?
        }
        Expr::SetField { base, field, value } => {
            lower_field_set_expr(ctx, fb, *base, &field.name, *value)?
        }
        Expr::Index {
            bracket,
            base,
            indices,
            assign,
            ..
        } => lower_index_expr(ctx, fb, *bracket, *base, indices, *assign, expected_ty)?,
        Expr::AtomicLoc { base, field } => lower_atomic_loc_expr(ctx, fb, *base, &field.name)?,
        Expr::Array { kind, elems } => lower_array_expr(ctx, fb, *kind, elems, expected_ty)?,
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => lower_if_expr(ctx, fb, *cond, *then_br, *else_br, expected_ty)?,
        Expr::Sequence { first, second } => lower_seq_expr(ctx, fb, *first, *second)?,
        Expr::While { cond, body } => lower_while_expr(ctx, fb, *cond, *body)?,
        Expr::For {
            var,
            start,
            dir,
            finish,
            body,
        } => lower_for_expr(ctx, fb, var.as_ref(), *start, *dir, *finish, *body)?,
        Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } => lower_expr(ctx, fb, *expr)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::SendMethod { recv, method_name } => {
            lower_send_method(ctx, fb, *recv, method_name.as_str(), expected_ty)?
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::NewInstance(q) => lower_new_instance(ctx, fb, q, expected_ty)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::SetInstVar { name, value } => lower_set_inst_var(ctx, fb, name.as_str(), *value)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::CloneObject(updates) => lower_clone_object(ctx, fb, updates)?,
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        Expr::ImmediateObject(obody) => lower_immediate_object(ctx, fb, obody)?,
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_) => fb.hloml().const_unit(),
        Expr::PackModule { expr, sig_ty } => {
            module_object_lower::lower_pack_module_expr(ctx, fb, expr_id, *expr, sig_ty.as_ref())?
        }
        Expr::Assert(cond) => lower_assert_expr(ctx, fb, *cond, node.span)?,
        Expr::Lazy(inner) => lower_lazy_expr(ctx, fb, *inner)?,
        Expr::Extension { name, payload } => {
            lower_extension_expr(ctx, fb, name.as_str(), payload, expected_ty)?
        }
    };
    Ok(fb.hloml().coerce_to(val, expected_ty))
}

/// Resolves the expected [`MlirType`] for `expr_id`, returning `!hloml.unit` inside destination-passing TMC tails.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `expr_id` - Expression handle.
///
/// # Returns
/// Expected [`MlirType`].
pub(super) fn resolve_expr_expected_ty(ctx: &LowerCtx<'_>, expr_id: ExprId) -> MlirType {
    if ctx
        .active_tmc
        .as_ref()
        .is_some_and(|tmc| tmc.dst.is_some() && tmc.all_tail_ids.contains(&expr_id))
    {
        MlirType::Hloml(HlomlType::Unit)
    } else {
        ctx.expr_mlir_type(expr_id)
    }
}

/// Lowers `first; second` sequence expressions in left-to-right order.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `first` - Discarded LHS [`ExprId`].
/// * `second` - Returned RHS [`ExprId`].
///
/// # Returns
/// Lowered `second` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on sub-expression lowering failure.
pub(super) fn lower_seq_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    first: ExprId,
    second: ExprId,
) -> OlangResult<SsaVal> {
    let _ = lower_expr(ctx, fb, first)?;
    lower_expr(ctx, fb, second)
}

/// Lowers `lazy <expr>` by lifting a zero-arg thunk and wrapping it with `hloml.make_lazy`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `inner` - Delayed body [`ExprId`].
///
/// # Returns
/// `!hloml.val` lazy block [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on thunk lowering failure.
pub(super) fn lower_lazy_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    inner: ExprId,
) -> OlangResult<SsaVal> {
    let thunk = lift_zero_arg_thunk(ctx, fb, inner)?;
    Ok(fb.hloml().make_lazy(thunk))
}

/// Lowers a [`Constant`] or nominal `CamlinternalFormatBasics.format6` GADT literal.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Constant expression [`ExprId`].
/// * `c` - Parsed [`Constant`].
///
/// # Returns
/// Lowered constant or `Format (fmt, str)` ADT [`SsaVal`].
pub(super) fn lower_constant_or_format_expr(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
    c: &Constant,
) -> SsaVal {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(gnode) = ctx.typed.format_gadt_ast.get(&expr_id)
        && format_lower::is_nominal_format6_type(
            &ctx.typed.arena,
            ctx.typed.expr_types.get(&expr_id).copied(),
        )
    {
        return format_lower::lower_format_gadt_node(fb, gnode);
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let _ = (ctx, expr_id);
    lower_constant(fb, c)
}

/// Lowers `let [rec] bindings in body` while restoring the enclosing scope afterwards.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_flag` - [`olang_syntax::ast::RecFlag`].
/// * `bindings` - [`olang_syntax::ast::LetBinding`] slice.
/// * `body` - Scoped body [`ExprId`].
///
/// # Returns
/// Evaluated body [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub(super) fn lower_scoped_let_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_flag: olang_syntax::ast::RecFlag,
    bindings: &[olang_syntax::ast::LetBinding],
    body: ExprId,
) -> OlangResult<SsaVal> {
    let saved = ctx.val_env.clone();
    let saved_m = ctx.mod_env.clone();
    let saved_p = ctx.fn_params.clone();
    let saved_z = ctx.zero_cap_fns.clone();
    let _ = lower_let_group(ctx, fb, rec_flag, bindings)?;
    let out = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved;
    ctx.mod_env = saved_m;
    ctx.fn_params = saved_p;
    ctx.zero_cap_fns = saved_z;
    Ok(out)
}

/// Lowers OCaml 5.4 `[%atomic.loc base.field]` into `hloml.atomic_field_loc`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `base` - Record [`ExprId`].
/// * `field` - Field [`LowerIdent`].
///
/// # Returns
/// `!hloml.atomic_loc` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_atomic_loc_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    base: ExprId,
    field: &LowerIdent,
) -> OlangResult<SsaVal> {
    let rec_val = lower_expr(ctx, fb, base)?;
    let slot = ctx
        .resolve_field_for_expr(base, field.as_str())
        .map_or(0, |f| f.slot_index);
    let idx = fb.hloml().const_int(slot);
    Ok(fb.hloml().atomic_field_loc(rec_val, idx))
}

/// Lowers uninterpreted `[%name payload]` extension nodes via `hloml.external_call`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Extension identifier.
/// * `payload` - [`AttrPayload`].
/// * `expected_ty` - Expected [`MlirType`].
///
/// # Returns
/// External call [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on payload lowering failure.
pub(super) fn lower_extension_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    payload: &AttrPayload,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut ext_args = Vec::new();
    if let AttrPayload::Expr(eid) = payload {
        ext_args.push(lower_expr(ctx, fb, *eid)?);
    }
    Ok(fb.hloml().external_call(
        &format!("olang_ext_{}", sanitize_symbol(name)),
        AttrFlag::Disabled,
        &ext_args,
        expected_ty,
    ))
}

/// Resolves a binding operator (`let*`, `and+`) from `ctx.val_env` or synthesizes a primitive closure.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `op_name` - Operator identifier.
/// * `cl_ty` - Closure [`MlirType`].
///
/// # Returns
/// Operator closure [`SsaVal`].
pub(super) fn resolve_letop_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    op_name: &str,
    cl_ty: MlirType,
) -> SsaVal {
    if let Some(&v) = ctx.val_env.get(op_name) {
        return v;
    }
    synthesize_builtin_value(ctx, fb, op_name, cl_ty)
}

/// Lowers `let*` / `and+` binding operator expressions by desugaring into operator applications.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `let_op` - Leading operator name (`"let*"`).
/// * `first` - First [`olang_syntax::ast::LetOpBinding`].
/// * `ands` - Additional `(and_op, LetOpBinding)` pairs.
/// * `body` - Continuation [`ExprId`].
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Lowered [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_let_op_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    let_op: &str,
    first: &olang_syntax::ast::LetOpBinding,
    ands: &[(String, olang_syntax::ast::LetOpBinding)],
    body: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let mut acc = lower_expr(ctx, fb, first.expr)?;
    let mut pats = vec![first.pat];
    let cl_ty = MlirType::Hloml(HlomlType::Closure);
    for (and_op, clause) in ands {
        let rhs = lower_expr(ctx, fb, clause.expr)?;
        let prod_fn = resolve_letop_closure(ctx, fb, and_op, cl_ty);
        acc = fb
            .hloml()
            .apply(prod_fn, &[acc, rhs], MlirType::Hloml(HlomlType::Tuple));
        pats.push(clause.pat);
    }
    let mut bound = BTreeSet::new();
    for &p in &pats {
        collect_pattern_vars(ctx.ast, p, &mut bound)?;
    }
    let free_names = collect_free_vars_expr(ctx.ast, body, &bound)?;
    let mut cap_names = Vec::new();
    let mut cap_vals = Vec::new();
    for name in free_names {
        if let Some(&v) = ctx.val_env.get(&name)
            && ctx
                .zero_cap_fns
                .get(&name)
                .is_none_or(|z| z.defining_ssa_id != Some(v.id))
        {
            cap_names.push(name);
            cap_vals.push(v);
        }
    }
    let saved = ctx.val_env.clone();
    let saved_m = ctx.mod_env.clone();
    let saved_z = ctx.zero_cap_fns.clone();
    let cont_sym = ctx.fresh_symbol("letop_k");
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = cap_vals.iter().map(|v| v.ty).collect();
    arg_tys.push(v_ty);
    let mut kfb = FunctionBuilder::new(&cont_sym, SymbolVisibility::Private, &arg_tys, &[res_ty]);
    ctx.val_env.clear();
    ctx.mod_env.clear();
    for (cname, &cv) in cap_names.iter().zip(kfb.entry_args().iter()) {
        ctx.val_env.insert(cname.clone(), cv);
    }
    let mut sub_z = BTreeMap::new();
    for (zk, zv) in &saved_z {
        if !ctx.val_env.contains_key(zk) {
            let mut updated = zv.clone();
            updated.defining_ssa_id = None;
            sub_z.insert(zk.clone(), updated);
        }
    }
    ctx.zero_cap_fns = sub_z;
    let param_val = kfb
        .entry_args()
        .last()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: v_ty });
    let span = ctx.ast.get(body)?.span;
    bind_letop_pats(ctx, &mut kfb, &pats, param_val, span)?;
    let body_out = lower_expr(ctx, &mut kfb, body)?;
    let coerced = kfb.hloml().coerce_to(body_out, res_ty);
    kfb.func_return(&[coerced]);
    ctx.module_builder.add_function(kfb.finish());
    ctx.val_env = saved;
    ctx.mod_env = saved_m;
    ctx.zero_cap_fns = saved_z;

    let k_cl = fb.hloml().make_closure(&cont_sym, 1, &cap_vals);
    let op_cl = resolve_letop_closure(ctx, fb, let_op, cl_ty);
    Ok(fb.hloml().apply(op_cl, &[acc, k_cl], res_ty))
}

/// Destructures single or `and*`-nested tuple patterns inside a `let*` continuation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Continuation [`FunctionBuilder`].
/// * `pats` - Ordered [`PatId`]s from `let*` and `and*`.
/// * `val` - Argument [`SsaVal`].
/// * `span` - Source [`SourceSpan`] for refutable fallback.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn bind_letop_pats(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    pats: &[PatId],
    val: SsaVal,
    span: SourceSpan,
) -> OlangResult<()> {
    let mut cur = val;
    for (idx, &pat_id) in pats.iter().enumerate().rev() {
        if idx == 0 {
            bind_irrefutable_pattern(ctx, fb, pat_id, cur, span)?;
        } else {
            let tup = fb.hloml().coerce_to(cur, MlirType::Hloml(HlomlType::Tuple));
            let c0 = fb.hloml().const_int(0);
            let c1 = fb.hloml().const_int(1);
            let rhs = fb
                .hloml()
                .project_field(tup, c1, MlirType::Hloml(HlomlType::Val));
            bind_irrefutable_pattern(ctx, fb, pat_id, rhs, span)?;
            cur = fb
                .hloml()
                .project_field(tup, c0, MlirType::Hloml(HlomlType::Val));
        }
    }
    Ok(())
}

/// Lowers `if cond then then_br [else else_br]` into CFG blocks joined at `join_blk`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` [`ExprId`].
/// * `else_br` - Optional `else` [`ExprId`].
/// * `res_ty` - Joined [`MlirType`].
///
/// # Returns
/// Joined result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_if_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let cond_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(cond_val);
    let (t_blk, _) = fb.create_block(&[]);
    let (f_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(pred_i1, t_blk, &[], f_blk, &[]);

    fb.switch_to_block(t_blk)?;
    let t_raw = lower_expr(ctx, fb, then_br)?;
    let t_val = fb.hloml().coerce_to(t_raw, res_ty);
    fb.cf_br(join_blk, &[t_val]);

    fb.switch_to_block(f_blk)?;
    let f_raw = match else_br {
        Some(eid) => lower_expr(ctx, fb, eid)?,
        None => fb.hloml().const_unit(),
    };
    let f_val = fb.hloml().coerce_to(f_raw, res_ty);
    fb.cf_br(join_blk, &[f_val]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(t_val))
}

/// Lowers `while cond do body done` into CFG header, body, and exit blocks.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Condition [`ExprId`].
/// * `body` - Body [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_while_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    body: ExprId,
) -> OlangResult<SsaVal> {
    let (hdr_blk, _) = fb.create_block(&[]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    fb.cf_br(hdr_blk, &[]);
    fb.switch_to_block(hdr_blk)?;
    let c_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(c_val);
    fb.cf_cond_br(pred_i1, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    let _ = lower_expr(ctx, fb, body)?;
    fb.cf_br(hdr_blk, &[]);

    fb.switch_to_block(exit_blk)?;
    Ok(fb.hloml().const_unit())
}

/// Lowers `for var = start to|downto finish do body done` into a CFG loop over `!hloml.int`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `var` - Optional loop index [`LowerIdent`].
/// * `start` - Start bound [`ExprId`].
/// * `dir` - [`DirectionFlag`] (`Upto` vs `Downto`).
/// * `finish` - Inclusive end bound [`ExprId`].
/// * `body` - Loop body [`ExprId`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_for_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    var: Option<&LowerIdent>,
    start: ExprId,
    dir: DirectionFlag,
    finish: ExprId,
    body: ExprId,
) -> OlangResult<SsaVal> {
    let int_ty = MlirType::Hloml(HlomlType::Int);
    let s_raw = lower_expr(ctx, fb, start)?;
    let e_raw = lower_expr(ctx, fb, finish)?;
    let s_val = fb.hloml().coerce_to(s_raw, int_ty);
    let e_val = fb.hloml().coerce_to(e_raw, int_ty);

    let (hdr_blk, hdr_args) = fb.create_block(&[int_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    fb.cf_br(hdr_blk, &[s_val]);
    fb.switch_to_block(hdr_blk)?;
    let cur = hdr_args.first().copied().unwrap_or(s_val);
    let (cmp_pred, step_op) = match dir {
        DirectionFlag::Upto => (HlomlCmpPred::Le, HlomlIntBinOp::Add),
        DirectionFlag::Downto => (HlomlCmpPred::Ge, HlomlIntBinOp::Sub),
    };
    let in_bounds = fb.hloml().cmp(cmp_pred, cur, e_val);
    let pred_i1 = fb.hloml().bool_to_i1(in_bounds);
    fb.cf_cond_br(pred_i1, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    let saved = ctx.val_env.clone();
    if let Some(vname) = var {
        ctx.val_env.insert(vname.as_str().to_owned(), cur);
    }
    let _ = lower_expr(ctx, fb, body)?;
    ctx.val_env = saved;
    let one = fb.hloml().const_int(1);
    let next_val = fb.hloml().int_binop(step_op, cur, one);
    fb.cf_br(hdr_blk, &[next_val]);

    fb.switch_to_block(exit_blk)?;
    Ok(fb.hloml().const_unit())
}

/// Lowers `assert cond` into a CFG branch raising `Assert_failure (file, line, col)` when `cond` is `false`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `cond` - Asserted boolean [`ExprId`].
/// * `span` - Source [`SourceSpan`].
///
/// # Returns
/// `!hloml.unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(super) fn lower_assert_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    cond: ExprId,
    span: SourceSpan,
) -> OlangResult<SsaVal> {
    let c_val = lower_expr(ctx, fb, cond)?;
    let pred_i1 = fb.hloml().bool_to_i1(c_val);
    let (ok_blk, _) = fb.create_block(&[]);
    let (fail_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(pred_i1, ok_blk, &[], fail_blk, &[]);

    fb.switch_to_block(fail_blk)?;
    let loc = ctx.typed.source_map.resolve_offset(span.start());
    let fs = fb.hloml().const_string(&loc.file.display().to_string());
    let li = fb
        .hloml()
        .const_int(i64::try_from(loc.line.get()).unwrap_or(1));
    let ci = fb
        .hloml()
        .const_int(i64::try_from(loc.column.get()).unwrap_or(1));
    let exn = fb.hloml().make_exn("Assert_failure", &[fs, li, ci]);
    let _ = fb.hloml().raise(exn, MlirType::Hloml(HlomlType::Unit));
    fb.cf_br(ok_blk, &[]);

    fb.switch_to_block(ok_blk)?;
    Ok(fb.hloml().const_unit())
}
