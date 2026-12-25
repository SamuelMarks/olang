// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Qualified stdlib intrinsics, flat floatarray storage ops, and inline Array.init/fold_left loops.

use crate::expr_lower::{lower_expr, parse_ocaml_int_lit};
use crate::{LowerCtx, value_name_str};
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlIntBinOp;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_sema::types::PrimTy;
use olang_sema::types::Ty;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::ParamLabel;
use olang_syntax::lexer::IntSuffix;
use olang_types::compiler::ArrayStorageKind;
use olang_types::compiler::BoundsCheckMode;
use olang_types::compiler::ExprId;
use olang_types::compiler::ScalarEqHint;
use olang_types::ocaml_abi::OcamlInt63;

/// Handler-wrapping `Effect` intrinsic requiring [`crate::intrinsics_scalar::wrap_option_effc_closure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HandlerIntrinsic {
    /// `Effect.Deep.match_with f x h`
    DeepMatch,
    /// `Effect.Deep.try_with f x h`
    DeepTry,
    /// `Effect.Shallow.continue_with k v h`
    ShallowContinue,
}

/// Direct `hloml` intrinsic operation lowered without handler-record projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SimpleIntrinsic {
    /// `Effect.perform eff`
    EffectPerform,
    /// `Effect.Deep.continue k v`
    EffectDeepContinue,
    /// `Effect.Deep.discontinue k exn`
    EffectDeepDiscontinue,
    /// `Effect.Shallow.fiber f`
    EffectShallowFiber,
    /// `Domain.spawn f`
    DomainSpawn,
    /// `Domain.join d`
    DomainJoin,
    /// `Domain.DLS.get k`
    DomainDlsGet,
    /// `Domain.DLS.set k v`
    DomainDlsSet,
    /// `Atomic.make v`
    AtomicMake,
    /// `Atomic.get a`
    AtomicGet,
    /// `Atomic.set a v`
    AtomicSet,
    /// `Atomic.exchange a v`
    AtomicExchange,
    /// `Atomic.compare_and_set a exp des`
    AtomicCas,
    /// `Atomic.fetch_and_add a d`
    AtomicFetchAdd,
    /// `Atomic.Loc.get loc`
    AtomicLocGet,
    /// `Atomic.Loc.set loc v`
    AtomicLocSet,
    /// `Atomic.Loc.exchange loc v`
    AtomicLocExchange,
    /// `Atomic.Loc.compare_and_set loc exp des`
    AtomicLocCas,
    /// `Atomic.Loc.fetch_and_add loc d`
    AtomicLocFaa,
    /// `Lazy.force lz`
    LazyForce,
    /// `Lazy.from_fun f`
    LazyFromFun,
    /// `Lazy.from_val v`
    LazyFromVal,
    /// `Lazy.is_val lz`
    LazyIsVal,
    /// `Oo.id obj`
    OoId,
    /// `Oo.copy obj`
    OoCopy,
}

/// Strongly typed module-qualified `hloml` intrinsic operation recognized by [`classify_qualified_intrinsic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QualifiedIntrinsic {
    /// Handler-wrapping `Effect.Deep.match_with` or `Effect.Shallow.continue_with`.
    Handler(HandlerIntrinsic),
    /// Direct `hloml` operation.
    Simple(SimpleIntrinsic),
}

/// Classifies `(prefix, name, arity)` into a [`QualifiedIntrinsic`] before lowering call arguments.
///
/// # Arguments
/// * `prefix` - Dotted module prefix.
/// * `name` - Function name.
/// * `arity` - Call argument count.
///
/// # Returns
/// `Some(QualifiedIntrinsic)` when `(prefix, name, arity)` maps to a direct `hloml` op.
pub(super) fn classify_qualified_intrinsic(
    prefix: &str,
    name: &str,
    arity: usize,
) -> Option<QualifiedIntrinsic> {
    match (prefix, name, arity) {
        ("Effect.Deep", "match_with", 3) => {
            Some(QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepMatch))
        }
        ("Effect.Deep", "try_with", 3) => {
            Some(QualifiedIntrinsic::Handler(HandlerIntrinsic::DeepTry))
        }
        ("Effect.Shallow", "continue_with", 3) => Some(QualifiedIntrinsic::Handler(
            HandlerIntrinsic::ShallowContinue,
        )),
        ("Effect", "perform", 1) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::EffectPerform))
        }
        ("Effect.Deep", "continue", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectDeepContinue,
        )),
        ("Effect.Deep", "discontinue", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectDeepDiscontinue,
        )),
        ("Effect.Shallow", "fiber", 1) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::EffectShallowFiber,
        )),
        ("Domain", "spawn", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainSpawn)),
        ("Domain", "join", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainJoin)),
        ("Domain.DLS", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainDlsGet)),
        ("Domain.DLS", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::DomainDlsSet)),
        ("Atomic", "make", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicMake)),
        ("Atomic", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicGet)),
        ("Atomic", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicSet)),
        ("Atomic", "exchange", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicExchange))
        }
        ("Atomic", "compare_and_set", 3) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicCas))
        }
        ("Atomic", "fetch_and_add", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicFetchAdd))
        }
        ("Atomic.Loc", "get", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocGet)),
        ("Atomic.Loc", "set", 2) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocSet)),
        ("Atomic.Loc", "exchange", 2) => Some(QualifiedIntrinsic::Simple(
            SimpleIntrinsic::AtomicLocExchange,
        )),
        ("Atomic.Loc", "compare_and_set", 3) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocCas))
        }
        ("Atomic.Loc", "fetch_and_add", 2) => {
            Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::AtomicLocFaa))
        }
        ("Lazy", "force", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyForce)),
        ("Lazy", "from_fun", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyFromFun)),
        ("Lazy", "from_val", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyFromVal)),
        ("Lazy", "is_val", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::LazyIsVal)),
        ("Oo", "id", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::OoId)),
        ("Oo", "copy", 1) => Some(QualifiedIntrinsic::Simple(SimpleIntrinsic::OoCopy)),
        _ => None,
    }
}

/// Emits `hloml.cmp` tagged with `eq_hint = "immediate_scalar"` for immediate scalar `=` / `<>`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pred` - [`HlomlCmpPred`] (`StructEq` or `StructNe`).
/// * `lhs` - Lowered left [`SsaVal`].
/// * `rhs` - Lowered right [`SsaVal`].
///
/// # Returns
/// `!hloml.bool` [`SsaVal`].
pub(super) fn emit_immediate_scalar_cmp(
    fb: &mut FunctionBuilder,
    pred: HlomlCmpPred,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let pair = if lhs.ty == rhs.ty {
        [lhs, rhs]
    } else {
        let l = fb.hloml().coerce_to(lhs, val_ty);
        let r = fb.hloml().coerce_to(rhs, val_ty);
        [l, r]
    };
    fb.emit_op1(
        "hloml.cmp",
        &pair,
        vec![
            (
                String::from("predicate"),
                MlirAttr::Str(pred.as_str().to_owned()),
            ),
            (
                String::from("eq_hint"),
                MlirAttr::Str(ScalarEqHint::ImmediateScalar.as_attr_str().to_owned()),
            ),
        ],
        MlirType::Hloml(HlomlType::Bool),
    )
}

/// Emits a [`SimpleIntrinsic`] over pre-lowered operand [`SsaVal`]s.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `kind` - Resolved [`SimpleIntrinsic`].
/// * `a0` - First operand [`SsaVal`].
/// * `a1` - Second operand [`SsaVal`].
/// * `a2` - Third operand [`SsaVal`].
/// * `res_ty` - Result [`MlirType`].
///
/// # Returns
/// Emitted [`SsaVal`].
pub(super) fn emit_simple_qualified_intrinsic(
    fb: &mut FunctionBuilder,
    kind: SimpleIntrinsic,
    a0: SsaVal,
    a1: SsaVal,
    a2: SsaVal,
    res_ty: MlirType,
) -> SsaVal {
    let mut hb = fb.hloml();
    match kind {
        SimpleIntrinsic::EffectPerform => hb.perform(a0, res_ty),
        SimpleIntrinsic::EffectDeepContinue => hb.continue_deep(a0, a1, res_ty),
        SimpleIntrinsic::EffectDeepDiscontinue => hb.discontinue_deep(a0, a1, res_ty),
        SimpleIntrinsic::EffectShallowFiber => hb.fiber_shallow(a0),
        SimpleIntrinsic::DomainSpawn => hb.domain_spawn(a0),
        SimpleIntrinsic::DomainJoin => hb.domain_join(a0, res_ty),
        SimpleIntrinsic::DomainDlsGet => hb.dls_get(a0, res_ty),
        SimpleIntrinsic::DomainDlsSet => hb.dls_set(a0, a1),
        SimpleIntrinsic::AtomicMake => hb.atomic_make(a0),
        SimpleIntrinsic::AtomicGet => hb.atomic_get(a0, res_ty),
        SimpleIntrinsic::AtomicSet => hb.atomic_set(a0, a1),
        SimpleIntrinsic::AtomicExchange => hb.atomic_exchange(a0, a1, res_ty),
        SimpleIntrinsic::AtomicCas => hb.atomic_cas(a0, a1, a2),
        SimpleIntrinsic::AtomicFetchAdd => hb.atomic_fetch_add(a0, a1),
        SimpleIntrinsic::AtomicLocGet => hb.atomic_loc_get(a0, res_ty),
        SimpleIntrinsic::AtomicLocSet => hb.atomic_loc_set(a0, a1),
        SimpleIntrinsic::AtomicLocExchange => hb.atomic_loc_exchange(a0, a1, res_ty),
        SimpleIntrinsic::AtomicLocCas => hb.atomic_loc_cas(a0, a1, a2),
        SimpleIntrinsic::AtomicLocFaa => hb.atomic_loc_faa(a0, a1),
        SimpleIntrinsic::LazyForce => hb.force_lazy(a0, res_ty),
        SimpleIntrinsic::LazyFromFun => hb.make_lazy(a0),
        SimpleIntrinsic::LazyFromVal => {
            hb.external_call("caml_lazy_from_val", AttrFlag::Disabled, &[a0], res_ty)
        }
        SimpleIntrinsic::LazyIsVal => {
            hb.external_call("caml_lazy_is_val", AttrFlag::Enabled, &[a0], res_ty)
        }
        SimpleIntrinsic::OoId => {
            let one = hb.const_int(1);
            hb.project_field(a0, one, res_ty)
        }
        SimpleIntrinsic::OoCopy => hb.clone_object(a0),
    }
}

/// Lowers `Float.Array.{get,unsafe_get,set,unsafe_set,length,make}` directly to `hloml.float_array_*`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - Qualified function name inside `Float.Array`.
/// * `args` - Positional [`CallArg`] slice.
///
/// # Returns
/// `Ok(Some(SsaVal))` when matched, or `Ok(None)` otherwise.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub(super) fn try_lower_float_array_module_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    args: &[CallArg],
) -> OlangResult<Option<SsaVal>> {
    match (name, args) {
        ("get" | "unsafe_get", [arr_arg, idx_arg]) => {
            let mode = if name == "unsafe_get" {
                BoundsCheckMode::ExplicitUnsafe
            } else {
                BoundsCheckMode::Checked
            };
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            Ok(Some(fb.hloml().float_array_get(arr_v, idx_v, mode)))
        }
        ("set" | "unsafe_set", [arr_arg, idx_arg, val_arg]) => {
            let mode = if name == "unsafe_set" {
                BoundsCheckMode::ExplicitUnsafe
            } else {
                BoundsCheckMode::Checked
            };
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            Ok(Some(fb.hloml().float_array_set(arr_v, idx_v, val_v, mode)))
        }
        ("length", [arr_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            Ok(Some(fb.hloml().float_array_len(arr_v)))
        }
        ("make", [len_arg, init_arg]) => {
            let len_v = lower_expr(ctx, fb, len_arg.expr)?;
            let init_v = lower_expr(ctx, fb, init_arg.expr)?;
            Ok(Some(fb.hloml().float_array_alloc(len_v, init_v)))
        }
        _ => Ok(None),
    }
}

/// Element-representation classification for [`ArrayStorageKind::GenericValue`] arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GenericArrayElemKind {
    /// Element type is statically non-`float` (never backed by a `Double_array_tag` block).
    GuaranteedNonFloat,
    /// Element type is polymorphic or may erase to `float` at runtime (`Double_array_tag` possible).
    MaybeFloat,
}

/// Classifies whether a [`ArrayStorageKind::GenericValue`] receiver expression is statically guaranteed
/// not to carry `Double_array_tag` (`254`) at runtime.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `arr_expr` - Receiver array [`ExprId`].
///
/// # Returns
/// [`GenericArrayElemKind::GuaranteedNonFloat`] for concrete non-`float` / boxed-nominal element types;
/// [`GenericArrayElemKind::MaybeFloat`] for polymorphic or `[@@unboxed]` element types.
pub(super) fn classify_generic_array_elem(
    ctx: &LowerCtx<'_>,
    arr_expr: ExprId,
) -> GenericArrayElemKind {
    let Some(&arr_ty) = ctx.typed.expr_types.get(&arr_expr) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    let arena = &ctx.typed.arena;
    let Ok(Ty::Constr { stamp, args, .. }) = arena.get(arena.peel_aliases_and_links(arr_ty)) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    let Some(&elem_ty) = args.first().filter(|_| *stamp == builtin_stamps::ARRAY) else {
        return GenericArrayElemKind::MaybeFloat;
    };
    match arena.get(arena.peel_aliases_and_links(elem_ty)) {
        Ok(
            Ty::Prim(
                PrimTy::Int
                | PrimTy::Bool
                | PrimTy::Char
                | PrimTy::String
                | PrimTy::Bytes
                | PrimTy::Unit
                | PrimTy::Int32
                | PrimTy::Int64
                | PrimTy::Nativeint
                | PrimTy::Exn,
            )
            | Ty::Arrow { .. }
            | Ty::Tuple(_)
            | Ty::Object(_)
            | Ty::PolyVariant(_)
            | Ty::Package { .. },
        ) => GenericArrayElemKind::GuaranteedNonFloat,
        Ok(Ty::Constr { stamp: c_stamp, .. })
            if arena
                .get_type_decl(*c_stamp)
                .is_some_and(|d| d.unboxed == UnboxedFlag::Boxed) =>
        {
            GenericArrayElemKind::GuaranteedNonFloat
        }
        _ => GenericArrayElemKind::MaybeFloat,
    }
}

/// Lowers `Array`, `Float.Array`, and `Iarray` intrinsics, specializing `UniformFloat64` receivers/results
/// directly to `hloml.float_array_{alloc,get,set,len}` while preserving polymorphic `GenericValue` ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `prefix` - Dotted module prefix.
/// * `name` - Qualified function name.
/// * `args` - Call arguments.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if lowered to a specialized or generic array op, or `Ok(None)` to fall through.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub(super) fn try_lower_array_storage_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    prefix: &str,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    if args.iter().any(|a| !matches!(a.label, ParamLabel::Nolabel)) {
        return Ok(None);
    }
    let norm = prefix.strip_prefix("Stdlib.").unwrap_or(prefix);
    if norm == "Float.Array" {
        return try_lower_float_array_module_intrinsic(ctx, fb, name, args);
    }
    if norm == "Array"
        && let Some(elem_out) = try_lower_array_elem_access_intrinsic(ctx, fb, name, args, res_ty)?
    {
        return Ok(Some(elem_out));
    }
    match (norm, name, args) {
        ("Array", "length", [arr_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => fb.hloml().float_array_len(arr_v),
                ArrayStorageKind::GenericValue => fb.hloml().array_len(arr_v),
            };
            Ok(Some(out))
        }
        ("Array", "make", [len_arg, init_arg]) => {
            match ctx.typed.expr_array_storage_kind(call_expr_id) {
                ArrayStorageKind::UniformFloat64 => {
                    let len_v = lower_expr(ctx, fb, len_arg.expr)?;
                    let init_v = lower_expr(ctx, fb, init_arg.expr)?;
                    Ok(Some(fb.hloml().float_array_alloc(len_v, init_v)))
                }
                ArrayStorageKind::GenericValue => Ok(None),
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        ("Array", "init", [len_arg, fn_arg]) if ctx.typed.unit_name != "Array" => {
            try_lower_array_init_inline(ctx, fb, call_expr_id, len_arg.expr, fn_arg.expr, res_ty)
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        ("Array", "fold_left", [fn_arg, init_arg, arr_arg]) if ctx.typed.unit_name != "Array" => {
            let out = lower_array_fold_left_inline(
                ctx,
                fb,
                fn_arg.expr,
                init_arg.expr,
                arr_arg.expr,
                res_ty,
            )?;
            Ok(Some(out))
        }
        ("Iarray", "length", [arr_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            Ok(Some(fb.hloml().array_len(arr_v)))
        }
        ("Iarray", "get", [arr_arg, idx_arg]) => {
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            Ok(Some(fb.hloml().array_get(arr_v, idx_v, res_ty)))
        }
        _ => Ok(None),
    }
}

/// Lowers `Array.{get,unsafe_get,set,unsafe_set}` into specialized float or generic HLOML ops.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `name` - `Array` member name.
/// * `args` - Unlabeled [`CallArg`] slice.
/// * `res_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if matched, else `Ok(None)`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub(super) fn try_lower_array_elem_access_intrinsic(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    name: &str,
    args: &[CallArg],
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    match (name, args) {
        ("get", [arr_arg, idx_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_get(arr_v, idx_v, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_get(arr_v, idx_v, res_ty),
            };
            Ok(Some(out))
        }
        ("unsafe_get", [arr_arg, idx_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let elem_kind = classify_generic_array_elem(ctx, arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let out = match (storage, elem_kind) {
                (ArrayStorageKind::UniformFloat64, _) => {
                    fb.hloml()
                        .float_array_get(arr_v, idx_v, BoundsCheckMode::ExplicitUnsafe)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
                    fb.hloml().project_field(arr_v, idx_v, res_ty)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
                    fb.hloml().array_get(arr_v, idx_v, res_ty)
                }
            };
            Ok(Some(out))
        }
        ("set", [arr_arg, idx_arg, val_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            let out = match storage {
                ArrayStorageKind::UniformFloat64 => {
                    fb.hloml()
                        .float_array_set(arr_v, idx_v, val_v, BoundsCheckMode::Checked)
                }
                ArrayStorageKind::GenericValue => fb.hloml().array_set(arr_v, idx_v, val_v),
            };
            Ok(Some(out))
        }
        ("unsafe_set", [arr_arg, idx_arg, val_arg]) => {
            let storage = ctx.typed.expr_array_storage_kind(arr_arg.expr);
            let elem_kind = classify_generic_array_elem(ctx, arr_arg.expr);
            let arr_v = lower_expr(ctx, fb, arr_arg.expr)?;
            let idx_v = lower_expr(ctx, fb, idx_arg.expr)?;
            let val_v = lower_expr(ctx, fb, val_arg.expr)?;
            let out = match (storage, elem_kind) {
                (ArrayStorageKind::UniformFloat64, _) => {
                    fb.hloml()
                        .float_array_set(arr_v, idx_v, val_v, BoundsCheckMode::ExplicitUnsafe)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
                    fb.hloml().mutate_field(arr_v, idx_v, val_v)
                }
                (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
                    fb.hloml().array_set(arr_v, idx_v, val_v)
                }
            };
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

/// Checks whether `expr_id` denotes a compile-time positive 63-bit integer constant (`> 0`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `expr_id` - Candidate length [`ExprId`].
///
/// # Returns
/// `Ok(true)` if `expr_id` is a literal or immutable `let`-bound `Int63` constant `> 0`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handle lookup.
pub(super) fn is_known_positive_int63_expr(
    ctx: &LowerCtx<'_>,
    expr_id: ExprId,
) -> OlangResult<bool> {
    let kind = &ctx.ast.get(expr_id)?.kind;
    let const_opt = if let Expr::Constant(c) = kind {
        Some(c)
    } else if let Expr::Ident(qual) = kind
        && qual.module_path.is_none()
    {
        ctx.const_bindings
            .get(&value_name_str(&qual.name))
            .map(|(c, _)| c)
    } else {
        None
    };
    let is_pos = matches!(
        const_opt,
        Some(Constant::Int(text, IntSuffix::Int63))
            if OcamlInt63::from_wrapping_i64(parse_ocaml_int_lit(text)).raw() > 0
    );
    Ok(is_pos)
}

/// Lowers `Array.init len f` inline for `UniformFloat64` and `GuaranteedNonFloat` result arrays.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Array.init` [`ExprId`].
/// * `len_expr` - Length argument [`ExprId`].
/// * `fn_expr` - Element generator [`ExprId`].
/// * `res_ty` - Expected array result [`MlirType`].
///
/// # Returns
/// `Ok(Some(arr))` when specialized inline, or `Ok(None)` for polymorphic `'a array`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub fn try_lower_array_init_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    len_expr: ExprId,
    fn_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let storage = ctx.typed.expr_array_storage_kind(call_expr_id);
    let elem_kind = classify_generic_array_elem(ctx, call_expr_id);
    if matches!(
        (storage, elem_kind),
        (
            ArrayStorageKind::GenericValue,
            GenericArrayElemKind::MaybeFloat
        )
    ) {
        return Ok(None);
    }
    let known_positive = is_known_positive_int63_expr(ctx, len_expr)?;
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
    if known_positive {
        let (start_idx, init_arr) =
            emit_positive_array_init_alloc(fb, storage, len_v, fn_cl, res_ty);
        let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int)]);
        let (body_blk, _) = fb.create_block(&[]);
        let (done_blk, _) = fb.create_block(&[]);
        fb.cf_br(hdr_blk, &[start_idx]);

        let _ = fb.switch_to_block(hdr_blk);
        let idx_phi = hdr_args.first().copied().unwrap_or(c0);
        let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
        let cont_i1 = fb.hloml().bool_to_i1(cont_b);
        fb.cf_cond_br(cont_i1, body_blk, &[], done_blk, &[]);

        let _ = fb.switch_to_block(body_blk);
        emit_array_init_body_step(fb, storage, init_arr, idx_phi, fn_cl);
        let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
        fb.cf_br(hdr_blk, &[next_idx]);

        let _ = fb.switch_to_block(done_blk);
        return Ok(Some(init_arr));
    }

    let is_neg = fb.hloml().cmp(HlomlCmpPred::Lt, len_v, c0);
    let neg_i1 = fb.hloml().bool_to_i1(is_neg);

    let (err_blk, _) = fb.create_block(&[]);
    let (non_neg_blk, _) = fb.create_block(&[]);
    let (empty_blk, _) = fb.create_block(&[]);
    let (pos_blk, _) = fb.create_block(&[]);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[res_ty]);

    fb.cf_cond_br(neg_i1, err_blk, &[], non_neg_blk, &[]);

    let _ = fb.switch_to_block(err_blk);
    let msg = fb.hloml().const_string("Array.init");
    let exn = fb.hloml().make_exn("Invalid_argument", &[msg]);
    let raised = fb.hloml().raise(exn, res_ty);
    fb.cf_br(join_blk, &[raised]);

    let _ = fb.switch_to_block(non_neg_blk);
    let is_zero = fb.hloml().cmp(HlomlCmpPred::StructEq, len_v, c0);
    let zero_i1 = fb.hloml().bool_to_i1(is_zero);
    fb.cf_cond_br(zero_i1, empty_blk, &[], pos_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let raw_empty = fb.hloml().construct_array(&[]);
    let empty_arr = fb.hloml().coerce_to(raw_empty, res_ty);
    fb.cf_br(join_blk, &[empty_arr]);

    let _ = fb.switch_to_block(pos_blk);
    let (start_idx, init_arr) = emit_positive_array_init_alloc(fb, storage, len_v, fn_cl, res_ty);
    fb.cf_br(hdr_blk, &[start_idx, init_arr]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c0);
    let arr_phi = hdr_args.get(1).copied().unwrap_or(init_arr);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], join_blk, &[arr_phi]);

    let _ = fb.switch_to_block(body_blk);
    emit_array_init_body_step(fb, storage, arr_phi, idx_phi, fn_cl);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, arr_phi]);

    let _ = fb.switch_to_block(join_blk);
    Ok(Some(join_args.first().copied().unwrap_or(init_arr)))
}

/// Allocates the backing array (`len > 0`) for [`try_lower_array_init_inline`] and returns `(start_idx, arr)`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `storage` - [`ArrayStorageKind`] of the target array.
/// * `len_v` - Positive `!hloml.int` length.
/// * `fn_cl` - Element generator closure.
/// * `res_ty` - Expected array result [`MlirType`].
///
/// # Returns
/// Pair `(first_loop_index, allocated_array)`.
pub(super) fn emit_positive_array_init_alloc(
    fb: &mut FunctionBuilder,
    storage: ArrayStorageKind,
    len_v: SsaVal,
    fn_cl: SsaVal,
    res_ty: MlirType,
) -> (SsaVal, SsaVal) {
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    match storage {
        ArrayStorageKind::UniformFloat64 => {
            let zf = fb.hloml().const_float(0.0);
            let fa = fb.hloml().float_array_alloc(len_v, zf);
            (c0, fb.hloml().coerce_to(fa, res_ty))
        }
        ArrayStorageKind::GenericValue => {
            let c0_val = fb.hloml().coerce_to(c0, MlirType::Hloml(HlomlType::Val));
            let first = fb
                .hloml()
                .apply(fn_cl, &[c0_val], MlirType::Hloml(HlomlType::Val));
            let len_val = fb.hloml().coerce_to(len_v, MlirType::Hloml(HlomlType::Val));
            let arr = fb.hloml().external_call(
                "caml_make_vect",
                AttrFlag::Disabled,
                &[len_val, first],
                res_ty,
            );
            (c1, arr)
        }
    }
}

/// Emits one `arr.(idx) <- f idx` body iteration for [`try_lower_array_init_inline`].
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `storage` - [`ArrayStorageKind`] of `arr_v`.
/// * `arr_v` - Target array [`SsaVal`].
/// * `idx_phi` - Current `!hloml.int` index.
/// * `fn_cl` - Element generator closure.
pub(super) fn emit_array_init_body_step(
    fb: &mut FunctionBuilder,
    storage: ArrayStorageKind,
    arr_v: SsaVal,
    idx_phi: SsaVal,
    fn_cl: SsaVal,
) {
    let idx_boxed = fb
        .hloml()
        .coerce_to(idx_phi, MlirType::Hloml(HlomlType::Val));
    match storage {
        ArrayStorageKind::UniformFloat64 => {
            let elem_f = fb
                .hloml()
                .apply(fn_cl, &[idx_boxed], MlirType::Hloml(HlomlType::Float));
            let _ =
                fb.hloml()
                    .float_array_set(arr_v, idx_phi, elem_f, BoundsCheckMode::ExplicitUnsafe);
        }
        ArrayStorageKind::GenericValue => {
            let elem_v = fb
                .hloml()
                .apply(fn_cl, &[idx_boxed], MlirType::Hloml(HlomlType::Val));
            let _ = fb.hloml().mutate_field(arr_v, idx_phi, elem_v);
        }
    }
}

/// Lowers `Array.fold_left f init arr` inline across `UniformFloat64` and `GenericValue` arrays.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_expr` - Step function [`ExprId`].
/// * `init_expr` - Initial accumulator [`ExprId`].
/// * `arr_expr` - Array [`ExprId`].
/// * `res_ty` - Expected accumulator result [`MlirType`].
///
/// # Returns
/// Final folded accumulator [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub fn lower_array_fold_left_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_expr: ExprId,
    init_expr: ExprId,
    arr_expr: ExprId,
    res_ty: MlirType,
) -> OlangResult<SsaVal> {
    let storage = ctx.typed.expr_array_storage_kind(arr_expr);
    let elem_kind = classify_generic_array_elem(ctx, arr_expr);
    let fn_raw = lower_expr(ctx, fb, fn_expr)?;
    let fn_cl = fb
        .hloml()
        .coerce_to(fn_raw, MlirType::Hloml(HlomlType::Closure));
    let init_raw = lower_expr(ctx, fb, init_expr)?;
    let init_v = fb.hloml().coerce_to(init_raw, res_ty);
    let arr_v = lower_expr(ctx, fb, arr_expr)?;

    let len_v = match storage {
        ArrayStorageKind::UniformFloat64 => fb.hloml().float_array_len(arr_v),
        ArrayStorageKind::GenericValue => fb.hloml().array_len(arr_v),
    };
    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let (hdr_blk, hdr_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int), res_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, exit_args) = fb.create_block(&[res_ty]);

    fb.cf_br(hdr_blk, &[c0, init_v]);

    let _ = fb.switch_to_block(hdr_blk);
    let idx_phi = hdr_args.first().copied().unwrap_or(c0);
    let acc_phi = hdr_args.get(1).copied().unwrap_or(init_v);
    let cont_b = fb.hloml().cmp(HlomlCmpPred::Lt, idx_phi, len_v);
    let cont_i1 = fb.hloml().bool_to_i1(cont_b);
    fb.cf_cond_br(cont_i1, body_blk, &[], exit_blk, &[acc_phi]);

    let _ = fb.switch_to_block(body_blk);
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let elem_raw = match (storage, elem_kind) {
        (ArrayStorageKind::UniformFloat64, _) => {
            fb.hloml()
                .float_array_get(arr_v, idx_phi, BoundsCheckMode::ExplicitUnsafe)
        }
        (ArrayStorageKind::GenericValue, GenericArrayElemKind::GuaranteedNonFloat) => {
            fb.hloml().project_field(arr_v, idx_phi, val_ty)
        }
        (ArrayStorageKind::GenericValue, GenericArrayElemKind::MaybeFloat) => {
            fb.hloml().array_get(arr_v, idx_phi, val_ty)
        }
    };
    let acc_boxed = fb.hloml().coerce_to(acc_phi, val_ty);
    let elem_boxed = fb.hloml().coerce_to(elem_raw, val_ty);
    let next_acc = fb.hloml().apply(fn_cl, &[acc_boxed, elem_boxed], res_ty);
    let next_idx = fb.hloml().int_binop(HlomlIntBinOp::Add, idx_phi, c1);
    fb.cf_br(hdr_blk, &[next_idx, next_acc]);

    let _ = fb.switch_to_block(exit_blk);
    Ok(exit_args.first().copied().unwrap_or(init_v))
}

/// Lowers `Queue.add x q` (`Queue.push x q`) inline using the 1-block `Cons { content; next }` representation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `val_expr` - Enqueued element [`ExprId`].
/// * `q_expr` - Target queue [`ExprId`].
///
/// # Returns
/// `Val_unit` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression or CFG block lowering failure.
pub(super) fn lower_queue_add_inline(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    val_expr: ExprId,
    q_expr: ExprId,
) -> OlangResult<SsaVal> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let x_raw = lower_expr(ctx, fb, val_expr)?;
    let x_v = fb.hloml().coerce_to(x_raw, val_ty);
    let q_v = lower_expr(ctx, fb, q_expr)?;

    let c0 = fb.hloml().const_int(0);
    let c1 = fb.hloml().const_int(1);
    let c2 = fb.hloml().const_int(2);
    let nil_v = fb.hloml().coerce_to(c0, val_ty);
    let cell_adt = fb.hloml().construct_adt(c0, &[x_v, nil_v]);
    let cell_v = fb.hloml().coerce_to(cell_adt, val_ty);

    let last_v = fb.hloml().project_field(q_v, c2, val_ty);
    let is_empty = fb.hloml().cmp(HlomlCmpPred::PhysEq, last_v, nil_v);
    let empty_i1 = fb.hloml().bool_to_i1(is_empty);

    let (empty_blk, _) = fb.create_block(&[]);
    let (non_empty_blk, _) = fb.create_block(&[]);
    let (join_blk, _) = fb.create_block(&[]);
    fb.cf_cond_br(empty_i1, empty_blk, &[], non_empty_blk, &[]);

    let _ = fb.switch_to_block(empty_blk);
    let _ = fb.hloml().mutate_field(q_v, c0, c1);
    let _ = fb.hloml().mutate_field(q_v, c1, cell_v);
    let _ = fb.hloml().mutate_field(q_v, c2, cell_v);
    fb.cf_br(join_blk, &[]);

    let _ = fb.switch_to_block(non_empty_blk);
    let old_len = fb
        .hloml()
        .project_field(q_v, c0, MlirType::Hloml(HlomlType::Int));
    let new_len = fb.hloml().int_binop(HlomlIntBinOp::Add, old_len, c1);
    let _ = fb.hloml().mutate_field(q_v, c0, new_len);
    let _ = fb.hloml().mutate_field(last_v, c1, cell_v);
    let _ = fb.hloml().mutate_field(q_v, c2, cell_v);
    fb.cf_br(join_blk, &[]);

    let _ = fb.switch_to_block(join_blk);
    Ok(fb.hloml().const_unit())
}
