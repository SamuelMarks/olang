// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Closure conversion, minimal capture analysis, `~lbl`/`?opt` commutation & defaulting, and `let rec`.
//!
//! Lowers OCaml 5.5.2 functions (including **5.5 polymorphic parameter schemes** and **5.5
//! `(module M : S)` dictionary parameters**), labeled/optional defaults, call-site commutation
//! wrappers, `hloml.make_closure` / `hloml.make_rec_closures`, and constructive `let rec` cycles.

/// Minimal lexical capture free-variable scanner across expressions, patterns, modules, and classes.
///
pub mod free_vars;
/// Mutually recursive closure groups, cyclic data backpatching, multi-arity uncurrying, and labeled commutation.
///
pub mod rec_and_apply;

use crate::LowerCtx;
use crate::lower_expr;
use crate::module_object_lower::ActiveObjectSelf;
use crate::module_object_lower::ClassDesc;
use crate::module_object_lower::ModValDesc;
use crate::module_object_lower::bind_unpacked_module_with_slots;
use crate::module_object_lower::extract_mod_type_slot_names;
use crate::ocmx_lower::DirectEntryEligibility;
use crate::ocmx_lower::TopLevelCapExportFn;
use crate::ocmx_lower::ZeroCapFn;
use crate::ocmx_lower::resolve_zero_cap_fn;
use crate::pattern_compile::ScrutineeSpec;
use crate::pattern_compile::bind_irrefutable_pattern;
use crate::pattern_compile::bind_pattern_with_sem_ty;
use crate::pattern_compile::collect_pattern_vars;
use crate::pattern_compile::compile_value_arms;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionInlinePolicy;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecFlag;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::span::ByteOffset;
use olang_types::span::LineNumber;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

pub use self::free_vars::collect_free_vars_expr;
pub(crate) use self::free_vars::{scan_arms_free_vars, scan_expr_free_vars, scan_params_free_vars};
pub use self::rec_and_apply::apply_expression;
use self::rec_and_apply::lower_rec_let_group;
pub(crate) use self::rec_and_apply::{lower_call_args_rtl, match_call_slot};

/// Internal capture key used when lifting closures inside an object `self` context.
const SELF_CAPTURE_KEY: &str = "$self";

/// Descriptor of a single runtime value/module parameter on a compiled OCaml function.
#[derive(Clone, Debug)]
pub struct ClosureParamSpec {
    /// Positional, `~lbl`, or `?opt` label (`Nolabel` for `(module M : S)` dictionary params).
    pub label: ParamLabel,
    /// Whether this `?opt` parameter carries an inner `?(x = default)` expression.
    pub has_default: AttrFlag,
}

/// Snapshot of outer [`LowerCtx`] environments saved while compiling a lifted `func.func`.
pub struct SavedScope {
    /// Saved outer `val_env`.
    vals: BTreeMap<String, SsaVal>,
    /// Saved outer `mod_env`.
    mods: BTreeMap<String, ModValDesc>,
    /// Saved outer `classes`.
    classes: BTreeMap<String, ClassDesc>,
    /// Saved outer `active_self`.
    active_self: Option<ActiveObjectSelf>,
    /// Saved outer `rec_peers`.
    rec_peers: BTreeMap<String, crate::DirectRecPeer>,
    /// Saved outer `zero_cap_fns`.
    zero_cap_fns: BTreeMap<String, ZeroCapFn>,
    /// Saved outer `const_bindings`.
    const_bindings: BTreeMap<String, (olang_syntax::ast::Constant, Option<u32>)>,
    /// Saved outer `dynamic_scope_depth`.
    dynamic_scope_depth: u32,
    /// Saved outer `active_fn_line_spans`.
    active_fn_line_spans: Vec<LineNumber>,
    /// Saved outer `active_tmc`.
    active_tmc: Option<crate::tmc_lower::ActiveTmcContext>,
    /// Ordered `(capture_name, outer_ssa_val)` pairs passed to `make_closure`.
    pub captures: Vec<(String, SsaVal)>,
}

impl SavedScope {
    /// Snapshots `ctx` and selects captured bindings (`None` captures all; `Some` filters by whitelist).
    ///
    /// # Arguments
    /// * `ctx` - Enclosing [`LowerCtx`].
    /// * `allow` - Optional whitelist of free variable names.
    ///
    /// # Returns
    /// Initialized [`SavedScope`] with ordered `captures`.
    #[must_use]
    pub fn capture(ctx: &LowerCtx<'_>, allow: Option<&BTreeSet<String>>) -> Self {
        let mut candidates = ctx.val_env.clone();
        for (mname, mdesc) in &ctx.mod_env {
            candidates.entry(mname.clone()).or_insert(mdesc.ssa);
        }
        for (cname, cdesc) in &ctx.classes {
            candidates.entry(cname.clone()).or_insert(cdesc.ctor_val);
        }
        if let Some(self_ctx) = &ctx.active_self {
            candidates.insert(String::from(SELF_CAPTURE_KEY), self_ctx.self_obj);
        }

        let mut captures = Vec::new();
        for (k, v) in candidates {
            let is_zero_cap = ctx
                .zero_cap_fns
                .get(&k)
                .is_some_and(|z| z.defining_ssa_id == Some(v.id));
            let is_imm_const = ctx
                .const_bindings
                .get(&k)
                .is_some_and(|(_, def_id)| *def_id == Some(v.id));
            let keep = !is_zero_cap
                && !is_imm_const
                && allow.is_none_or(|set| k == SELF_CAPTURE_KEY || set.contains(&k));
            if keep {
                captures.push((k, v));
            }
        }
        Self {
            vals: ctx.val_env.clone(),
            mods: ctx.mod_env.clone(),
            classes: ctx.classes.clone(),
            active_self: ctx.active_self.clone(),
            rec_peers: ctx.rec_peers.clone(),
            zero_cap_fns: ctx.zero_cap_fns.clone(),
            const_bindings: ctx.const_bindings.clone(),
            dynamic_scope_depth: ctx.dynamic_scope_depth,
            active_fn_line_spans: ctx.active_fn_line_spans.clone(),
            active_tmc: ctx.active_tmc.clone(),
            captures,
        }
    }

    /// Returns the outer [`SsaVal`] slice passed as environment operands to `make_closure`.
    ///
    /// # Returns
    /// Ordered outer [`SsaVal`] vector.
    #[must_use]
    pub fn outer_capture_vals(&self) -> Vec<SsaVal> {
        self.captures.iter().map(|(_, v)| *v).collect()
    }

    /// Rebinds `ctx` environments to the leading capture `entry_args` of `sub_fb`.
    ///
    /// # Arguments
    /// * `ctx` - Active [`LowerCtx`].
    /// * `entry_args` - Entry argument [`SsaVal`] slice of `sub_fb`.
    pub fn enter_sub_fn(&self, ctx: &mut LowerCtx<'_>, entry_args: &[SsaVal]) {
        ctx.val_env.clear();
        for ((name, _), &local_v) in self.captures.iter().zip(entry_args.iter()) {
            ctx.val_env.insert(name.clone(), local_v);
        }
        let mut remapped_mods = BTreeMap::new();
        for (mname, mdesc) in &self.mods {
            if let Some(&local_ssa) = ctx.val_env.get(mname) {
                let mut updated = mdesc.clone();
                updated.ssa = local_ssa;
                remapped_mods.insert(mname.clone(), updated);
            }
        }
        ctx.mod_env = remapped_mods;

        let mut remapped_classes = BTreeMap::new();
        for (cname, cdesc) in &self.classes {
            if let Some(&local_cl) = ctx.val_env.get(cname) {
                let mut updated = cdesc.clone();
                updated.ctor_val = local_cl;
                remapped_classes.insert(cname.clone(), updated);
            }
        }
        ctx.classes = remapped_classes;

        ctx.active_self = match (
            &self.active_self,
            ctx.val_env.get(SELF_CAPTURE_KEY).copied(),
        ) {
            (Some(old_self), Some(local_obj)) => Some(ActiveObjectSelf {
                self_obj: local_obj,
                ivar_slots: old_self.ivar_slots.clone(),
                slot_delta: None,
            }),
            (None, _) | (Some(_), None) => None,
        };
        ctx.rec_peers.clear();
        let mut sub_zero_caps = BTreeMap::new();
        for (zname, zdesc) in &self.zero_cap_fns {
            if !ctx.val_env.contains_key(zname) {
                let mut sub_z = zdesc.clone();
                sub_z.defining_ssa_id = None;
                sub_zero_caps.insert(zname.clone(), sub_z);
            }
        }
        ctx.zero_cap_fns = sub_zero_caps;
        let mut sub_consts = BTreeMap::new();
        for (cname, (cval, def_opt)) in &self.const_bindings {
            let active = def_opt.map_or_else(
                || !self.vals.contains_key(cname),
                |def_id| self.vals.get(cname).is_some_and(|v| v.id == def_id),
            );
            if active {
                sub_consts.insert(cname.clone(), (cval.clone(), None));
            }
        }
        ctx.const_bindings = sub_consts;
        ctx.dynamic_scope_depth = self.dynamic_scope_depth.saturating_add(1);
        ctx.active_fn_line_spans.clear();
        ctx.active_tmc = None;
    }

    /// Restores `ctx` environments back to the enclosing function's state.
    ///
    /// # Arguments
    /// * `ctx` - Active [`LowerCtx`].
    pub fn restore(self, ctx: &mut LowerCtx<'_>) {
        ctx.val_env = self.vals;
        ctx.mod_env = self.mods;
        ctx.classes = self.classes;
        ctx.active_self = self.active_self;
        ctx.rec_peers = self.rec_peers;
        ctx.zero_cap_fns = self.zero_cap_fns;
        ctx.const_bindings = self.const_bindings;
        ctx.dynamic_scope_depth = self.dynamic_scope_depth;
        ctx.active_fn_line_spans = self.active_fn_line_spans;
        ctx.active_tmc = self.active_tmc;
    }
}

/// Checks whether `lbl` is [`ParamLabel::Nolabel`].
///
/// # Arguments
/// * `lbl` - [`ParamLabel`] to inspect.
///
/// # Returns
/// `true` iff `lbl` is [`ParamLabel::Nolabel`].
const fn is_nolabel(lbl: &ParamLabel) -> bool {
    match lbl {
        ParamLabel::Nolabel => true,
        ParamLabel::Labeled(_) | ParamLabel::Optional(_) => false,
    }
}

/// Extracts the leading root uppercase module identifier of a [`ModPath`].
///
/// # Arguments
/// * `mp` - Surface [`ModPath`].
///
/// # Returns
/// Root module identifier string.
fn root_mod_ident(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) => u.as_str().to_owned(),
        ModPath::Dot(base, _) | ModPath::Apply(base, _) => root_mod_ident(base),
    }
}

/// Extracts runtime parameter specs (erasing `(type a)` type-only binders).
///
/// # Arguments
/// * `params` - Formal [`FuncParam`] slice.
///
/// # Returns
/// Ordered [`ClosureParamSpec`] list.
#[must_use]
pub fn extract_param_specs(params: &[FuncParam]) -> Vec<ClosureParamSpec> {
    let mut out = Vec::new();
    for p in params {
        match p {
            FuncParam::Val { label, default, .. } => out.push(ClosureParamSpec {
                label: label.clone(),
                has_default: if default.is_some() {
                    AttrFlag::Enabled
                } else {
                    AttrFlag::Disabled
                },
            }),
            FuncParam::Module { .. } => out.push(ClosureParamSpec {
                label: ParamLabel::Nolabel,
                has_default: AttrFlag::Disabled,
            }),
            FuncParam::NewType(_) => {}
        }
    }
    out
}

/// Lifts a unary builder callback `(param: param_ty) -> ret_ty` into a `!hloml.closure` with captured scope.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `stem` - Descriptive symbol stem (`"try_body"`, `"eff_retc"`).
/// * `param_ty` - Parameter [`MlirType`].
/// * `ret_ty` - Return [`MlirType`].
/// * `build_body` - Callback populating the lifted [`FunctionBuilder`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `build_body` fails.
pub fn lift_unary_closure<F>(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    stem: &str,
    param_ty: MlirType,
    ret_ty: MlirType,
    build_body: F,
) -> OlangResult<SsaVal>
where
    F: FnOnce(&mut LowerCtx<'_>, &mut FunctionBuilder, SsaVal) -> OlangResult<SsaVal>,
{
    let saved = SavedScope::capture(ctx, None);
    let outer_caps = saved.outer_capture_vals();
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(param_ty);

    let sym = ctx.fresh_symbol(stem);
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let param_val = entry.last().copied().unwrap_or(SsaVal {
        id: 0,
        ty: param_ty,
    });

    let out = build_body(ctx, &mut sub_fb, param_val)?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    ctx.module_builder.add_function(sub_fb.finish());
    saved.restore(ctx);

    Ok(fb.hloml().make_closure(&sym, 1, &outer_caps))
}

/// Lifts a deferred `lazy expr` body into a unit-parameterized `!hloml.closure` with minimal captures.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `expr_id` - Deferred [`ExprId`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn lift_zero_arg_thunk(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
) -> OlangResult<SsaVal> {
    let free: BTreeSet<String> = collect_free_vars_expr(ctx.ast, expr_id, &BTreeSet::new())?
        .into_iter()
        .collect();
    let saved = SavedScope::capture(ctx, Some(&free));
    let outer_caps = saved.outer_capture_vals();
    let ret_ty = ctx.expr_mlir_type(expr_id);
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(MlirType::Hloml(HlomlType::Unit));

    let sym = ctx.fresh_symbol("lazy_thunk");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let out = lower_expr(ctx, &mut sub_fb, expr_id)?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    let thunk_span = ctx.ast.get(expr_id)?.span;
    ctx.register_finished_fn(sub_fb.finish(), thunk_span);
    saved.restore(ctx);

    Ok(fb.hloml().make_closure(&sym, 1, &outer_caps))
}

/// Lowers `fun params -> body` or `function | arms` into a lifted `func.func` + `hloml.make_closure`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `fn_expr` - Surface [`FunctionExpr`].
/// * `expected_ty` - Expected closure [`MlirType`].
///
/// # Returns
/// `!hloml.closure` (coerced to `expected_ty`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
pub fn lower_function_expr(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_expr: &FunctionExpr,
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let cl = match fn_expr {
        FunctionExpr::Fun { params, body, .. } => {
            lower_param_closure(ctx, fb, "fun", params, *body)?
        }
        FunctionExpr::Cases(arms) => lower_cases_closure(ctx, fb, arms)?,
    };
    Ok(fb.hloml().coerce_to(cl, expected_ty))
}

/// Lifts a multi-parameter `fun p1 ... pN -> body` function with minimal capture environment.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `stem` - Symbol stem.
/// * `params` - Formal [`FuncParam`] slice.
/// * `body_id` - Body [`ExprId`].
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
fn lower_param_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    stem: &str,
    params: &[FuncParam],
    body_id: ExprId,
) -> OlangResult<SsaVal> {
    let mut free = BTreeSet::new();
    let mut bound = BTreeSet::new();
    scan_params_free_vars(ctx.ast, params, &mut bound, &mut free)?;
    scan_expr_free_vars(ctx.ast, body_id, &mut bound, &mut free)?;

    let saved = SavedScope::capture(ctx, Some(&free));
    let outer_caps = saved.outer_capture_vals();
    let eff_param_tys = runtime_param_types(params);
    let arity = i64::try_from(eff_param_tys.len()).unwrap_or(1);

    let mut all_arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    all_arg_tys.extend_from_slice(&eff_param_tys);

    let ret_ty = ctx.expr_mlir_type(body_id);
    let sym = ctx.fresh_symbol(stem);
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &all_arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let body_span = ctx.ast.get(body_id)?.span;
    bind_runtime_func_params(
        ctx,
        &mut sub_fb,
        params,
        &entry,
        outer_caps.len(),
        body_span,
    )?;
    let out = lower_expr(ctx, &mut sub_fb, body_id)?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    let (leading_opt_labels, eligibility) = classify_direct_params(params);
    let sem_param_tys = semantic_param_types(ctx, params);
    let finished_spec = sub_fb.finish();
    saved.restore(ctx);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let mut unboxed_worker = None;
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if outer_caps.is_empty() && eligibility == DirectEntryEligibility::Eligible {
        let worker_sym = format!("{sym}$unboxed");
        if let Some((worker_spec, wrapper_spec)) = crate::ocmx_lower::try_build_unboxed_worker_spec(
            &finished_spec,
            &worker_sym,
            &sem_param_tys,
            SymbolVisibility::Private,
        ) {
            let wtys = worker_spec.arg_types.clone();
            ctx.register_finished_fn(worker_spec, body_span);
            ctx.register_finished_fn(wrapper_spec, body_span);
            unboxed_worker = Some((worker_sym, wtys));
        } else {
            ctx.register_finished_fn(finished_spec, body_span);
        }
    } else {
        ctx.register_finished_fn(finished_spec, body_span);
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let unboxed_worker = {
        ctx.register_finished_fn(finished_spec, body_span);
        None
    };
    if outer_caps.is_empty() {
        ctx.last_lifted_zero_cap = Some(ZeroCapFn {
            sym: sym.clone(),
            leading_opt_labels,
            semantic_param_tys: sem_param_tys,
            param_tys: eff_param_tys,
            ret_ty,
            eligibility,
            defining_ssa_id: None,
            unboxed_worker,
        });
        ctx.last_lifted_cap_export = None;
    } else if ctx.dynamic_scope_depth == 0 && eligibility == DirectEntryEligibility::Eligible {
        ctx.last_lifted_zero_cap = None;
        ctx.last_lifted_cap_export = Some(TopLevelCapExportFn {
            arity: eff_param_tys.len(),
            defining_ssa_id: None,
        });
    } else {
        ctx.last_lifted_zero_cap = None;
        ctx.last_lifted_cap_export = None;
    }

    Ok(fb.hloml().make_closure(&sym, arity, &outer_caps))
}

/// Classifies `params` into `(leading_opt_labels, DirectEntryEligibility)` for `.ocmx` export and intra-unit direct calls.
///
/// Functions with zero or more leading `?opt` parameters followed by `>= 1` plain positional
/// (`Nolabel` or `(module M : S)`) parameters are [`DirectEntryEligibility::Eligible`].
///
/// # Arguments
/// * `params` - Formal [`FuncParam`] slice.
///
/// # Returns
/// Pair `(leading_opt_labels, DirectEntryEligibility)`.
pub(crate) fn classify_direct_params(
    params: &[FuncParam],
) -> (Vec<String>, DirectEntryEligibility) {
    let mut leading_opts = Vec::new();
    let mut positional_count = 0usize;
    for param in params {
        match param {
            FuncParam::NewType(_) => {}
            FuncParam::Val {
                label: ParamLabel::Optional(lbl),
                ..
            } if positional_count == 0 => {
                leading_opts.push(lbl.as_str().to_owned());
            }
            FuncParam::Val {
                label: ParamLabel::Nolabel,
                default: None,
                ..
            }
            | FuncParam::Module { .. } => {
                positional_count = positional_count.saturating_add(1);
            }
            FuncParam::Val {
                label: ParamLabel::Labeled(_) | ParamLabel::Optional(_) | ParamLabel::Nolabel,
                ..
            } => {
                return (Vec::new(), DirectEntryEligibility::Ineligible);
            }
        }
    }
    if positional_count > 0 || leading_opts.is_empty() {
        (leading_opts, DirectEntryEligibility::Eligible)
    } else {
        (Vec::new(), DirectEntryEligibility::Ineligible)
    }
}

/// Computes concrete semantic `hloml` [`MlirType`]s (`!hloml.float`, `!hloml.int64`, etc.) for `params`
/// to drive `@<sym>$unboxed` scalar worker generation.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `params` - Formal [`FuncParam`] slice.
///
/// # Returns
/// Non-empty concrete [`MlirType`] parameter list parallel to [`runtime_param_types`].
pub(crate) fn semantic_param_types(ctx: &LowerCtx<'_>, params: &[FuncParam]) -> Vec<MlirType> {
    let tys: Vec<MlirType> = params
        .iter()
        .filter_map(|p| match p {
            FuncParam::Val {
                default: None, pat, ..
            } => {
                let mty = ctx
                    .typed
                    .pat_types
                    .get(pat)
                    .map_or(MlirType::Hloml(HlomlType::Val), |&sty| {
                        crate::lower_type_id(&ctx.typed.arena, sty)
                    });
                Some(mty)
            }
            FuncParam::Val {
                default: Some(_), ..
            } => Some(MlirType::Hloml(HlomlType::Val)),
            FuncParam::Module { .. } => Some(MlirType::Hloml(HlomlType::Module)),
            FuncParam::NewType(_) => None,
        })
        .collect();
    if tys.is_empty() {
        vec![MlirType::Hloml(HlomlType::Unit)]
    } else {
        tys
    }
}

/// Computes runtime MLIR parameter types for `params` (erasing `(type a)` and defaulting empty to `!hloml.unit`).
///
/// # Arguments
/// * `params` - Formal [`FuncParam`] slice.
///
/// # Returns
/// Non-empty [`MlirType`] parameter list.
pub(crate) fn runtime_param_types(params: &[FuncParam]) -> Vec<MlirType> {
    let tys: Vec<MlirType> = params
        .iter()
        .filter_map(|p| match p {
            FuncParam::Val { .. } => Some(MlirType::Hloml(HlomlType::Val)),
            FuncParam::Module { .. } => Some(MlirType::Hloml(HlomlType::Module)),
            FuncParam::NewType(_) => None,
        })
        .collect();
    if tys.is_empty() {
        vec![MlirType::Hloml(HlomlType::Unit)]
    } else {
        tys
    }
}

/// Binds value, `?opt:(x = default)`, and **OCaml 5.5 `(module M : S)`** parameters inside `sub_fb`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `sub_fb` - Lifted [`FunctionBuilder`].
/// * `params` - Formal [`FuncParam`] slice.
/// * `entry` - Entry [`SsaVal`] slice of `sub_fb`.
/// * `cursor` - Starting index of formal parameters inside `entry`.
/// * `span` - Fallback [`SourceSpan`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on default or pattern lowering failure.
pub fn bind_runtime_func_params(
    ctx: &mut LowerCtx<'_>,
    sub_fb: &mut FunctionBuilder,
    params: &[FuncParam],
    entry: &[SsaVal],
    mut cursor: usize,
    span: SourceSpan,
) -> OlangResult<()> {
    let unit_fallback = sub_fb.hloml().const_unit();
    for param in params {
        match param {
            FuncParam::NewType(_) => {}
            FuncParam::Module { name, sig_ty } => {
                let mod_fallback = SsaVal {
                    id: 0,
                    ty: MlirType::Hloml(HlomlType::Module),
                };
                let m_ssa = entry.get(cursor).copied().unwrap_or(mod_fallback);
                cursor = cursor.saturating_add(1);
                if let Some(mname) = name {
                    let slots = extract_mod_type_slot_names(ctx, *sig_ty);
                    bind_unpacked_module_with_slots(ctx, mname.as_str(), m_ssa, slots);
                }
            }
            FuncParam::Val {
                label,
                default,
                pat,
            } => {
                let raw_arg = entry.get(cursor).copied().unwrap_or(unit_fallback);
                cursor = cursor.saturating_add(1);
                let effective = if let (ParamLabel::Optional(_), Some(def_expr)) = (label, default)
                {
                    emit_optional_default_unwrap(ctx, sub_fb, raw_arg, *def_expr)?
                } else {
                    raw_arg
                };
                bind_irrefutable_pattern(ctx, sub_fb, *pat, effective, span)?;
            }
        }
    }
    Ok(())
}

/// Unwraps an `?opt:(x = default_expr)` `option` argument (`None` -> `default_expr`, `Some v` -> `v`).
///
/// Standard OCaml `option` encodes `None` as constant constructor `0` (`read_tag == 0`) and
/// `Some(v)` as non-constant constructor `0` (`read_tag == 4096`).
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `opt_arg` - Incoming optional argument [`SsaVal`].
/// * `default_expr` - Default value [`ExprId`].
///
/// # Returns
/// Unwrapped payload [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on default expression lowering failure.
fn emit_optional_default_unwrap(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    opt_arg: SsaVal,
    default_expr: ExprId,
) -> OlangResult<SsaVal> {
    let adt_arg = fb
        .hloml()
        .coerce_to(opt_arg, MlirType::Hloml(HlomlType::Adt));
    let tag = fb.hloml().read_tag(adt_arg);
    let zero = fb.hloml().const_int(0);
    let is_none = fb.hloml().cmp(HlomlCmpPred::StructEq, tag, zero);
    let pred_i1 = fb.hloml().bool_to_i1(is_none);

    let def_ty = ctx.expr_mlir_type(default_expr);
    let (none_blk, _) = fb.create_block(&[]);
    let (some_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[def_ty]);
    fb.cf_cond_br(pred_i1, none_blk, &[], some_blk, &[]);

    fb.switch_to_block(none_blk)?;
    let def_val = lower_expr(ctx, fb, default_expr)?;
    let def_c = fb.hloml().coerce_to(def_val, def_ty);
    fb.cf_br(join_blk, &[def_c]);

    fb.switch_to_block(some_blk)?;
    let idx0 = fb.hloml().const_int(0);
    let inner = fb.hloml().project_field(adt_arg, idx0, def_ty);
    fb.cf_br(join_blk, &[inner]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(def_c))
}

/// Lifts a unary `function | p1 -> e1 | ...` abstraction into a `!hloml.closure`.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Enclosing [`FunctionBuilder`].
/// * `arms` - [`MatchArm`] slice.
///
/// # Returns
/// `!hloml.closure` [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn lower_cases_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arms: &[MatchArm],
) -> OlangResult<SsaVal> {
    let mut free = BTreeSet::new();
    scan_arms_free_vars(ctx.ast, arms, &BTreeSet::new(), &mut free)?;

    let saved = SavedScope::capture(ctx, Some(&free));
    let outer_caps = saved.outer_capture_vals();
    let ret_ty = arms
        .iter()
        .find_map(|a| match a.rhs {
            MatchRhs::Expr(eid) => Some(ctx.expr_mlir_type(eid)),
            MatchRhs::RefutationDot => None,
        })
        .unwrap_or(MlirType::Hloml(HlomlType::Val));
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let span = arms.first().map_or(zero_span, |a| a.span);

    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = outer_caps.iter().map(|v| v.ty).collect();
    arg_tys.push(v_ty);
    let sym = ctx.fresh_symbol("function_cases");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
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
    let sem_scrut_ty = arms
        .iter()
        .find_map(|a| ctx.typed.pat_types.get(&a.pat).copied())
        .map_or(v_ty, |sty| crate::lower_type_id(&ctx.typed.arena, sty));
    let finished_spec = sub_fb.finish();
    saved.restore(ctx);
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    let mut unboxed_worker = None;
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if outer_caps.is_empty() {
        let worker_sym = format!("{sym}$unboxed");
        if let Some((worker_spec, wrapper_spec)) = crate::ocmx_lower::try_build_unboxed_worker_spec(
            &finished_spec,
            &worker_sym,
            &[sem_scrut_ty],
            SymbolVisibility::Private,
        ) {
            let wtys = worker_spec.arg_types.clone();
            ctx.register_finished_fn(worker_spec, span);
            ctx.register_finished_fn(wrapper_spec, span);
            unboxed_worker = Some((worker_sym, wtys));
        } else {
            ctx.register_finished_fn(finished_spec, span);
        }
    } else {
        ctx.register_finished_fn(finished_spec, span);
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    let unboxed_worker = {
        ctx.register_finished_fn(finished_spec, span);
        None
    };
    ctx.last_lifted_zero_cap = outer_caps.is_empty().then(|| ZeroCapFn {
        sym: sym.clone(),
        leading_opt_labels: Vec::new(),
        semantic_param_tys: vec![sem_scrut_ty],
        param_tys: vec![v_ty],
        ret_ty,
        eligibility: DirectEntryEligibility::Eligible,
        defining_ssa_id: None,
        unboxed_worker,
    });

    Ok(fb.hloml().make_closure(&sym, 1, &outer_caps))
}

/// Evaluated non-recursive `let` binding payload staged before parallel `and` pattern binding.
type EvaluatedNonRecLet = (
    PatId,
    SsaVal,
    Option<olang_sema::types::TypeId>,
    SourceSpan,
    Option<String>,
    Option<ZeroCapFn>,
    Option<TopLevelCapExportFn>,
    Option<olang_syntax::ast::Constant>,
);

/// Lowers a single non-recursive [`LetBinding`] RHS before binding its pattern in `ctx.val_env`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `b` - Surface [`LetBinding`].
///
/// # Returns
/// [`EvaluatedNonRecLet`] tuple ready for pattern destructuring and metadata registration.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering or fatal `W71` failure.
fn evaluate_nonrec_let_binding(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    b: &LetBinding,
) -> OlangResult<EvaluatedNonRecLet> {
    let fn_start = ctx.module_builder.function_count();
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if crate::tmc_lower::has_tmc_attr(&b.attrs) {
        ctx.emit_lowering_warning(
            b.span,
            &b.attrs,
            olang_error::warnings::OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE,
            "unused [@tail_mod_cons] attribute: non-recursive binding has no tail-modulo-cons calls.",
        )?;
    }
    let sem_ty = ctx.typed.expr_types.get(&b.expr).copied();
    let bname_opt = single_pat_var_name(ctx.ast, b.pat);
    ctx.last_lifted_zero_cap = None;
    ctx.last_lifted_cap_export = None;
    let alias_zero_cap = if has_runtime_func_params(&b.params) {
        None
    } else {
        let inner_rhs = peel_let_rhs_expr(ctx.ast, b.expr);
        if let Expr::Ident(q) = &ctx.ast.get(inner_rhs)?.kind
            && q.module_path.is_none()
        {
            resolve_zero_cap_fn(ctx, &value_name_str(&q.name)).cloned()
        } else {
            None
        }
    };
    let val = if has_runtime_func_params(&b.params) {
        if let Some(bname) = &bname_opt {
            ctx.fn_params
                .insert(bname.clone(), extract_param_specs(&b.params));
        }
        lower_param_closure(ctx, fb, "let_fn", &b.params, b.expr)?
    } else {
        if let Some(specs) = inspect_rhs_param_specs(ctx.ast, b.expr)
            && let Some(bname) = &bname_opt
        {
            ctx.fn_params.insert(bname.clone(), specs);
        }
        lower_expr(ctx, fb, b.expr)?
    };
    if crate::attrs_have_inline_never(ctx.ast, &b.attrs) {
        ctx.module_builder
            .set_inline_policy_from(fn_start, FunctionInlinePolicy::Never);
    }
    let (lifted_z, lifted_cap_exp) = if has_runtime_func_params(&b.params) {
        (
            ctx.last_lifted_zero_cap.take(),
            ctx.last_lifted_cap_export.take(),
        )
    } else {
        let inner_rhs = peel_let_rhs_expr(ctx.ast, b.expr);
        if matches!(ctx.ast.get(inner_rhs)?.kind, Expr::Function(_)) {
            (
                ctx.last_lifted_zero_cap.take(),
                ctx.last_lifted_cap_export.take(),
            )
        } else {
            (alias_zero_cap, None)
        }
    };
    let imm_const_lit = if has_runtime_func_params(&b.params) {
        None
    } else {
        let inner_rhs = peel_let_rhs_expr(ctx.ast, b.expr);
        if let Expr::Constant(
            c @ (olang_syntax::ast::Constant::Unit
            | olang_syntax::ast::Constant::Bool(_)
            | olang_syntax::ast::Constant::Char(_)
            | olang_syntax::ast::Constant::Int(_, olang_syntax::lexer::IntSuffix::Int63)),
        ) = &ctx.ast.get(inner_rhs)?.kind
        {
            Some(c.clone())
        } else {
            None
        }
    };
    Ok((
        b.pat,
        val,
        sem_ty,
        b.span,
        bname_opt,
        lifted_z,
        lifted_cap_exp,
        imm_const_lit,
    ))
}

/// Lowers a `let [rec] b1 and b2 ...` binding group, returning exported bound variable names.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `rec_flag` - [`RecFlag::Recursive`] or [`RecFlag::NonRecursive`].
/// * `bindings` - [`LetBinding`] slice.
///
/// # Returns
/// Ordered list of bound identifier names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
pub fn lower_let_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    rec_flag: RecFlag,
    bindings: &[LetBinding],
) -> OlangResult<Vec<String>> {
    if rec_flag == RecFlag::Recursive {
        let fn_start = ctx.module_builder.function_count();
        let out = lower_rec_let_group(ctx, fb, bindings)?;
        if bindings
            .iter()
            .any(|b| crate::attrs_have_inline_never(ctx.ast, &b.attrs))
        {
            ctx.module_builder
                .set_inline_policy_from(fn_start, FunctionInlinePolicy::Never);
        }
        return Ok(out);
    }
    let mut exported = Vec::new();
    let mut evaluated = Vec::with_capacity(bindings.len());
    for b in bindings {
        evaluated.push(evaluate_nonrec_let_binding(ctx, fb, b)?);
    }
    for (pat_id, val, sem_ty, span, bname_opt, lifted_z, lifted_cap_exp, imm_const_lit) in evaluated
    {
        let mut names = BTreeSet::new();
        collect_pattern_vars(ctx.ast, pat_id, &mut names)?;
        exported.extend(names);
        bind_pattern_with_sem_ty(ctx, fb, pat_id, ScrutineeSpec { val, sem_ty }, span)?;
        if let Some(bname) = bname_opt {
            record_nonrec_let_binding_meta(ctx, bname, lifted_z, lifted_cap_exp, imm_const_lit);
        }
    }
    Ok(exported)
}

/// Records zero-capture, captured-export, or immediate-constant metadata for a bound `let` identifier.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `bname` - Bound variable identifier.
/// * `lifted_z` - Optional lifted [`ZeroCapFn`].
/// * `lifted_cap_exp` - Optional lifted [`TopLevelCapExportFn`].
/// * `imm_const_lit` - Optional immediate [`olang_syntax::ast::Constant`].
fn record_nonrec_let_binding_meta(
    ctx: &mut LowerCtx<'_>,
    bname: String,
    lifted_z: Option<ZeroCapFn>,
    lifted_cap_exp: Option<TopLevelCapExportFn>,
    imm_const_lit: Option<olang_syntax::ast::Constant>,
) {
    let def_id = ctx.val_env.get(&bname).map(|v| v.id);
    if let Some(mut z) = lifted_z {
        z.defining_ssa_id = def_id;
        if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
            let qual_key = format!("{}.{bname}", ctx.active_mod_prefix.join("."));
            ctx.nested_zero_cap_fns.insert(qual_key, z.clone());
        }
        ctx.zero_cap_fns.insert(bname, z);
    } else if let Some(mut cap_exp) = lifted_cap_exp {
        cap_exp.defining_ssa_id = def_id;
        ctx.top_level_cap_exports.insert(bname, cap_exp);
    } else if let Some(c) = imm_const_lit {
        ctx.const_bindings.insert(bname, (c, def_id));
    }
}

/// Checks whether `params` contains at least one runtime (`Val` or `Module`) parameter.
///
/// # Arguments
/// * `params` - Formal [`FuncParam`] slice.
///
/// # Returns
/// `true` when `params` has at least one non-`NewType` parameter.
fn has_runtime_func_params(params: &[FuncParam]) -> bool {
    params.iter().any(|p| !matches!(p, FuncParam::NewType(_)))
}

/// Peels transparent `Constraint`, `Coerce`, and `Attributed` wrappers from a `let` RHS expression.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Candidate [`ExprId`].
///
/// # Returns
/// Unwrapped inner [`ExprId`].
pub(crate) fn peel_let_rhs_expr(ast: &AstArena, mut expr_id: ExprId) -> ExprId {
    while let Ok(node) = ast.get(expr_id) {
        if let Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. }
        | Expr::Attributed { expr, .. } = &node.kind
        {
            expr_id = *expr;
        } else {
            break;
        }
    }
    expr_id
}

/// Inspects an unparameterized `let f = fun ... -> ...` RHS to record `~lbl`/`?opt` metadata.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - RHS [`ExprId`].
///
/// # Returns
/// Optional [`ClosureParamSpec`] vector.
fn inspect_rhs_param_specs(ast: &AstArena, expr_id: ExprId) -> Option<Vec<ClosureParamSpec>> {
    let inner = peel_let_rhs_expr(ast, expr_id);
    if let Expr::Function(FunctionExpr::Fun { params, .. }) = &ast.get(inner).ok()?.kind {
        Some(extract_param_specs(params))
    } else {
        None
    }
}

/// Extracts `Some(name)` when `pat_id` is a simple variable (possibly wrapped in `Constraint`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Candidate [`PatId`].
///
/// # Returns
/// Optional bound variable name.
pub(crate) fn single_pat_var_name(ast: &AstArena, pat_id: PatId) -> Option<String> {
    match &ast.get(pat_id).ok()?.kind {
        Pattern::Var(vn) => Some(value_name_str(vn)),
        Pattern::Constraint { pat, .. } | Pattern::Attributed { pat, .. } => {
            single_pat_var_name(ast, *pat)
        }
        Pattern::Any
        | Pattern::Alias { .. }
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::Tuple { .. }
        | Pattern::Construct { .. }
        | Pattern::PolyVariant { .. }
        | Pattern::Record { .. }
        | Pattern::Array { .. }
        | Pattern::Or { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::Lazy(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Exception(_)
        | Pattern::Effect { .. }
        | Pattern::Open { .. }
        | Pattern::Extension { .. } => None,
    }
}
