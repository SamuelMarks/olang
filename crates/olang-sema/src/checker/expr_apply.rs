// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Function parameter elaboration, commuting labeled/optional call spine application, and poly args.

use super::standards_and_diag::{
    body_supplies_positional_param, collect_pattern_attrs, diverging_scheme_arity,
    extract_pure_labeled_total_spine,
};
use super::{BoundVarSymbol, TypeChecker};
use crate::gadts::bind_locally_abstract_types_at_level;
use crate::modules::check_mod_expr;
use crate::modules::check_mod_type;
use crate::ocaml55_typing::check_poly_argument;
use crate::resolve::SymbolTable;
use crate::resolve::value_name_key;
use crate::types::PolyTagSpec;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use crate::types::builtin_stamps;
use crate::unify::UnifyMode;
use crate::unify::labels_equal;
use crate::unify::span_to_site;
use crate::unify::unify;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_error::warnings::OcamlWarningNumber;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::Constant;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::TypeExpr;
use olang_syntax::lexer::IntSuffix;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl TypeChecker<'_> {
    /// Checks a parameter list `params` followed by `body`, constructing `Arrow` / `ModArrow` types!
    ///
    /// # Arguments
    /// * `params` - [`FuncParam`] slice.
    /// * `body` - Function body [`ExprId`].
    /// * `expected` - Optional expected [`TypeId`] for the whole function/expression.
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on parameter or body type errors.
    pub fn check_params_and_body(
        &mut self,
        params: &[FuncParam],
        body: ExprId,
        expected: Option<TypeId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        self.check_params_and_body_with_ret_annot(params, body, expected, None, span)
    }

    /// Binds function parameters, lowers an optional in-scope return type annotation, and checks `body`.
    ///
    /// # Arguments
    /// * `params` - Ordered [`FuncParam`] slice.
    /// * `body` - Function body [`ExprId`].
    /// * `expected` - Optional outer expected arrow/body [`TypeId`].
    /// * `ret_annot` - Optional body return [`TypeExprId`] lowered after binding `params`.
    /// * `span` - Enclosing [`SourceSpan`].
    ///
    /// # Returns
    /// Reconstructed arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on parameter or body type errors.
    pub(super) fn check_params_and_body_with_ret_annot(
        &mut self,
        params: &[FuncParam],
        body: ExprId,
        expected: Option<TypeId>,
        ret_annot: Option<TypeExprId>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if params.is_empty() {
            return self.check_expr(body, expected);
        }
        let mut cur_expected = expected;
        let mut steps: Vec<ParamArrowStep> = Vec::with_capacity(params.len());
        let mut param_syms: Vec<BoundVarSymbol> = Vec::new();

        for (p_idx, param) in params.iter().enumerate() {
            match param {
                FuncParam::NewType(names) => {
                    let _ = bind_locally_abstract_types_at_level(
                        self.arena,
                        self.env,
                        names,
                        self.scope_depth,
                        self.level,
                    );
                }
                FuncParam::Module { name, sig_ty } => {
                    let sid = check_mod_type(self, *sig_ty)?;
                    let p_stamp = self.arena.fresh_stamp();
                    if let Some(uname) = name {
                        self.env.insert_module(uname.as_str(), p_stamp, sid, None);
                    }
                    cur_expected = None;
                    steps.push(ParamArrowStep::Mod {
                        name: name.clone(),
                        stamp: p_stamp,
                        sig_id: sid,
                        mod_type_id: *sig_ty,
                    });
                }
                FuncParam::Val {
                    label,
                    default,
                    pat,
                } => {
                    let rest = params.get(p_idx.saturating_add(1)..).unwrap_or(&[]);
                    let step = self.check_val_func_param(
                        (label, *default, *pat),
                        (rest, body),
                        &mut cur_expected,
                        &mut param_syms,
                        span,
                    )?;
                    steps.push(step);
                }
            }
        }

        if cur_expected.is_none()
            && let Some(rt) = ret_annot
        {
            cur_expected = Some(self.lower_type_expr(rt)?);
        }
        let prev_tail = self.in_tail_position;
        self.in_tail_position = true;
        let body_res = self.check_expr(body, cur_expected);
        self.in_tail_position = prev_tail;
        let body_ty = body_res?;
        self.finish_params_and_body(body_ty, steps, param_syms, span)
    }

    /// Type-checks and binds a single [`FuncParam::Val`] parameter, emitting `W16` if unerasable.
    ///
    /// # Arguments
    /// * `val_param` - Tuple `(label, default, pat)` of the value parameter.
    /// * `rest_ctx` - Pair `(trailing_params, body)` used to check optional-argument erasability.
    /// * `cur_expected` - Bidirectional expected arrow [`TypeId`], peeled in-place when matched.
    /// * `param_syms` - Accumulator of bound parameter symbols for `W27` unused-variable checks.
    /// * `span` - Enclosing function [`SourceSpan`].
    ///
    /// # Returns
    /// Constructed [`ParamArrowStep::Val`] step.
    ///
    /// # Errors
    /// Returns [`OlangError`] on pattern/default type errors or fatal `W16`.
    pub(super) fn check_val_func_param(
        &mut self,
        val_param: (&ParamLabel, Option<ExprId>, PatId),
        rest_ctx: (&[FuncParam], ExprId),
        cur_expected: &mut Option<TypeId>,
        param_syms: &mut Vec<BoundVarSymbol>,
        span: SourceSpan,
    ) -> OlangResult<ParamArrowStep> {
        let (label, default, pat) = val_param;
        let (rest, body) = rest_ctx;
        let site = span_to_site(self.source_map, span);
        let pat_span = self.ast.get(pat)?.span;
        let pat_attrs = collect_pattern_attrs(self.ast, pat)?;
        if matches!(label, ParamLabel::Optional(_)) {
            let followed_by_erasable = rest.iter().any(|rp| {
                matches!(
                    rp,
                    FuncParam::Val {
                        label: ParamLabel::Nolabel,
                        ..
                    } | FuncParam::Module { .. }
                )
            }) || body_supplies_positional_param(self.ast, body)?;
            if !followed_by_erasable {
                self.with_scoped_warning_attrs(&pat_attrs, |tc| {
                    tc.emit_warning(
                        pat_span,
                        OcamlWarningNumber::UNERASABLE_OPTIONAL_ARGUMENT,
                        "this optional argument cannot be erased.",
                    )
                })?;
            }
        }
        let (lbl, dom, pb) = self.bind_val_param(label, default, pat)?;
        for (vname, &(_, vsym)) in &pb.vars {
            param_syms.push(BoundVarSymbol {
                name: vname.clone(),
                sym: vsym,
                span: pat_span,
                attrs: pat_attrs.clone(),
            });
        }
        if let Some(exp) = *cur_expected {
            let expanded = self.arena.expand_all_top_aliases(exp);
            let root = self.arena.repr(expanded)?;
            if let Ty::Arrow {
                label: elbl,
                domain: edom,
                codomain: ecod,
            } = self.arena.get(root)?.clone()
                && labels_equal(&lbl, &elbl)
            {
                unify(self.arena, dom, edom, UnifyMode::Standard, &site)?;
                *cur_expected = Some(ecod);
            } else {
                *cur_expected = None;
            }
        }
        Ok(ParamArrowStep::Val { label: lbl, dom })
    }

    /// Emits `W27` (`unused-var-strict`) diagnostics for unreferenced parameters and folds `steps` into a function [`TypeId`].
    ///
    /// # Arguments
    /// * `body_ty` - Inferred body [`TypeId`].
    /// * `steps` - Ordered [`ParamArrowStep`]s collected from left to right.
    /// * `param_syms` - Bound parameter [`BoundVarSymbol`] records.
    /// * `span` - Enclosing function [`SourceSpan`].
    ///
    /// # Returns
    /// Reconstructed [`Ty::Arrow`] / [`Ty::ModArrow`] spine [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if `W27` is promoted to a fatal warning-error or modular explicits violate `self.standard`.
    pub(super) fn finish_params_and_body(
        &mut self,
        body_ty: TypeId,
        steps: Vec<ParamArrowStep>,
        param_syms: Vec<BoundVarSymbol>,
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        for prec in param_syms {
            if !prec.name.starts_with('_') && !self.symbols.is_referenced(prec.sym) {
                let pname = prec.name;
                let pspan = prec.span;
                self.with_scoped_warning_attrs(&prec.attrs, |tc| {
                    tc.emit_warning(
                        pspan,
                        OcamlWarningNumber::UNUSED_VAR_STRICT,
                        format!("unused variable {pname}."),
                    )
                })?;
            }
        }
        let mut acc = body_ty;
        for step in steps.into_iter().rev() {
            acc = match step {
                ParamArrowStep::Val { label, dom } => self.arena.alloc(Ty::Arrow {
                    label,
                    domain: dom,
                    codomain: acc,
                }),
                ParamArrowStep::Mod {
                    name,
                    stamp,
                    sig_id,
                    mod_type_id,
                } => {
                    self.check_module_param_era(mod_type_id, sig_id, Some(acc), span)?;
                    self.arena.alloc(Ty::ModArrow {
                        param_name: name,
                        param_stamp: stamp,
                        sig_id,
                        codomain: acc,
                    })
                }
            };
        }
        Ok(acc)
    }
}

impl TypeChecker<'_> {
    /// Checks function application `func arg1 ... argN`, supporting labeled/optional argument
    /// commutation, OCaml 5.5 higher-rank polymorphic parameters, and OCaml 5.5 `(module A)` calls!
    ///
    /// # Arguments
    /// * `func` - Callee [`ExprId`].
    /// * `args` - [`CallArg`] slice.
    /// * `span` - Call [`SourceSpan`].
    ///
    /// # Returns
    /// Result [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument type or module signature mismatch.
    pub(super) fn check_apply_expr(
        &mut self,
        func: ExprId,
        args: &[CallArg],
        span: SourceSpan,
    ) -> OlangResult<TypeId> {
        if let [single_arg] = args
            && matches!(single_arg.label, ParamLabel::Nolabel)
            && let Expr::Ident(qv) = &self.ast.get(func)?.kind
            && qv.module_path.is_none()
            && matches!(value_name_key(&qv.name).as_str(), "~-" | "~+" | "-")
            && let Expr::Constant(c) = &self.ast.get(single_arg.expr)?.kind
            && matches!(
                c,
                Constant::Float(_)
                    | Constant::Int(
                        _,
                        IntSuffix::Int32 | IntSuffix::Int64 | IntSuffix::NativeInt
                    )
            )
        {
            return self.check_expr(single_arg.expr, None);
        }
        let saved_tail = self.in_tail_position;
        self.in_tail_position = false;
        let apply_res = (|| -> OlangResult<TypeId> {
            let mut cur_fn_ty = self.check_expr(func, None)?;
            let mut diverge_after = if self.expr_definitely_diverges(func)? {
                Some(0_usize)
            } else if let Expr::Ident(qval) = self.ast.get(func)?.kind.clone() {
                let mut scratch = SymbolTable::new();
                let fspan = self.ast.get(func)?.span;
                self.env
                    .resolve_value(self.arena, &qval, self.source_map, fspan, &mut scratch)
                    .ok()
                    .and_then(|sc| diverging_scheme_arity(self.arena, &sc).ok().flatten())
            } else {
                None
            };

            if args.iter().all(|a| matches!(a.label, ParamLabel::Nolabel))
                && let Some(spine) =
                    extract_pure_labeled_total_spine(self.arena, cur_fn_ty, args.len())?
            {
                for (call_arg, (omitted_lbl, dom_ty)) in args.iter().zip(spine.slots) {
                    let arg_span = self.ast.get(call_arg.expr)?.span;
                    self.emit_warning(
                        arg_span,
                        OcamlWarningNumber::LABELS_OMITTED,
                        format!(
                            "label {omitted_lbl} was omitted in the application of this function."
                        ),
                    )?;
                    self.apply_single_value_arg(call_arg.expr, dom_ty, arg_span)?;
                }
                return Ok(spine.ret_ty);
            }

            for (idx, call_arg) in args.iter().enumerate() {
                if let Some(div_arity) = diverge_after
                    && idx >= div_arity
                {
                    let extra_span = self.ast.get(call_arg.expr)?.span;
                    self.emit_warning(
                        extra_span,
                        OcamlWarningNumber::IGNORED_EXTRA_ARGUMENT,
                        "this argument will not be used by the function.",
                    )?;
                    diverge_after = None;
                }
                let later_args = args.get(idx.saturating_add(1)..).unwrap_or(&[]);
                cur_fn_ty =
                    self.consume_commuting_call_arg(cur_fn_ty, call_arg, later_args, span)?;
            }

            if args.iter().any(|a| matches!(a.label, ParamLabel::Nolabel)) {
                cur_fn_ty = self.erase_terminal_optional_params(cur_fn_ty, span)?;
            }
            Ok(cur_fn_ty)
        })();
        self.in_tail_position = saved_tail;
        apply_res
    }

    /// Erases trailing `?opt` parameters at the end of a call containing a positional argument
    /// ONLY when no non-optional parameters follow those `?opt` parameters, emitting `W48` when enabled.
    ///
    /// # Arguments
    /// * `fn_ty` - Residual function [`TypeId`].
    /// * `call_span` - Call [`SourceSpan`] for `W48` (`eliminated-optional-arguments`).
    ///
    /// # Returns
    /// [`TypeId`] with unerasable terminal `?opt` arrows stripped, or `fn_ty` unchanged if further arrows remain.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid arena handles or fatal `W48`.
    pub(super) fn erase_terminal_optional_params(
        &mut self,
        fn_ty: TypeId,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let mut cursor = fn_ty;
        let mut erased_names = Vec::new();
        loop {
            let root = self.arena.repr(cursor)?;
            match self.arena.get(root)?.clone() {
                Ty::Arrow {
                    label: ParamLabel::Optional(opt_lbl),
                    codomain,
                    ..
                } => {
                    erased_names.push(opt_lbl.as_str().to_owned());
                    cursor = codomain;
                }
                Ty::Arrow { .. } | Ty::ModArrow { .. } => return Ok(fn_ty),
                Ty::Constr { stamp, args, .. } => {
                    if let Some(exp) = self.arena.expand_manifest(stamp, &args)? {
                        cursor = exp;
                        continue;
                    }
                    break;
                }
                Ty::Var(_)
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => break,
            }
        }
        if !erased_names.is_empty() {
            self.emit_warning(
                call_span,
                OcamlWarningNumber::ELIMINATED_OPTIONAL_ARGUMENTS,
                format!(
                    "implicit elimination of optional argument(s) {}",
                    erased_names.join(", ")
                ),
            )?;
            return Ok(cursor);
        }
        Ok(fn_ty)
    }

    /// Consumes a single [`CallArg`] from `cur_fn_ty`'s arrow spine using OCaml commuting label rules,
    /// constructing the residual arrow over any skipped parameters!
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Active [`CallArg`].
    /// * `later_args` - Remaining [`CallArg`]s later in the same call expression.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on label mismatch, non-function callee, or argument type mismatch.
    pub(super) fn consume_commuting_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        later_args: &[CallArg],
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        match &call_arg.label {
            ParamLabel::Nolabel => {
                self.consume_positional_call_arg(cur_fn_ty, call_arg, later_args, call_span)
            }
            ParamLabel::Labeled(lbl) | ParamLabel::Optional(lbl) => {
                self.consume_labeled_call_arg(cur_fn_ty, call_arg, lbl.as_str(), call_span)
            }
        }
    }

    /// Consumes a positional (`ParamLabel::Nolabel`) argument along `cur_fn_ty`'s arrow spine.
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Positional [`CallArg`].
    /// * `later_args` - Remaining [`CallArg`]s later in the same call expression.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg` and wrapping skipped labeled parameters.
    ///
    /// # Errors
    /// Returns [`OlangError`] on non-function callee, missing labeled argument, or domain mismatch.
    pub(super) fn consume_positional_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        later_args: &[CallArg],
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let mut skipped: Vec<(ParamLabel, TypeId)> = Vec::new();
        let mut cursor = cur_fn_ty;

        loop {
            let root = self.arena.repr(cursor)?;
            let node = self.arena.get(root)?.clone();
            if let Ty::Constr { stamp, args, .. } = &node
                && let Some(exp) = self.arena.expand_manifest(*stamp, args)?
            {
                cursor = exp;
                continue;
            }
            match node {
                Ty::ModArrow {
                    param_name: _,
                    param_stamp,
                    sig_id,
                    codomain,
                } if skipped.is_empty() => {
                    return self.consume_mod_arrow_arg(
                        root,
                        param_stamp,
                        sig_id,
                        codomain,
                        call_arg,
                    );
                }
                Ty::Arrow {
                    label: ParamLabel::Nolabel,
                    domain,
                    codomain,
                } => {
                    self.apply_single_value_arg(call_arg.expr, domain, arg_span)?;
                    return Ok(self.rebuild_skipped_arrows(&skipped, codomain));
                }
                Ty::Arrow {
                    label: ParamLabel::Optional(opt_lbl),
                    domain,
                    codomain,
                } => {
                    let supplied_later = later_args.iter().any(|la| match &la.label {
                        ParamLabel::Labeled(l) | ParamLabel::Optional(l) => l == &opt_lbl,
                        ParamLabel::Nolabel => false,
                    });
                    if supplied_later {
                        skipped.push((ParamLabel::Optional(opt_lbl), domain));
                    }
                    cursor = codomain;
                }
                Ty::Arrow {
                    label: ParamLabel::Labeled(req_lbl),
                    domain,
                    codomain,
                } => {
                    skipped.push((ParamLabel::Labeled(req_lbl), domain));
                    cursor = codomain;
                }
                Ty::Var(_) => {
                    return self.unify_positional_arrow_callee(
                        cursor,
                        &skipped,
                        call_arg.expr,
                        call_span,
                    );
                }
                Ty::ModArrow { .. }
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Constr { .. }
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {
                    return self.finish_non_arrow_positional_callee(
                        (cur_fn_ty, cursor),
                        &skipped,
                        (call_arg.expr, arg_span),
                        call_span,
                    );
                }
            }
        }
    }

    /// Rejects missing required `~lbl` parameters or falls back to arrow unification on a non-arrow tail `cursor`.
    ///
    /// # Arguments
    /// * `callees` - Pair `(cur_fn_ty, cursor)` of outer and tail callee [`TypeId`]s.
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `arg_loc` - Pair `(arg_expr, arg_span)` of the positional argument.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] if unification succeeds.
    ///
    /// # Errors
    /// Returns [`OlangError`] when a skipped required `~lbl` remains unsatisfied or `cursor` is not a function.
    pub(super) fn finish_non_arrow_positional_callee(
        &mut self,
        callees: (TypeId, TypeId),
        skipped: &[(ParamLabel, TypeId)],
        arg_loc: (ExprId, SourceSpan),
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let (cur_fn_ty, cursor) = callees;
        let (arg_expr, arg_span) = arg_loc;
        if let Some(req_lbl) = skipped.iter().find_map(|(lbl, _)| match lbl {
            ParamLabel::Labeled(l) => Some(l),
            ParamLabel::Nolabel | ParamLabel::Optional(_) => None,
        }) {
            let site = span_to_site(self.source_map, arg_span);
            return Err(site.mismatch(
                self.arena,
                cur_fn_ty,
                cur_fn_ty,
                format!("expected labeled argument ~{}", req_lbl.as_str()),
            ));
        }
        self.unify_positional_arrow_callee(cursor, skipped, arg_expr, call_span)
    }

    /// Synthesizes a fresh `arg_ty -> out_ty` positional arrow and unifies `cursor` against it.
    ///
    /// # Arguments
    /// * `cursor` - Tail callee [`TypeId`] reached after any skipped parameters.
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `arg_expr` - Positional argument [`ExprId`].
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] wrapping `skipped` around the fresh codomain variable.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `arg_expr` is ill-typed or `cursor` cannot unify with an arrow.
    pub(super) fn unify_positional_arrow_callee(
        &mut self,
        cursor: TypeId,
        skipped: &[(ParamLabel, TypeId)],
        arg_expr: ExprId,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_ty = self.check_expr(arg_expr, None)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let expected_arrow = self.arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: arg_ty,
            codomain: out_ty,
        });
        let call_site = span_to_site(self.source_map, call_span);
        unify(
            self.arena,
            cursor,
            expected_arrow,
            UnifyMode::Standard,
            &call_site,
        )?;
        Ok(self.rebuild_skipped_arrows(skipped, out_ty))
    }

    /// Consumes a `~lbl:` or `?lbl:` labeled argument along `cur_fn_ty`'s arrow spine.
    ///
    /// # Arguments
    /// * `cur_fn_ty` - Current callee [`TypeId`].
    /// * `call_arg` - Labeled or optional [`CallArg`].
    /// * `lbl_name` - Label string carried by `call_arg`.
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Residual [`TypeId`] after consuming `call_arg` and rebuilding skipped arrows.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the callee rejects `lbl_name` or the argument type mismatches.
    pub(super) fn consume_labeled_call_arg(
        &mut self,
        cur_fn_ty: TypeId,
        call_arg: &CallArg,
        lbl_name: &str,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let site = span_to_site(self.source_map, arg_span);
        let mut skipped: Vec<(ParamLabel, TypeId)> = Vec::new();
        let mut cursor = cur_fn_ty;

        loop {
            let root = self.arena.repr(cursor)?;
            let node = self.arena.get(root)?.clone();
            if let Ty::Constr { stamp, args, .. } = &node
                && let Some(exp) = self.arena.expand_manifest(*stamp, args)?
            {
                cursor = exp;
                continue;
            }
            match node {
                Ty::ModArrow { .. } => {
                    return Err(site.mismatch(
                        self.arena,
                        cur_fn_ty,
                        cur_fn_ty,
                        format!(
                            "cannot pass labeled argument '{lbl_name}' to (module M) parameter"
                        ),
                    ));
                }
                Ty::Arrow {
                    label,
                    domain,
                    codomain,
                } => {
                    if self.try_match_labeled_arrow_step(call_arg, (&label, domain), arg_span)? {
                        return Ok(self.rebuild_skipped_arrows(&skipped, codomain));
                    }
                    skipped.push((label, domain));
                    cursor = codomain;
                }
                Ty::Var(_) if skipped.is_empty() => {
                    return self
                        .unify_var_callee_with_labeled_arg(cursor, call_arg, arg_span, call_span);
                }
                Ty::Var(_)
                | Ty::Prim(_)
                | Ty::Tuple(_)
                | Ty::Constr { .. }
                | Ty::Skolem(_)
                | Ty::Poly(_)
                | Ty::PolyVariant(_)
                | Ty::Object(_)
                | Ty::Package { .. } => {
                    return Err(site.mismatch(
                        self.arena,
                        cur_fn_ty,
                        cur_fn_ty,
                        format!("function does not accept labeled argument '{lbl_name}'"),
                    ));
                }
            }
        }
    }

    /// Attempts to consume one [`Ty::Arrow`] parameter against a labeled or optional `call_arg`.
    ///
    /// # Arguments
    /// * `call_arg` - Active labeled or optional [`CallArg`].
    /// * `param_arrow` - Pair `(param_label, domain)` of the candidate arrow parameter.
    /// * `arg_span` - Argument [`SourceSpan`].
    ///
    /// # Returns
    /// `Ok(true)` if `param_arrow` matched and consumed `call_arg`, else `Ok(false)` to commute past it.
    ///
    /// # Errors
    /// Returns [`OlangError`] on argument type mismatch or fatal `W43` (`nonoptional-label`).
    pub(super) fn try_match_labeled_arrow_step(
        &mut self,
        call_arg: &CallArg,
        param_arrow: (&ParamLabel, TypeId),
        arg_span: SourceSpan,
    ) -> OlangResult<bool> {
        let (param_label, domain) = param_arrow;
        let site = span_to_site(self.source_map, arg_span);
        match (&call_arg.label, param_label) {
            (ParamLabel::Labeled(arg_lbl), ParamLabel::Labeled(param_lbl))
                if arg_lbl == param_lbl =>
            {
                self.apply_single_value_arg(call_arg.expr, domain, arg_span)?;
                Ok(true)
            }
            (ParamLabel::Labeled(arg_lbl), ParamLabel::Optional(opt_lbl)) if arg_lbl == opt_lbl => {
                let payload_ty = unwrap_option_arg(self.arena, domain)?;
                let aty = self.check_expr(call_arg.expr, Some(payload_ty))?;
                unify(self.arena, aty, payload_ty, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (ParamLabel::Optional(arg_lbl), ParamLabel::Labeled(param_lbl))
                if arg_lbl == param_lbl =>
            {
                self.emit_warning(
                    arg_span,
                    OcamlWarningNumber::NONOPTIONAL_LABEL,
                    format!("the label {} is not optional.", arg_lbl.as_str()),
                )?;
                let aty = self.check_expr(call_arg.expr, Some(domain))?;
                unify(self.arena, aty, domain, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (ParamLabel::Optional(arg_lbl), ParamLabel::Optional(opt_lbl))
                if arg_lbl == opt_lbl =>
            {
                let aty = self.check_expr(call_arg.expr, Some(domain))?;
                unify(self.arena, aty, domain, UnifyMode::Standard, &site)?;
                Ok(true)
            }
            (
                ParamLabel::Nolabel | ParamLabel::Labeled(_) | ParamLabel::Optional(_),
                ParamLabel::Nolabel | ParamLabel::Labeled(_) | ParamLabel::Optional(_),
            ) => Ok(false),
        }
    }

    /// Unifies an unconstrained [`Ty::Var`] callee directly against a labeled or optional `call_arg`.
    ///
    /// # Arguments
    /// * `cursor` - Unconstrained [`Ty::Var`] callee [`TypeId`].
    /// * `call_arg` - Supplied labeled or optional [`CallArg`].
    /// * `arg_span` - Argument [`SourceSpan`].
    /// * `call_span` - Enclosing call [`SourceSpan`].
    ///
    /// # Returns
    /// Fresh result [`TypeId`] of the synthesized labeled arrow.
    ///
    /// # Errors
    /// Returns [`OlangError`] if an `?opt:` argument does not unify with `'a option`.
    pub(super) fn unify_var_callee_with_labeled_arg(
        &mut self,
        cursor: TypeId,
        call_arg: &CallArg,
        arg_span: SourceSpan,
        call_span: SourceSpan,
    ) -> OlangResult<TypeId> {
        let site = span_to_site(self.source_map, arg_span);
        let arg_ty = self.check_expr(call_arg.expr, None)?;
        let (_, out_ty) = self.arena.fresh_var(self.level);
        let arrow_dom = if matches!(call_arg.label, ParamLabel::Optional(_)) {
            let (_, elem_ty) = self.arena.fresh_var(self.level);
            let opt_dom = self.arena.alloc(Ty::Constr {
                stamp: builtin_stamps::OPTION,
                display_name: String::from("option"),
                args: vec![elem_ty],
            });
            unify(self.arena, arg_ty, opt_dom, UnifyMode::Standard, &site)?;
            opt_dom
        } else {
            arg_ty
        };
        let expected_arrow = self.arena.alloc(Ty::Arrow {
            label: call_arg.label.clone(),
            domain: arrow_dom,
            codomain: out_ty,
        });
        let call_site = span_to_site(self.source_map, call_span);
        unify(
            self.arena,
            cursor,
            expected_arrow,
            UnifyMode::Standard,
            &call_site,
        )?;
        Ok(out_ty)
    }

    /// Reconstructs a residual function arrow wrapping `skipped` parameters around `tail`.
    ///
    /// # Arguments
    /// * `skipped` - Ordered `(ParamLabel, domain_ty)` pairs skipped during commutation.
    /// * `tail` - Remaining codomain [`TypeId`].
    ///
    /// # Returns
    /// Reconstructed [`TypeId`].
    pub(super) fn rebuild_skipped_arrows(
        &mut self,
        skipped: &[(ParamLabel, TypeId)],
        tail: TypeId,
    ) -> TypeId {
        let mut acc = tail;
        for (lbl, dom) in skipped.iter().rev() {
            acc = self.arena.alloc(Ty::Arrow {
                label: lbl.clone(),
                domain: *dom,
                codomain: acc,
            });
        }
        acc
    }

    /// Consumes a `(module M)` argument against an OCaml 5.5 [`Ty::ModArrow`] parameter.
    ///
    /// # Arguments
    /// * `root` - Callee [`TypeId`].
    /// * `param_stamp` - Formal module parameter [`StampId`].
    /// * `sig_id` - Required [`crate::types::SigId`].
    /// * `codomain` - Arrow result [`TypeId`].
    /// * `call_arg` - Supplied [`CallArg`].
    ///
    /// # Returns
    /// Substituted codomain [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] if the argument is not `(module M)` or fails `sig_id` subsumption.
    pub(super) fn consume_mod_arrow_arg(
        &mut self,
        root: TypeId,
        param_stamp: StampId,
        sig_id: crate::types::SigId,
        codomain: TypeId,
        call_arg: &CallArg,
    ) -> OlangResult<TypeId> {
        let arg_span = self.ast.get(call_arg.expr)?.span;
        let (arg_stamp, arg_sig, arg_disp) = if let Expr::PackModule { expr: mod_expr, .. } =
            self.ast.get(call_arg.expr)?.kind.clone()
        {
            check_mod_expr(self, mod_expr)?
        } else {
            let expr_ty = self.check_expr(call_arg.expr, None)?;
            let eroot = self.arena.repr(expr_ty)?;
            let Ty::Package {
                sig_id: pkg_sig,
                constraints,
                sig_name,
            } = self.arena.get(eroot)?.clone()
            else {
                let site = span_to_site(self.source_map, arg_span);
                return Err(site.mismatch(
                    self.arena,
                    root,
                    codomain,
                    "expected (module M) argument for module-dependent parameter",
                ));
            };
            let refined =
                crate::modules::refine_unpacked_package_sig(self.arena, pkg_sig, &constraints)?;
            (self.arena.fresh_stamp(), refined, sig_name)
        };
        let _ = crate::modules::check_sig_subsumption(self, arg_sig, sig_id, arg_span)?;
        let _ = (arg_stamp, arg_disp);
        crate::modules::substitute_mod_arrow_sig_in_ty(
            self.arena,
            codomain,
            Some(sig_id),
            param_stamp,
            arg_sig,
        )
    }

    /// Checks a single call argument against `domain` (handling OCaml 5.5 `Ty::Poly` parameters!).
    ///
    /// # Arguments
    /// * `arg_expr` - Argument [`ExprId`].
    /// * `domain` - Formal parameter [`TypeId`].
    /// * `arg_span` - Argument [`SourceSpan`].
    ///
    /// # Errors
    /// Returns [`OlangError::TypeMismatch`] on incompatibility.
    pub(super) fn apply_single_value_arg(
        &mut self,
        arg_expr: ExprId,
        domain: TypeId,
        arg_span: SourceSpan,
    ) -> OlangResult<()> {
        let dom_root = self.arena.repr(domain)?;
        if let Ty::Poly(scheme) = self.arena.get(dom_root)?.clone() {
            return check_poly_argument(self, arg_expr, &scheme, arg_span);
        }
        let arg_ty = self.check_expr(arg_expr, Some(domain))?;
        let site = span_to_site(self.source_map, arg_span);
        unify(self.arena, arg_ty, domain, UnifyMode::Standard, &site)
    }
}

/// Helper step for reconstructing `Arrow` and `ModArrow` parameter chains.
pub(super) enum ParamArrowStep {
    /// Value parameter step.
    Val {
        /// Parameter label.
        label: ParamLabel,
        /// Domain [`TypeId`].
        dom: TypeId,
    },
    /// OCaml 5.5 module-dependent parameter step.
    Mod {
        /// Optional parameter uppercase name.
        name: Option<UpperIdent>,
        /// Parameter [`StampId`].
        stamp: StampId,
        /// Parameter [`crate::types::SigId`].
        sig_id: crate::types::SigId,
        /// Surface [`olang_types::compiler::ModTypeId`] annotation.
        mod_type_id: olang_types::compiler::ModTypeId,
    },
}

/// Extracts an explicit OCaml 5.5 `(p : 'a. 'a -> 'a)` polytype from a parameter [`PatId`] if present.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `pat_id` - Parameter [`PatId`].
///
/// # Returns
/// `Ok(Some(poly_ty))` if `pat_id` is `Pattern::Constraint` with a `TypeExpr::Poly` annotation.
///
/// # Errors
/// Returns [`OlangError`] on invalid type expressions.
pub(super) fn extract_explicit_poly_param(
    tc: &mut TypeChecker<'_>,
    pat_id: PatId,
) -> OlangResult<Option<TypeId>> {
    if let Pattern::Constraint { ty, .. } = tc.ast.get(pat_id)?.kind
        && matches!(tc.ast.get(ty)?.kind, TypeExpr::Poly { .. })
    {
        return Ok(Some(tc.lower_type_expr(ty)?));
    }
    Ok(None)
}

/// Extracts the GADT return type arguments applied to `owner_stamp` from `ret_ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ret_ty` - Lowered GADT return [`TypeId`].
/// * `owner_stamp` - Expected owning type [`StampId`].
/// * `source_map` - [`SourceMap`].
/// * `span` - Constructor [`SourceSpan`].
///
/// # Returns
/// Vector of return index [`TypeId`]s.
///
/// # Errors
/// Returns [`OlangError::TypeMismatch`] if `ret_ty` does not construct `owner_stamp`.
pub(super) fn extract_gadt_ret_args(
    arena: &TypeArena,
    ret_ty: TypeId,
    owner_stamp: StampId,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<Vec<TypeId>> {
    let root = arena.repr(ret_ty)?;
    if let Ty::Constr { stamp, args, .. } = arena.get(root)?
        && *stamp == owner_stamp
    {
        return Ok(args.clone());
    }
    let loc = source_map.resolve_offset(span.start());
    Err(OlangError::TypeMismatch {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        expected_ty: String::from("owning GADT type constructor"),
        actual_ty: arena.format_type(ret_ty),
        detail: String::from("GADT constructor return type must apply the declared type"),
    })
}

/// Pair of `(universal_vars, existential_vars)` partitioned from a GADT constructor signature.
pub(super) type GadtVarPartition = (Vec<TypeVarId>, Vec<(String, TypeVarId)>);

/// Partitions type variables in `tvenv` into `(universal_vars, existential_vars)` based on `ret_args`.
///
/// Variables appearing anywhere inside `ret_args` are universal; variables absent from `ret_args`
/// are existential witnesses skolemized per pattern match arm!
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `tvenv` - Surface `'a -> TypeId` map collected while lowering the GADT constructor.
/// * `ret_args` - GADT return index [`TypeId`]s.
///
/// # Returns
/// [`GadtVarPartition`] pair.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn partition_gadt_vars(
    arena: &TypeArena,
    tvenv: &BTreeMap<String, TypeId>,
    ret_args: &[TypeId],
) -> OlangResult<GadtVarPartition> {
    let mut ret_var_set = BTreeSet::new();
    let mut visited = BTreeSet::new();
    for &ra in ret_args {
        collect_free_vars(arena, ra, &mut ret_var_set, &mut visited)?;
    }
    let mut univ = Vec::new();
    let mut exist = Vec::new();
    for (name, &vty) in tvenv {
        let root = arena.repr(vty)?;
        if let Ty::Var(vid) = arena.get(root)? {
            if ret_var_set.contains(vid) {
                univ.push(*vid);
            } else {
                exist.push((name.clone(), *vid));
            }
        }
    }
    for vid in ret_var_set {
        if !univ.contains(&vid) {
            univ.push(vid);
        }
    }
    Ok((univ, exist))
}

/// Collects all unbound [`TypeVarId`]s reachable inside `ty`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `out` - Output [`TypeVarId`] set.
/// * `visited` - Cycle guard set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn collect_free_vars(
    arena: &TypeArena,
    ty: TypeId,
    out: &mut BTreeSet<TypeVarId>,
    visited: &mut BTreeSet<TypeId>,
) -> OlangResult<()> {
    let root = arena.repr(ty)?;
    if !visited.insert(root) {
        return Ok(());
    }
    match arena.get(root)? {
        Ty::Var(v) => {
            out.insert(*v);
        }
        Ty::Prim(_) | Ty::Skolem(_) => {}
        Ty::Tuple(items) => {
            for (_, sub) in items {
                collect_free_vars(arena, *sub, out, visited)?;
            }
        }
        Ty::Arrow {
            domain, codomain, ..
        } => {
            collect_free_vars(arena, *domain, out, visited)?;
            collect_free_vars(arena, *codomain, out, visited)?;
        }
        Ty::ModArrow { codomain, .. } => collect_free_vars(arena, *codomain, out, visited)?,
        Ty::Constr { args, .. } => {
            for a in args {
                collect_free_vars(arena, *a, out, visited)?;
            }
        }
        Ty::Poly(s) => collect_free_vars(arena, s.body, out, visited)?,
        Ty::PolyVariant(rid) => {
            let (_, r) = arena.repr_poly_row(*rid)?;
            for spec in r.tags.values() {
                match spec {
                    PolyTagSpec::Nullary => {}
                    PolyTagSpec::Single(p) => collect_free_vars(arena, *p, out, visited)?,
                    PolyTagSpec::Conjunctive { payloads, .. } => {
                        for p in payloads {
                            collect_free_vars(arena, *p, out, visited)?;
                        }
                    }
                }
            }
        }
        Ty::Object(oid) => {
            let (_, r) = arena.repr_obj_row(*oid)?;
            for e in r.methods.values() {
                collect_free_vars(arena, e.ty, out, visited)?;
            }
        }
        Ty::Package { constraints, .. } => {
            for (_, ct) in constraints {
                collect_free_vars(arena, *ct, out, visited)?;
            }
        }
    }
    Ok(())
}

/// Peels up to `max_arrows` outer `Arrow` / `ModArrow` layers to obtain the return codomain [`TypeId`].
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `ty` - Function [`TypeId`].
/// * `max_arrows` - Maximum number of parameter layers to peel.
///
/// # Returns
/// Inner codomain [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn peel_arrow_codomain(
    arena: &TypeArena,
    mut ty: TypeId,
    max_arrows: usize,
) -> OlangResult<TypeId> {
    for _ in 0..max_arrows {
        let root = arena.repr(ty)?;
        if let Ty::Arrow { codomain, .. } | Ty::ModArrow { codomain, .. } = arena.get(root)? {
            ty = *codomain;
        } else {
            break;
        }
    }
    Ok(ty)
}

/// Extracts `'a` from `'a option` when applying a mandatory value argument `~opt:v` to `?opt`.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `opt_ty` - `'a option` [`TypeId`].
///
/// # Returns
/// Inner `'a` [`TypeId`] (or `opt_ty` if not an option constructor).
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn unwrap_option_arg(arena: &TypeArena, opt_ty: TypeId) -> OlangResult<TypeId> {
    let root = arena.repr(opt_ty)?;
    if let Ty::Constr { stamp, args, .. } = arena.get(root)?
        && *stamp == builtin_stamps::OPTION
    {
        return Ok(args.first().copied().unwrap_or(opt_ty));
    }
    Ok(opt_ty)
}

/// Checks whether `ty_opt` resolves to a `[@@unboxed]` single-constructor variant or single-field record.
///
/// # Arguments
/// * `arena` - Elaborated [`TypeArena`].
/// * `ty_opt` - Optional inferred [`TypeId`].
///
/// # Returns
/// `true` iff `ty_opt`'s head nominal declaration carries [`UnboxedFlag::Unboxed`].
pub(super) fn expr_ty_is_unboxed(arena: &TypeArena, ty_opt: Option<TypeId>) -> bool {
    let Some(ty) = ty_opt else {
        return false;
    };
    let peeled = arena.peel_head_type(ty);
    let Ok(Ty::Constr { stamp, .. }) = arena.get(peeled) else {
        return false;
    };
    arena
        .get_type_decl(*stamp)
        .is_some_and(|decl| decl.unboxed == UnboxedFlag::Unboxed)
}
