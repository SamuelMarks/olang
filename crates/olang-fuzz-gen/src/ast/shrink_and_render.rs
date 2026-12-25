// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! AST subterm shrinking/rebuilding and deterministic OCaml 5.5 expression rendering.

use super::{FuzzExpr, FuzzPat, FuzzTy, GadtShape, PolyVarPayload};

impl FuzzExpr {
    /// Rebuilds `self` replacing its direct child subtrees with `new_children` in [`Self::direct_children`] order.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] preserving static [`FuzzTy`].
    #[must_use]
    pub fn replace_direct_children(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. } => self.clone(),
            Self::FloatToInt(e) => Self::FloatToInt(Box::new(next_or(&mut it, e))),
            Self::BoolNot(e) => Self::BoolNot(Box::new(next_or(&mut it, e))),
            Self::StringLen(e) => Self::StringLen(Box::new(next_or(&mut it, e))),
            Self::TmcListMapSum(e) => Self::TmcListMapSum(Box::new(next_or(&mut it, e))),
            Self::IarrayLen(e) => Self::IarrayLen(Box::new(next_or(&mut it, e))),
            Self::MatchAdt(e) => Self::MatchAdt(Box::new(next_or(&mut it, e))),
            Self::EvalGadt(e) => Self::EvalGadt(Box::new(next_or(&mut it, e))),
            Self::MatchPolyVar(e) => Self::MatchPolyVar(Box::new(next_or(&mut it, e))),
            Self::ObjectLit(e) => Self::ObjectLit(Box::new(next_or(&mut it, e))),
            Self::Lambda {
                param,
                param_ty,
                body,
                ret_ty,
            } => Self::Lambda {
                param: param.clone(),
                param_ty: param_ty.clone(),
                body: Box::new(next_or(&mut it, body)),
                ret_ty: ret_ty.clone(),
            },
            Self::FunctorFirstClassExplicit {
                companion_mod,
                base_expr,
            } => rebuild_functor_explicit_node(companion_mod, base_expr, &mut it),
            Self::EffectPerform { effect, payload } => Self::EffectPerform {
                effect: *effect,
                payload: Box::new(next_or(&mut it, payload)),
            },
            Self::NestedEffectHandler {
                inner_body,
                inner_scale,
                outer_bias,
            } => rebuild_nested_effect_node(inner_body, *inner_scale, *outer_bias, &mut it),
            Self::ShallowEffectBlock {
                payload,
                resume_add,
            } => rebuild_shallow_effect_node(payload, *resume_add, &mut it),
            Self::GadtConstruct(GadtShape::Const(e)) => {
                Self::GadtConstruct(GadtShape::Const(Box::new(next_or(&mut it, e))))
            }
            Self::PolyVarConstruct(payload) => rebuild_poly_var_node(payload, &mut it),
            Self::IntAdd(a, b) => {
                Self::IntAdd(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::FloatAdd(a, b) => {
                Self::FloatAdd(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::TuplePair(a, b) => {
                Self::TuplePair(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::LabeledTuplePair(a, b) => {
                Self::LabeledTuplePair(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            other @ (Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::IarrayLit { .. }
            | Self::AdtConstruct { .. }
            | Self::GadtConstruct(GadtShape::CondAdd { .. })
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::ObjectBumpGet { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.rebuild_multi_child(new_children),
        }
    }

    /// Rebuilds binary-struct, ternary, and container [`FuzzExpr`] variants from `new_children`.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] (or `self.clone()` for leaf/unary variants).
    #[must_use]
    pub fn rebuild_multi_child(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::FormatSprintf {
                int_expr,
                bool_expr,
            } => Self::FormatSprintf {
                int_expr: Box::new(next_or(&mut it, int_expr)),
                bool_expr: Box::new(next_or(&mut it, bool_expr)),
            },
            Self::LetPatIn {
                pat,
                bound,
                used_vars_guard,
                body,
                result_ty,
            } => rebuild_let_pat_node(pat, bound, used_vars_guard, body, result_ty, &mut it),
            Self::ObjectBumpGet { obj, delta } => Self::ObjectBumpGet {
                obj: Box::new(next_or(&mut it, obj)),
                delta: Box::new(next_or(&mut it, delta)),
            },
            Self::Apply { func, arg, ret_ty } => Self::Apply {
                func: Box::new(next_or(&mut it, func)),
                arg: Box::new(next_or(&mut it, arg)),
                ret_ty: ret_ty.clone(),
            },
            Self::IfThenElse {
                cond,
                then_br,
                else_br,
                result_ty,
            } => rebuild_if_node(cond, then_br, else_br, result_ty, &mut it),
            Self::MatchOption {
                scrutinee,
                some_var,
                some_arm,
                none_arm,
                result_ty,
            } => {
                rebuild_match_opt_node(scrutinee, some_var, some_arm, none_arm, result_ty, &mut it)
            }
            Self::GadtConstruct(GadtShape::CondAdd { cond, left, right }) => {
                rebuild_gadt_cond_add_node(cond, left, right, &mut it)
            }
            other @ (Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(..)
            | Self::FloatAdd(..)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::StringLen(_)
            | Self::TuplePair(..)
            | Self::LabeledTuplePair(..)
            | Self::OptionLit { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(GadtShape::Const(_))
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::Lambda { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => {
                other.rebuild_record_or_container(new_children)
            }
        }
    }

    /// Rebuilds record, container, ADT, companion-call, and domain [`FuzzExpr`] variants from `new_children`.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] (or `self.clone()` for other variants).
    #[must_use]
    pub fn rebuild_record_or_container(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::RecordLit {
                tag,
                mut_init,
                atom_init,
            } => Self::RecordLit {
                tag: Box::new(next_or(&mut it, tag)),
                mut_init: Box::new(next_or(&mut it, mut_init)),
                atom_init: Box::new(next_or(&mut it, atom_init)),
            },
            Self::RecordMutateAndAtomicLoc {
                rec_expr,
                mut_delta,
                atom_delta,
            } => rebuild_record_mutate_node(rec_expr, mut_delta, atom_delta, &mut it),
            Self::DomainAtomicGcMarshal {
                init_expr,
                spawn_delta,
                adt_expr,
            } => rebuild_domain_gc_node(init_expr, spawn_delta, adt_expr, &mut it),
            Self::OptionLit { elem_ty, value } => Self::OptionLit {
                elem_ty: elem_ty.clone(),
                value: value.as_ref().map(|v| Box::new(next_or(&mut it, v))),
            },
            Self::ListLit { elem_ty, .. } => Self::ListLit {
                elem_ty: elem_ty.clone(),
                elems: new_children.to_vec(),
            },
            Self::IarrayLit { elem_ty, .. } => Self::IarrayLit {
                elem_ty: elem_ty.clone(),
                elems: new_children.to_vec(),
            },
            Self::AdtConstruct { head, child } => Self::AdtConstruct {
                head: Box::new(next_or(&mut it, head)),
                child: child.as_ref().map(|c| Box::new(next_or(&mut it, c))),
            },
            Self::CompanionSealedCall {
                companion_mod,
                init,
                delta,
                opt_scale,
            } => rebuild_companion_call_node(
                companion_mod,
                init,
                delta,
                opt_scale.as_deref(),
                &mut it,
            ),
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(_, _)
            | Self::FloatAdd(_, _)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(_, _)
            | Self::LabeledTuplePair(_, _)
            | Self::LetPatIn { .. }
            | Self::MatchOption { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLen(_)
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. }
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. } => self.clone(),
        }
    }

    /// Renders this [`FuzzExpr`] into parenthesized, warning-free OCaml 5.5 expression syntax.
    ///
    /// # Returns
    /// Valid OCaml 5.5 expression string of static type `self.ty()`.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::IntLit(n) => format!("({n})"),
            Self::FloatLit(n) => render_float_lit(*n),
            Self::BoolLit(b) => String::from(if *b { "true" } else { "false" }),
            Self::StringLit(s) => format!("{s:?}"),
            Self::Var { name, .. } => name.clone(),
            Self::IntAdd(a, b) => format!("({} + {})", a.render(), b.render()),
            Self::FloatAdd(a, b) => format!("({} +. {})", a.render(), b.render()),
            Self::FloatToInt(e) => format!("(int_of_float {})", e.render()),
            Self::BoolNot(e) => format!("(not {})", e.render()),
            Self::IfThenElse {
                cond,
                then_br,
                else_br,
                ..
            } => render_if_expr(cond, then_br, else_br),
            Self::FormatSprintf {
                int_expr,
                bool_expr,
            } => render_format_sprintf(int_expr, bool_expr),
            Self::StringLen(s) => format!("(String.length {})", s.render()),
            Self::TuplePair(a, b) => format!("({}, {})", a.render(), b.render()),
            Self::LabeledTuplePair(a, b) => format!("(~x:{}, ~y:{})", a.render(), b.render()),
            Self::LetPatIn {
                pat,
                bound,
                used_vars_guard,
                body,
                ..
            } => render_let_pat_in(pat, bound, used_vars_guard, body),
            Self::OptionLit { elem_ty, value } => render_option_lit(elem_ty, value.as_deref()),
            Self::MatchOption {
                scrutinee,
                some_var,
                some_arm,
                none_arm,
                ..
            } => render_match_option(scrutinee, some_var, some_arm, none_arm),
            Self::ListLit { elem_ty, elems } => render_list_or_iarray(elem_ty, elems, "[", "]"),
            Self::TmcListMapSum(lst) => format!("(sum_int_list (tmc_map_inc {}))", lst.render()),
            Self::IarrayLit { elem_ty, elems } => {
                render_list_or_iarray(elem_ty, elems, "[| ", " |]")
            }
            Self::IarrayLen(ia) => format!("(Iarray.length {})", ia.render()),
            other @ (Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. }
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.render_nominal_or_runtime(),
        }
    }

    /// Renders ADT, GADT, record, variant, object, closure, module, effect, and domain [`FuzzExpr`] nodes.
    ///
    /// # Returns
    /// Parenthesized OCaml 5.5 expression string (or `"0"` when called directly on scalar/container nodes).
    #[must_use]
    pub fn render_nominal_or_runtime(&self) -> String {
        match self {
            Self::AdtConstruct { head, child } => child.as_ref().map_or_else(
                || format!("(LeafA {})", head.render()),
                |c| format!("(NodeA ({}, LinkB {}))", head.render(), c.render()),
            ),
            Self::MatchAdt(e) => render_match_adt(e),
            Self::GadtConstruct(GadtShape::Const(v)) => format!("(GInt {})", v.render()),
            Self::GadtConstruct(GadtShape::CondAdd { cond, left, right }) => {
                render_gadt_cond_add(cond, left, right)
            }
            Self::EvalGadt(g) => format!("(eval_gadt {})", g.render()),
            Self::RecordLit {
                tag,
                mut_init,
                atom_init,
            } => render_record_lit(tag, mut_init, atom_init),
            Self::RecordMutateAndAtomicLoc {
                rec_expr,
                mut_delta,
                atom_delta,
            } => render_record_mutate(rec_expr, mut_delta, atom_delta),
            Self::PolyVarConstruct(payload) => render_poly_var_construct(payload),
            Self::MatchPolyVar(pv) => render_match_poly_var(pv),
            Self::ObjectLit(init) => format!(
                "(object val mutable x = {} method get = x method bump d = x <- x + d end)",
                init.render()
            ),
            Self::ObjectBumpGet { obj, delta } => format!(
                "(let o_b = {} in o_b#bump {}; o_b#get)",
                obj.render(),
                delta.render()
            ),
            other @ (Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(..)
            | Self::FloatAdd(..)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(..)
            | Self::LabeledTuplePair(..)
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.render_module_effect_or_domain(),
        }
    }

    /// Renders closure, module, functor, algebraic-effect, and domain [`FuzzExpr`] nodes.
    ///
    /// # Returns
    /// Parenthesized OCaml 5.5 expression string (or `"0"` when called directly on other variants).
    #[must_use]
    pub fn render_module_effect_or_domain(&self) -> String {
        match self {
            Self::Lambda {
                param,
                param_ty,
                body,
                ..
            } => format!(
                "(fun ({param} : {}) -> let _ = {param} in {})",
                param_ty.render_ocaml_type(),
                body.render()
            ),
            Self::Apply { func, arg, .. } => format!("({} {})", func.render(), arg.render()),
            Self::CompanionSealedCall {
                companion_mod,
                init,
                delta,
                opt_scale,
            } => render_companion_call(companion_mod, init, delta, opt_scale.as_deref()),
            Self::FunctorFirstClassExplicit {
                companion_mod,
                base_expr,
            } => format!(
                "(let bv = {} in let module BLoc = struct let base = bv end in let module AInst = {companion_mod}.MakeApp (BLoc) in let module GInst = {companion_mod}.MakeGen (BLoc) () in AInst.out + GInst.out + apply_poly_explicit (fun z -> z) (module BLoc))",
                base_expr.render()
            ),
            Self::EffectPerform { effect, payload } => format!(
                "(Effect.perform ({} {}))",
                effect.constructor_name(),
                payload.render()
            ),
            Self::NestedEffectHandler {
                inner_body,
                inner_scale,
                outer_bias,
            } => format!(
                "(match (match {} with v_in -> v_in | effect (EffInner x_in), k_in -> Effect.Deep.continue k_in (x_in * ({inner_scale}))) with v_out -> v_out | effect (EffOuter y_out), k_out -> Effect.Deep.continue k_out (y_out + ({outer_bias})))",
                inner_body.render()
            ),
            Self::ShallowEffectBlock {
                payload,
                resume_add,
            } => format!("(run_shallow_once {} ({resume_add}))", payload.render()),
            Self::DomainAtomicGcMarshal {
                init_expr,
                spawn_delta,
                adt_expr,
            } => format!(
                "(run_domain_gc_marshal {} {} {})",
                init_expr.render(),
                spawn_delta.render(),
                adt_expr.render()
            ),
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(_, _)
            | Self::FloatAdd(_, _)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(_, _)
            | Self::LabeledTuplePair(_, _)
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. } => String::from("0"),
        }
    }
}

/// Pulls the next child from `it` or clones `fallback` when `it` is exhausted.
///
/// # Arguments
/// * `it` - Slice iterator over replacement children.
/// * `fallback` - Existing child expression retained if `it` has ended.
///
/// # Returns
/// Replacement or fallback [`FuzzExpr`].
fn next_or(it: &mut std::slice::Iter<'_, FuzzExpr>, fallback: &FuzzExpr) -> FuzzExpr {
    it.next().cloned().unwrap_or_else(|| fallback.clone())
}

/// Rebuilds a [`FuzzExpr::FunctorFirstClassExplicit`] node from `it`.
///
/// # Arguments
/// * `companion_mod` - Companion module identifier.
/// * `base_expr` - Fallback base integer expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::FunctorFirstClassExplicit`].
fn rebuild_functor_explicit_node(
    companion_mod: &str,
    base_expr: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::FunctorFirstClassExplicit {
        companion_mod: companion_mod.to_owned(),
        base_expr: Box::new(next_or(it, base_expr)),
    }
}

/// Rebuilds a [`FuzzExpr::NestedEffectHandler`] node from `it`.
///
/// # Arguments
/// * `inner_body` - Fallback inner handler body expression.
/// * `inner_scale` - Multiplier for `EffInner`.
/// * `outer_bias` - Additive bias for forwarded `EffOuter`.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::NestedEffectHandler`].
fn rebuild_nested_effect_node(
    inner_body: &FuzzExpr,
    inner_scale: i32,
    outer_bias: i32,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::NestedEffectHandler {
        inner_body: Box::new(next_or(it, inner_body)),
        inner_scale,
        outer_bias,
    }
}

/// Rebuilds a [`FuzzExpr::ShallowEffectBlock`] node from `it`.
///
/// # Arguments
/// * `payload` - Fallback payload expression.
/// * `resume_add` - Offset added upon shallow continuation resume.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::ShallowEffectBlock`].
fn rebuild_shallow_effect_node(
    payload: &FuzzExpr,
    resume_add: i32,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::ShallowEffectBlock {
        payload: Box::new(next_or(it, payload)),
        resume_add,
    }
}

/// Rebuilds a [`FuzzExpr::PolyVarConstruct`] node from `it`.
///
/// # Arguments
/// * `payload` - Existing [`PolyVarPayload`] variant.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::PolyVarConstruct`].
fn rebuild_poly_var_node(
    payload: &PolyVarPayload,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    match payload {
        PolyVarPayload::AlphaInt(e) => {
            FuzzExpr::PolyVarConstruct(PolyVarPayload::AlphaInt(Box::new(next_or(it, e))))
        }
        PolyVarPayload::BetaBool(e) => {
            FuzzExpr::PolyVarConstruct(PolyVarPayload::BetaBool(Box::new(next_or(it, e))))
        }
    }
}

/// Rebuilds a [`FuzzExpr::LetPatIn`] node from `it`.
///
/// # Arguments
/// * `pat` - Destructuring [`FuzzPat`].
/// * `bound` - Fallback bound expression.
/// * `used_vars_guard` - Unused-variable guard tuple expression.
/// * `body` - Fallback body expression.
/// * `result_ty` - Static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::LetPatIn`].
fn rebuild_let_pat_node(
    pat: &FuzzPat,
    bound: &FuzzExpr,
    used_vars_guard: &str,
    body: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::LetPatIn {
        pat: pat.clone(),
        bound: Box::new(next_or(it, bound)),
        used_vars_guard: used_vars_guard.to_owned(),
        body: Box::new(next_or(it, body)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`FuzzExpr::IfThenElse`] node from `it`.
///
/// # Arguments
/// * `cond` - Fallback condition expression.
/// * `then_br` - Fallback then-branch expression.
/// * `else_br` - Fallback else-branch expression.
/// * `result_ty` - Common static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::IfThenElse`].
fn rebuild_if_node(
    cond: &FuzzExpr,
    then_br: &FuzzExpr,
    else_br: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::IfThenElse {
        cond: Box::new(next_or(it, cond)),
        then_br: Box::new(next_or(it, then_br)),
        else_br: Box::new(next_or(it, else_br)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`FuzzExpr::MatchOption`] node from `it`.
///
/// # Arguments
/// * `scrutinee` - Fallback option scrutinee expression.
/// * `some_var` - `Some` binder variable name.
/// * `some_arm` - Fallback `Some` arm expression.
/// * `none_arm` - Fallback `None` arm expression.
/// * `result_ty` - Static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::MatchOption`].
fn rebuild_match_opt_node(
    scrutinee: &FuzzExpr,
    some_var: &str,
    some_arm: &FuzzExpr,
    none_arm: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::MatchOption {
        scrutinee: Box::new(next_or(it, scrutinee)),
        some_var: some_var.to_owned(),
        some_arm: Box::new(next_or(it, some_arm)),
        none_arm: Box::new(next_or(it, none_arm)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`GadtShape::CondAdd`] [`FuzzExpr::GadtConstruct`] node from `it`.
///
/// # Arguments
/// * `cond` - Fallback boolean condition child.
/// * `left` - Fallback left integer child.
/// * `right` - Fallback right integer child.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::GadtConstruct`].
fn rebuild_gadt_cond_add_node(
    cond: &FuzzExpr,
    left: &FuzzExpr,
    right: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::GadtConstruct(GadtShape::CondAdd {
        cond: Box::new(next_or(it, cond)),
        left: Box::new(next_or(it, left)),
        right: Box::new(next_or(it, right)),
    })
}

/// Rebuilds a [`FuzzExpr::RecordMutateAndAtomicLoc`] node from `it`.
///
/// # Arguments
/// * `rec_expr` - Fallback target record expression.
/// * `mut_delta` - Fallback mutable-field delta expression.
/// * `atom_delta` - Fallback atomic-location delta expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::RecordMutateAndAtomicLoc`].
fn rebuild_record_mutate_node(
    rec_expr: &FuzzExpr,
    mut_delta: &FuzzExpr,
    atom_delta: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::RecordMutateAndAtomicLoc {
        rec_expr: Box::new(next_or(it, rec_expr)),
        mut_delta: Box::new(next_or(it, mut_delta)),
        atom_delta: Box::new(next_or(it, atom_delta)),
    }
}

/// Rebuilds a [`FuzzExpr::DomainAtomicGcMarshal`] node from `it`.
///
/// # Arguments
/// * `init_expr` - Fallback initial atomic integer expression.
/// * `spawn_delta` - Fallback spawned-domain delta expression.
/// * `adt_expr` - Fallback marshaled ADT expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::DomainAtomicGcMarshal`].
fn rebuild_domain_gc_node(
    init_expr: &FuzzExpr,
    spawn_delta: &FuzzExpr,
    adt_expr: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::DomainAtomicGcMarshal {
        init_expr: Box::new(next_or(it, init_expr)),
        spawn_delta: Box::new(next_or(it, spawn_delta)),
        adt_expr: Box::new(next_or(it, adt_expr)),
    }
}

/// Rebuilds a [`FuzzExpr::CompanionSealedCall`] node from `it`.
///
/// # Arguments
/// * `companion_mod` - Companion module name.
/// * `init` - Fallback initial counter expression.
/// * `delta` - Fallback labeled `~delta` expression.
/// * `opt_scale` - Optional fallback `?scale` expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::CompanionSealedCall`].
fn rebuild_companion_call_node(
    companion_mod: &str,
    init: &FuzzExpr,
    delta: &FuzzExpr,
    opt_scale: Option<&FuzzExpr>,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::CompanionSealedCall {
        companion_mod: companion_mod.to_owned(),
        init: Box::new(next_or(it, init)),
        delta: Box::new(next_or(it, delta)),
        opt_scale: opt_scale.map(|sc| Box::new(next_or(it, sc))),
    }
}

/// Renders a [`FuzzExpr::FloatLit`] integer seed into warning-free OCaml `float` syntax.
///
/// # Arguments
/// * `n` - Signed integer seed (`0` renders as `(0.0)`).
///
/// # Returns
/// Parenthesized OCaml `float` expression string.
fn render_float_lit(n: i32) -> String {
    if n == 0 {
        String::from("(0.0)")
    } else {
        format!("(float_of_int ({n}))")
    }
}

/// Renders a [`FuzzExpr::IfThenElse`] conditional into parenthesized OCaml syntax.
///
/// # Arguments
/// * `cond` - Boolean condition expression.
/// * `then_br` - Then-branch expression.
/// * `else_br` - Else-branch expression.
///
/// # Returns
/// Parenthesized OCaml `if ... then ... else ...` expression string.
fn render_if_expr(cond: &FuzzExpr, then_br: &FuzzExpr, else_br: &FuzzExpr) -> String {
    format!(
        "(if {} then {} else {})",
        cond.render(),
        then_br.render(),
        else_br.render()
    )
}

/// Renders a [`FuzzExpr::FormatSprintf`] GADT format call (`Printf.sprintf` + `Format.asprintf`).
///
/// # Arguments
/// * `int_expr` - Integer `%d` argument expression.
/// * `bool_expr` - Boolean `%B` argument expression.
///
/// # Returns
/// Parenthesized OCaml format expression string.
fn render_format_sprintf(int_expr: &FuzzExpr, bool_expr: &FuzzExpr) -> String {
    format!(
        "(Printf.sprintf \"%d:%s\" {} (Format.asprintf \"%B\" {}))",
        int_expr.render(),
        bool_expr.render()
    )
}

/// Renders a [`FuzzExpr::LetPatIn`] destructuring binding with an unused-variable guard.
///
/// # Arguments
/// * `pat` - Destructuring [`FuzzPat`].
/// * `bound` - Bound value expression.
/// * `used_vars_guard` - Guard expression referencing bound identifiers.
/// * `body` - Body expression evaluated in the extended scope.
///
/// # Returns
/// Parenthesized OCaml `let ... in ...` expression string.
fn render_let_pat_in(
    pat: &FuzzPat,
    bound: &FuzzExpr,
    used_vars_guard: &str,
    body: &FuzzExpr,
) -> String {
    format!(
        "(let {} = {} in let _ = {used_vars_guard} in {})",
        pat.render(),
        bound.render(),
        body.render()
    )
}

/// Renders a [`GadtShape::CondAdd`] parameterized `int gadt_expr` constructor expression.
///
/// # Arguments
/// * `cond` - Boolean condition expression wrapped in `GBool`.
/// * `left` - Left integer operand wrapped in `GInt`.
/// * `right` - Right integer operand wrapped in `GInt`.
///
/// # Returns
/// Parenthesized OCaml `GIf` GADT constructor string.
fn render_gadt_cond_add(cond: &FuzzExpr, left: &FuzzExpr, right: &FuzzExpr) -> String {
    format!(
        "(GIf (GBool {}, GAdd (GInt {}, GInt {}), GInt 0))",
        cond.render(),
        left.render(),
        right.render()
    )
}

/// Renders a [`FuzzExpr::RecordLit`] `fuzz_rec` literal expression.
///
/// # Arguments
/// * `tag` - Immutable `tag_id` field expression.
/// * `mut_init` - Initial `mut_acc` field expression.
/// * `atom_init` - Initial `[@atomic]` `atom_cnt` field expression.
///
/// # Returns
/// Parenthesized OCaml `fuzz_rec` literal string.
fn render_record_lit(tag: &FuzzExpr, mut_init: &FuzzExpr, atom_init: &FuzzExpr) -> String {
    format!(
        "({{ tag_id = {}; mut_acc = {}; atom_cnt = {} }})",
        tag.render(),
        mut_init.render(),
        atom_init.render()
    )
}

/// Renders an annotated `'a option` constructor literal.
///
/// # Arguments
/// * `elem_ty` - Element [`FuzzTy`].
/// * `value` - Optional payload expression.
///
/// # Returns
/// Annotated OCaml `Some`/`None` expression string.
fn render_option_lit(elem_ty: &FuzzTy, value: Option<&FuzzExpr>) -> String {
    let annot = FuzzTy::Option(Box::new(elem_ty.clone())).render_ocaml_type();
    value.map_or_else(
        || format!("(None : {annot})"),
        |v| format!("(Some {} : {annot})", v.render()),
    )
}

/// Renders a pattern match over an `'a option` scrutinee using [`FuzzPat`].
///
/// # Arguments
/// * `scrutinee` - Option expression.
/// * `some_var` - Binder name in `Some`.
/// * `some_arm` - `Some` branch expression.
/// * `none_arm` - `None` branch expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_option(
    scrutinee: &FuzzExpr,
    some_var: &str,
    some_arm: &FuzzExpr,
    none_arm: &FuzzExpr,
) -> String {
    let p_some = FuzzPat::OptionSome(some_var.to_owned()).render();
    let p_none = FuzzPat::OptionNone.render();
    format!(
        "(match {} with {p_some} -> (let _ = {some_var} in {}) | {p_none} -> {})",
        scrutinee.render(),
        some_arm.render(),
        none_arm.render()
    )
}

/// Renders an annotated list (`[...]`) or OCaml 5.4 immutable array (`[| ... |]`) literal.
///
/// # Arguments
/// * `elem_ty` - Element [`FuzzTy`].
/// * `elems` - Slice of element expressions.
/// * `open_delim` - Opening delimiter (`"["` or `"[| "`).
/// * `close_delim` - Closing delimiter (`"]"` or `" |]"`).
///
/// # Returns
/// Type-annotated OCaml list or `iarray` literal string.
fn render_list_or_iarray(
    elem_ty: &FuzzTy,
    elems: &[FuzzExpr],
    open_delim: &str,
    close_delim: &str,
) -> String {
    let body = elems
        .iter()
        .map(FuzzExpr::render)
        .collect::<Vec<String>>()
        .join("; ");
    let container_ty = if open_delim == "[" {
        FuzzTy::List(Box::new(elem_ty.clone()))
    } else {
        FuzzTy::Iarray(Box::new(elem_ty.clone()))
    };
    format!(
        "({open_delim}{body}{close_delim} : {})",
        container_ty.render_ocaml_type()
    )
}

/// Renders a pattern match over a mutually recursive `mut_tree_a` expression using [`FuzzPat`].
///
/// # Arguments
/// * `expr` - Target `mut_tree_a` expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_adt(expr: &FuzzExpr) -> String {
    let p_leaf = FuzzPat::AdtLeafA(String::from("va")).render();
    let p_node = FuzzPat::AdtNodeA {
        val_bind: String::from("va"),
        sub_bind: String::from("sb"),
    }
    .render();
    format!(
        "(match {} with {p_leaf} -> va | {p_node} -> va + eval_tree_b sb)",
        expr.render()
    )
}

/// Renders an in-place mutable record update paired with `[%atomic.loc r.atom_cnt]` atomic fetch-and-add.
///
/// # Arguments
/// * `rec_expr` - Target `fuzz_rec` expression.
/// * `mut_delta` - Delta added to `mut_acc`.
/// * `atom_delta` - Delta added via `Atomic.Loc.fetch_and_add`.
///
/// # Returns
/// Parenthesized OCaml expression string.
fn render_record_mutate(
    rec_expr: &FuzzExpr,
    mut_delta: &FuzzExpr,
    atom_delta: &FuzzExpr,
) -> String {
    format!(
        "(let r_m = {} in r_m.mut_acc <- r_m.mut_acc + {}; let prev_a = Atomic.Loc.fetch_and_add [%atomic.loc r_m.atom_cnt] {} in r_m.mut_acc + prev_a + r_m.tag_id + Atomic.Loc.get [%atomic.loc r_m.atom_cnt])",
        rec_expr.render(),
        mut_delta.render(),
        atom_delta.render()
    )
}

/// Renders a type-annotated polymorphic variant constructor expression.
///
/// # Arguments
/// * `payload` - [`PolyVarPayload`] constructor variant.
///
/// # Returns
/// Annotated OCaml polymorphic variant expression string.
fn render_poly_var_construct(payload: &PolyVarPayload) -> String {
    let ty_str = FuzzTy::PolyVariant.render_ocaml_type();
    match payload {
        PolyVarPayload::AlphaInt(n) => format!("(`Alpha {} : {ty_str})", n.render()),
        PolyVarPayload::BetaBool(b) => format!("(`Beta {} : {ty_str})", b.render()),
    }
}

/// Renders a pattern match over `[ `Alpha of int | `Beta of bool ]` using [`FuzzPat`].
///
/// # Arguments
/// * `pv` - Polymorphic variant scrutinee expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_poly_var(pv: &FuzzExpr) -> String {
    let p_a = FuzzPat::PolyAlpha(String::from("pa")).render();
    let p_b = FuzzPat::PolyBeta(String::from("pb")).render();
    format!(
        "(match {} with {p_a} -> pa | {p_b} -> if pb then 1 else 0)",
        pv.render()
    )
}

/// Renders a cross-module `.mli`-sealed call with labeled `~delta` and optional `?scale`.
///
/// # Arguments
/// * `companion_mod` - Companion OCaml module name.
/// * `init` - Seed expression passed to `<Mod>.make`.
/// * `delta` - Labeled `~delta` expression.
/// * `opt_scale` - Optional `?scale` expression.
///
/// # Returns
/// Parenthesized OCaml call expression string.
fn render_companion_call(
    companion_mod: &str,
    init: &FuzzExpr,
    delta: &FuzzExpr,
    opt_scale: Option<&FuzzExpr>,
) -> String {
    opt_scale.map_or_else(
        || {
            format!(
                "(let hc = {companion_mod}.make {} in {companion_mod}.step hc ~delta:{} ())",
                init.render(),
                delta.render()
            )
        },
        |sc| {
            format!(
                "(let hc = {companion_mod}.make {} in {companion_mod}.step hc ~delta:{} ~scale:{} ())",
                init.render(),
                delta.render(),
                sc.render()
            )
        },
    )
}
