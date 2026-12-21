// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Closure conversion, minimal capture analysis, `~lbl`/`?opt` commutation & defaulting, and `let rec`.
//!
//! Lowers OCaml 5.5.2 functions (including **5.5 polymorphic parameter schemes** and **5.5
//! `(module M : S)` dictionary parameters**), labeled/optional defaults, call-site commutation
//! wrappers, `hloml.make_closure` / `hloml.make_rec_closures`, and constructive `let rec` cycles.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::OlangResult;
use olang_mlir::builder::{
    AttrFlag, FunctionBuilder, FunctionInlinePolicy, FunctionSpec, HlomlCmpPred, HlomlType,
    MlirType, SsaVal, SymbolVisibility,
};
use olang_syntax::ast::{
    AstArena, AttrPayload, CallArg, ConstructorHead, Expr, FuncParam, FunctionExpr, LetBinding,
    LetOpBinding, LocalDeclItem, MatchArm, MatchRhs, ModPath, ParamLabel, Pattern, RecFlag,
    RecordExprField,
};
use olang_types::{
    compiler::{ExprId, LowerIdent, PatId},
    span::{ByteOffset, LineNumber, SourceSpan},
};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::compute_tag_hash_i64;
use crate::{
    LowerCtx, lower_expr,
    module_object_lower::{
        ActiveObjectSelf, ClassDesc, ModValDesc, bind_unpacked_module_with_slots,
        extract_mod_type_slot_names,
    },
    ocmx_lower::{DirectEntryEligibility, TopLevelCapExportFn, ZeroCapFn, resolve_zero_cap_fn},
    pattern_compile::{
        ScrutineeSpec, bind_irrefutable_pattern, bind_pattern_with_sem_ty, collect_pattern_vars,
        compile_value_arms,
    },
    try_lower_builtin_call, value_name_str,
};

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

/// Computes the deterministic sorted list of free value/module identifiers referenced inside `expr_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Root [`ExprId`] to scan.
/// * `bound_init` - Initially bound variable names.
///
/// # Returns
/// Sorted list of free identifier names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub fn collect_free_vars_expr(
    ast: &AstArena,
    expr_id: ExprId,
    bound_init: &BTreeSet<String>,
) -> OlangResult<Vec<String>> {
    let mut free = BTreeSet::new();
    let mut bound = bound_init.clone();
    scan_expr_free_vars(ast, expr_id, &mut bound, &mut free)?;
    Ok(free.into_iter().collect())
}

/// Recursively scans `expr_id` accumulating identifiers not in `bound` into `free`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - [`ExprId`] to scan.
/// * `bound` - Mutable active bound-identifier set.
/// * `free` - Accumulator of free identifiers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(crate) fn scan_expr_free_vars(
    ast: &AstArena,
    expr_id: ExprId,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let node = ast.get(expr_id)?;
    match &node.kind {
        Expr::Ident(q) => {
            rec_free(q.module_path.as_ref(), value_name_str(&q.name), bound, free);
            Ok(())
        }
        Expr::NewInstance(q) => {
            rec_free(
                q.module_path.as_ref(),
                q.name.as_str().to_owned(),
                bound,
                free,
            );
            Ok(())
        }
        Expr::Constant(_)
        | Expr::PolyVariant { arg: None, .. }
        | Expr::Extension {
            payload:
                AttrPayload::Empty
                | AttrPayload::Type(_)
                | AttrPayload::Structure(_)
                | AttrPayload::Signature(_)
                | AttrPayload::Pattern { .. },
            ..
        } => Ok(()),
        Expr::ImmediateObject(obody) => scan_object_body_free_vars(ast, obody, bound, free),
        Expr::PackModule { expr, .. } => scan_mod_expr_free_vars(ast, *expr, bound, free),
        Expr::Let {
            rec_flag,
            bindings,
            body,
        } => scan_let_free_vars(ast, *rec_flag, bindings, *body, bound, free),
        Expr::LetOp {
            let_op,
            first,
            ands,
            body,
        } => scan_let_op_free_vars(ast, let_op, first, ands, *body, bound, free),
        Expr::LetLocalItem { item, body } => {
            scan_local_item_free_vars(ast, item, *body, bound, free)
        }
        Expr::Function(fn_expr) => scan_fn_free_vars(ast, fn_expr, bound, free),
        Expr::Apply { func, args } => scan_apply_free_vars(ast, *func, args, bound, free),
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => {
            scan_expr_free_vars(ast, *scrutinee, bound, free)?;
            scan_arms_free_vars(ast, arms, bound, free)
        }
        Expr::Tuple(items) => scan_labeled_slice_free_vars(ast, items, bound, free),
        Expr::CloneObject(updates) => scan_labeled_slice_free_vars(ast, updates, bound, free),
        Expr::Construct { ctor, arg } => scan_construct_free_vars(ast, ctor, *arg, bound, free),
        Expr::PolyVariant { arg: Some(a), .. }
        | Expr::Field { base: a, .. }
        | Expr::AtomicLoc { base: a, .. }
        | Expr::Constraint { expr: a, .. }
        | Expr::Coerce { expr: a, .. }
        | Expr::SendMethod { recv: a, .. }
        | Expr::SetInstVar { value: a, .. }
        | Expr::Assert(a)
        | Expr::Lazy(a)
        | Expr::Attributed { expr: a, .. }
        | Expr::Extension {
            payload: AttrPayload::Expr(a),
            ..
        } => scan_expr_free_vars(ast, *a, bound, free),
        Expr::Record { base, fields } => scan_record_free_vars(ast, *base, fields, bound, free),
        Expr::SetField { base, value, .. }
        | Expr::Sequence {
            first: base,
            second: value,
        }
        | Expr::While {
            cond: base,
            body: value,
        } => scan_pair_free_vars(ast, *base, *value, bound, free),
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => scan_index_free_vars(ast, *base, indices, *assign, bound, free),
        Expr::Array { elems, .. } => scan_slice_free_vars(ast, elems, bound, free),
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => scan_if_free_vars(ast, *cond, *then_br, *else_br, bound, free),
        Expr::For {
            var,
            start,
            finish,
            body,
            ..
        } => scan_for_free_vars(ast, var.as_ref(), *start, *finish, *body, bound, free),
    }
}

/// Scans `func` and all [`CallArg`] expressions for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `func` - Callee [`ExprId`].
/// * `args` - Call argument slice.
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_apply_free_vars(
    ast: &AstArena,
    func: ExprId,
    args: &[CallArg],
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    scan_expr_free_vars(ast, func, bound, free)?;
    for a in args {
        scan_expr_free_vars(ast, a.expr, bound, free)?;
    }
    Ok(())
}

/// Scans two child [`ExprId`]s sequentially for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `first` - First [`ExprId`].
/// * `second` - Second [`ExprId`].
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_pair_free_vars(
    ast: &AstArena,
    first: ExprId,
    second: ExprId,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    scan_expr_free_vars(ast, first, bound, free)?;
    scan_expr_free_vars(ast, second, bound, free)
}

/// Scans a slice of `(label, ExprId)` pairs for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `_` - Unused label type parameter.
/// * `items` - Slice of `(L, ExprId)` pairs.
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_labeled_slice_free_vars<L>(
    ast: &AstArena,
    items: &[(L, ExprId)],
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for (_, e) in items {
        scan_expr_free_vars(ast, *e, bound, free)?;
    }
    Ok(())
}

/// Scans a slice of [`ExprId`]s for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `elems` - Slice of [`ExprId`]s.
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_slice_free_vars(
    ast: &AstArena,
    elems: &[ExprId],
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &e in elems {
        scan_expr_free_vars(ast, e, bound, free)?;
    }
    Ok(())
}

/// Inserts the root module or unqualified `fallback` identifier into `free` when unbound.
///
/// # Arguments
/// * `mod_path` - Optional qualifying [`ModPath`].
/// * `fallback` - Unqualified identifier string.
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
fn rec_free(
    mod_path: Option<&ModPath>,
    fallback: String,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) {
    let target = mod_path.map_or(fallback, root_mod_ident);
    if !bound.contains(&target) {
        let _ = free.insert(target);
    }
}

/// Scans `fun params -> body` or `function | arms` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `fn_expr` - Surface [`FunctionExpr`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_fn_free_vars(
    ast: &AstArena,
    fn_expr: &FunctionExpr,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match fn_expr {
        FunctionExpr::Fun { params, body, .. } => {
            let mut inner = bound.clone();
            scan_params_free_vars(ast, params, &mut inner, free)?;
            scan_expr_free_vars(ast, *body, &mut inner, free)
        }
        FunctionExpr::Cases(arms) => scan_arms_free_vars(ast, arms, bound, free),
    }
}

/// Scans `let module / exception / open / type ... in body` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `item` - Local declaration item.
/// * `body` - Body [`ExprId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_local_item_free_vars(
    ast: &AstArena,
    item: &LocalDeclItem,
    body: ExprId,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    if let LocalDeclItem::Module(mb) = item {
        scan_mod_expr_free_vars(ast, mb.expr, bound, free)?;
        if let Some(mname) = &mb.name {
            let _ = inner.insert(mname.as_str().to_owned());
        }
    } else if let LocalDeclItem::Open { expr, .. } = item {
        scan_mod_expr_free_vars(ast, *expr, bound, free)?;
    }
    scan_expr_free_vars(ast, body, &mut inner, free)
}

/// Scans a [`olang_types::compiler::ModExprId`] for free module and value identifiers.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `me_id` - Inspected [`olang_types::compiler::ModExprId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_mod_expr_free_vars(
    ast: &AstArena,
    me_id: olang_types::compiler::ModExprId,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(me_id)?.kind {
        olang_syntax::ast::ModExpr::Path(mp) => {
            let r = root_mod_ident(mp);
            if !bound.contains(&r) {
                let _ = free.insert(r);
            }
        }
        olang_syntax::ast::ModExpr::Constraint { expr, .. }
        | olang_syntax::ast::ModExpr::Functor { body: expr, .. } => {
            scan_mod_expr_free_vars(ast, *expr, bound, free)?;
        }
        olang_syntax::ast::ModExpr::Apply { functor, arg } => {
            scan_mod_expr_free_vars(ast, *functor, bound, free)?;
            if let Some(a) = arg {
                scan_mod_expr_free_vars(ast, *a, bound, free)?;
            }
        }
        olang_syntax::ast::ModExpr::Unpack { expr, .. } => {
            let mut inner = bound.clone();
            scan_expr_free_vars(ast, *expr, &mut inner, free)?;
        }
        olang_syntax::ast::ModExpr::Struct(_) | olang_syntax::ast::ModExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Scans `if cond then then_br [else else_br]` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` branch [`ExprId`].
/// * `else_br` - Optional `else` branch [`ExprId`].
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_if_free_vars(
    ast: &AstArena,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    scan_expr_free_vars(ast, cond, bound, free)?;
    scan_expr_free_vars(ast, then_br, bound, free)?;
    if let Some(eb) = else_br {
        scan_expr_free_vars(ast, eb, bound, free)?;
    }
    Ok(())
}

/// Scans `let* p = e1 and* q = e2 in body` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `let_op` - Primary operator name.
/// * `first` - First [`LetOpBinding`].
/// * `ands` - Additional `(and_op, LetOpBinding)` pairs.
/// * `body` - Body [`ExprId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_let_op_free_vars(
    ast: &AstArena,
    let_op: &str,
    first: &LetOpBinding,
    ands: &[(String, LetOpBinding)],
    body: ExprId,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if !bound.contains(let_op) {
        let _ = free.insert(let_op.to_owned());
    }
    scan_expr_free_vars(ast, first.expr, bound, free)?;
    let mut inner = bound.clone();
    collect_pattern_vars(ast, first.pat, &mut inner)?;
    for (and_op, cl) in ands {
        if !bound.contains(and_op) {
            let _ = free.insert(and_op.clone());
        }
        scan_expr_free_vars(ast, cl.expr, bound, free)?;
        collect_pattern_vars(ast, cl.pat, &mut inner)?;
    }
    scan_expr_free_vars(ast, body, &mut inner, free)
}

/// Scans `ConstructorHead` and optional payload [`ExprId`] for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_construct_free_vars(
    ast: &AstArena,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Cons(h, t) => {
            scan_expr_free_vars(ast, *h, bound, free)?;
            scan_expr_free_vars(ast, *t, bound, free)?;
        }
        ConstructorHead::Named(q) => {
            if let Some(mp) = &q.module_path {
                let r = root_mod_ident(mp);
                if !bound.contains(&r) {
                    let _ = free.insert(r);
                }
            } else {
                let _ = free.insert(format!("$exn_stamp${}", q.name.as_str()));
            }
        }
        ConstructorHead::Nil => {}
    }
    if let Some(a) = arg {
        scan_expr_free_vars(ast, a, bound, free)?;
    }
    Ok(())
}

/// Scans record literal or `{ base with ... }` fields (including punned fields) for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - [`RecordExprField`] slice.
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_record_free_vars(
    ast: &AstArena,
    base: Option<ExprId>,
    fields: &[RecordExprField],
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(b) = base {
        scan_expr_free_vars(ast, b, bound, free)?;
    }
    for rf in fields {
        if let Some(v) = rf.value {
            scan_expr_free_vars(ast, v, bound, free)?;
        } else if !bound.contains(rf.field.name.as_str()) {
            let _ = free.insert(rf.field.name.as_str().to_owned());
        }
    }
    Ok(())
}

/// Scans `base.(i) [<- assign]` indexing expressions for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Container [`ExprId`].
/// * `indices` - Index [`ExprId`] slice.
/// * `assign` - Optional assigned [`ExprId`].
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_index_free_vars(
    ast: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    scan_expr_free_vars(ast, base, bound, free)?;
    for &i in indices {
        scan_expr_free_vars(ast, i, bound, free)?;
    }
    if let Some(v) = assign {
        scan_expr_free_vars(ast, v, bound, free)?;
    }
    Ok(())
}

/// Scans `for var = start to/downto finish do body done` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `var` - Optional loop variable [`LowerIdent`].
/// * `start` - Lower bound [`ExprId`].
/// * `finish` - Upper bound [`ExprId`].
/// * `body` - Loop body [`ExprId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_for_free_vars(
    ast: &AstArena,
    var: Option<&LowerIdent>,
    start: ExprId,
    finish: ExprId,
    body: ExprId,
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    scan_expr_free_vars(ast, start, bound, free)?;
    scan_expr_free_vars(ast, finish, bound, free)?;
    let mut inner = bound.clone();
    if let Some(v) = var {
        let _ = inner.insert(v.as_str().to_owned());
    }
    scan_expr_free_vars(ast, body, &mut inner, free)
}

/// Scans `let [rec] bindings in body` for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `rec_flag` - [`RecFlag`].
/// * `bindings` - [`LetBinding`] slice.
/// * `body` - Body [`ExprId`].
/// * `bound` - Enclosing bound set.
/// * `free` - Free variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_let_free_vars(
    ast: &AstArena,
    rec_flag: RecFlag,
    bindings: &[LetBinding],
    body: ExprId,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    if rec_flag == RecFlag::Recursive {
        for b in bindings {
            collect_pattern_vars(ast, b.pat, &mut inner)?;
        }
    }
    for b in bindings {
        let mut rhs_bound = if rec_flag == RecFlag::Recursive {
            inner.clone()
        } else {
            bound.clone()
        };
        scan_params_free_vars(ast, &b.params, &mut rhs_bound, free)?;
        scan_expr_free_vars(ast, b.expr, &mut rhs_bound, free)?;
    }
    if rec_flag == RecFlag::NonRecursive {
        for b in bindings {
            collect_pattern_vars(ast, b.pat, &mut inner)?;
        }
    }
    scan_expr_free_vars(ast, body, &mut inner, free)
}

/// Scans formal [`FuncParam`] default expressions and adds parameter binders into `bound`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `params` - [`FuncParam`] slice.
/// * `bound` - Mutable bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(crate) fn scan_params_free_vars(
    ast: &AstArena,
    params: &[FuncParam],
    bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for p in params {
        match p {
            FuncParam::Val { default, pat, .. } => {
                if let Some(d) = default {
                    scan_expr_free_vars(ast, *d, bound, free)?;
                }
                collect_pattern_vars(ast, *pat, bound)?;
            }
            FuncParam::NewType(_) | FuncParam::Module { name: None, .. } => {}
            FuncParam::Module { name: Some(m), .. } => {
                let _ = bound.insert(m.as_str().to_owned());
            }
        }
    }
    Ok(())
}

/// Scans a pattern for free module roots (`M.Ctor`, `M.(p)`) and dynamic exception stamps (`$exn_stamp$Ctor`).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Inspected [`PatId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_pattern_free_refs(
    ast: &AstArena,
    pat_id: PatId,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::Extension { .. } => {}
        Pattern::Alias { pat, .. }
        | Pattern::PolyVariant { arg: Some(pat), .. }
        | Pattern::Constraint { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat) => scan_pattern_free_refs(ast, *pat, bound, free)?,
        Pattern::Tuple { items, .. } => {
            for (_, sub) in items {
                scan_pattern_free_refs(ast, *sub, bound, free)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            match ctor {
                ConstructorHead::Cons(hd, tl) => {
                    scan_pattern_free_refs(ast, *hd, bound, free)?;
                    scan_pattern_free_refs(ast, *tl, bound, free)?;
                }
                ConstructorHead::Named(q) => {
                    if let Some(mp) = &q.module_path {
                        let r = root_mod_ident(mp);
                        if !bound.contains(&r) {
                            let _ = free.insert(r);
                        }
                    } else {
                        let _ = free.insert(format!("$exn_stamp${}", q.name.as_str()));
                    }
                }
                ConstructorHead::Nil => {}
            }
            if let Some(sub) = arg {
                scan_pattern_free_refs(ast, *sub, bound, free)?;
            }
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(mp) = &rf.field.module_path {
                    let r = root_mod_ident(mp);
                    if !bound.contains(&r) {
                        let _ = free.insert(r);
                    }
                }
                if let Some(sub) = rf.pat {
                    scan_pattern_free_refs(ast, sub, bound, free)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for sub in elems {
                scan_pattern_free_refs(ast, *sub, bound, free)?;
            }
        }
        Pattern::Or {
            left: lhs,
            right: rhs,
        }
        | Pattern::Effect {
            eff_pat: lhs,
            cont_pat: rhs,
        } => {
            scan_pattern_free_refs(ast, *lhs, bound, free)?;
            scan_pattern_free_refs(ast, *rhs, bound, free)?;
        }
        Pattern::Open { module_path, pat } => {
            let r = root_mod_ident(module_path);
            if !bound.contains(&r) {
                let _ = free.insert(r);
            }
            scan_pattern_free_refs(ast, *pat, bound, free)?;
        }
    }
    Ok(())
}

/// Scans an [`olang_syntax::ast::ObjectBody`] (`val`, `method`, `initializer`, `inherit`) for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `obody` - Surface [`olang_syntax::ast::ObjectBody`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_object_body_free_vars(
    ast: &AstArena,
    obody: &olang_syntax::ast::ObjectBody,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut obj_bound = bound.clone();
    if let Some(sp) = obody.self_pat {
        collect_pattern_vars(ast, sp, &mut obj_bound)?;
    }
    scan_class_fields_free_vars(ast, &obody.fields, bound, &mut obj_bound, free)
}

/// Scans [`olang_syntax::ast::ClassField`] items for free variables, recording `val` names in `obj_bound`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `fields` - [`olang_syntax::ast::ClassField`] slice.
/// * `outer_bound` - Bound set before object `self`/ivars (for `val` initializers).
/// * `obj_bound` - Bound set including `self` and declared `val` names.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_class_fields_free_vars(
    ast: &AstArena,
    fields: &[olang_syntax::ast::ClassField],
    outer_bound: &BTreeSet<String>,
    obj_bound: &mut BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    use olang_syntax::ast::ClassField;
    for cf in fields {
        if let ClassField::Val { name, init, .. } = cf {
            if let Some(eid) = init {
                let mut vb = outer_bound.clone();
                scan_expr_free_vars(ast, *eid, &mut vb, free)?;
            }
            let _ = obj_bound.insert(name.as_str().to_owned());
        } else if let ClassField::Attributed { field, .. } = cf {
            scan_class_fields_free_vars(
                ast,
                std::slice::from_ref(field.as_ref()),
                outer_bound,
                obj_bound,
                free,
            )?;
        }
    }
    for cf in fields {
        match cf {
            ClassField::Method {
                params,
                body: Some(bid),
                ..
            } => {
                let mut mb = obj_bound.clone();
                scan_params_free_vars(ast, params, &mut mb, free)?;
                scan_expr_free_vars(ast, *bid, &mut mb, free)?;
            }
            ClassField::Initializer(eid) => {
                let mut ib = obj_bound.clone();
                scan_expr_free_vars(ast, *eid, &mut ib, free)?;
            }
            ClassField::Inherit { class_expr, .. } => {
                scan_class_expr_free_vars(ast, *class_expr, outer_bound, free)?;
            }
            ClassField::Val { .. }
            | ClassField::Method { body: None, .. }
            | ClassField::Attributed { .. }
            | ClassField::Constraint(_, _)
            | ClassField::FloatingAttr(_)
            | ClassField::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Scans a [`olang_types::compiler::ClassExprId`] (`Apply`, `Let`, `Fun`, `Structure`, `Constraint`) for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ce_id` - Inspected [`olang_types::compiler::ClassExprId`].
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn scan_class_expr_free_vars(
    ast: &AstArena,
    ce_id: olang_types::compiler::ClassExprId,
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    use olang_syntax::ast::ClassExpr;
    match &ast.get(ce_id)?.kind {
        ClassExpr::Fun { param, body } => {
            let mut inner = bound.clone();
            scan_params_free_vars(ast, std::slice::from_ref(param), &mut inner, free)?;
            scan_class_expr_free_vars(ast, *body, &inner, free)
        }
        ClassExpr::Constraint { class_expr, .. } => {
            scan_class_expr_free_vars(ast, *class_expr, bound, free)
        }
        ClassExpr::Apply { class_expr, args } => {
            scan_class_expr_free_vars(ast, *class_expr, bound, free)?;
            for ca in args {
                let mut ab = bound.clone();
                scan_expr_free_vars(ast, ca.expr, &mut ab, free)?;
            }
            Ok(())
        }
        ClassExpr::Let {
            rec_flag,
            bindings,
            body,
        } => {
            let mut inner = bound.clone();
            if *rec_flag == RecFlag::Recursive {
                for b in bindings {
                    collect_pattern_vars(ast, b.pat, &mut inner)?;
                }
            }
            for b in bindings {
                let mut rb = if *rec_flag == RecFlag::Recursive {
                    inner.clone()
                } else {
                    bound.clone()
                };
                scan_params_free_vars(ast, &b.params, &mut rb, free)?;
                scan_expr_free_vars(ast, b.expr, &mut rb, free)?;
            }
            if *rec_flag == RecFlag::NonRecursive {
                for b in bindings {
                    collect_pattern_vars(ast, b.pat, &mut inner)?;
                }
            }
            scan_class_expr_free_vars(ast, *body, &inner, free)
        }
        ClassExpr::Structure(obody) => scan_object_body_free_vars(ast, obody, bound, free),
        ClassExpr::Path { path, .. } => {
            rec_free(
                path.module_path.as_ref(),
                path.name.as_str().to_owned(),
                bound,
                free,
            );
            Ok(())
        }
        ClassExpr::Extension { .. } => Ok(()),
    }
}

/// Scans a slice of [`MatchArm`]s for free variables.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arms` - [`MatchArm`] slice.
/// * `bound` - Enclosing bound-variable set.
/// * `free` - Free-variable accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
pub(crate) fn scan_arms_free_vars(
    ast: &AstArena,
    arms: &[MatchArm],
    bound: &BTreeSet<String>,
    free: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for arm in arms {
        scan_pattern_free_refs(ast, arm.pat, bound, free)?;
        let mut inner = bound.clone();
        collect_pattern_vars(ast, arm.pat, &mut inner)?;
        if let Some(g) = arm.guard {
            scan_expr_free_vars(ast, g, &mut inner, free)?;
        }
        if let MatchRhs::Expr(rhs) = arm.rhs {
            scan_expr_free_vars(ast, rhs, &mut inner, free)?;
        }
    }
    Ok(())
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

/// Lowers `let rec b1 and b2` using `hloml.make_rec_closures` for functions and backpatching for constructive cycles.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `bindings` - Recursive [`LetBinding`] slice.
///
/// # Returns
/// Exported variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
fn lower_rec_let_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    bindings: &[LetBinding],
) -> OlangResult<Vec<String>> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Some(tmc_exported) = crate::tmc_lower::try_lower_tmc_rec_group(ctx, fb, bindings)? {
        return Ok(tmc_exported);
    }
    let mut fn_entries: Vec<(String, Vec<FuncParam>, ExprId)> = Vec::new();
    let mut fn_cases_entries: Vec<(String, Vec<MatchArm>)> = Vec::new();
    let mut data_entries: Vec<(String, ExprId)> = Vec::new();

    for b in bindings {
        let name = single_pat_var_name(ctx.ast, b.pat).unwrap_or_else(|| String::from("_rec"));
        if has_runtime_func_params(&b.params) {
            ctx.fn_params
                .insert(name.clone(), extract_param_specs(&b.params));
            fn_entries.push((name, b.params.clone(), b.expr));
        } else {
            let unwrapped_rhs = peel_let_rhs_expr(ctx.ast, b.expr);
            match &ctx.ast.get(unwrapped_rhs)?.kind {
                Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
                    ctx.fn_params
                        .insert(name.clone(), extract_param_specs(params));
                    fn_entries.push((name, params.clone(), *body));
                }
                Expr::Function(FunctionExpr::Cases(arms)) => {
                    fn_cases_entries.push((name, arms.clone()));
                }
                Expr::Ident(_)
                | Expr::Constant(_)
                | Expr::Let { .. }
                | Expr::LetOp { .. }
                | Expr::LetLocalItem { .. }
                | Expr::Apply { .. }
                | Expr::Match { .. }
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
                | Expr::IfThenElse { .. }
                | Expr::Sequence { .. }
                | Expr::While { .. }
                | Expr::For { .. }
                | Expr::Constraint { .. }
                | Expr::Coerce { .. }
                | Expr::SendMethod { .. }
                | Expr::NewInstance(_)
                | Expr::SetInstVar { .. }
                | Expr::CloneObject(_)
                | Expr::ImmediateObject(_)
                | Expr::PackModule { .. }
                | Expr::Assert(_)
                | Expr::Lazy(_)
                | Expr::Extension { .. }
                | Expr::Attributed { .. } => data_entries.push((name, b.expr)),
            }
        }
    }

    let mut exported = Vec::new();
    if !fn_entries.is_empty() || !fn_cases_entries.is_empty() {
        emit_rec_function_group(ctx, fb, &fn_entries, &fn_cases_entries, &mut exported)?;
    }

    let mut placeholders = Vec::with_capacity(data_entries.len());
    for (dname, dexpr) in &data_entries {
        let ph = alloc_cyclic_data_placeholder(ctx, fb, *dexpr)?;
        ctx.val_env.insert(dname.clone(), ph);
        exported.push(dname.clone());
        placeholders.push((ph, *dexpr));
    }
    for (ph, dexpr) in placeholders {
        backpatch_cyclic_data_rhs(ctx, fb, ph, dexpr)?;
    }
    Ok(exported)
}

/// Pre-computed signature metadata for a member of a `let rec` function group.
#[derive(Clone)]
struct RecPeerProto {
    /// Source binding name.
    name: String,
    /// Lifted `func.func` symbol name.
    sym: String,
    /// Ordered leading `?opt` parameter label names.
    leading_opt_labels: Vec<String>,
    /// Concrete semantic parameter [`MlirType`]s for `$unboxed` worker synthesis.
    sem_param_tys: Vec<MlirType>,
    /// Runtime parameter arity (`>= 1`).
    arity: usize,
    /// Lifted return [`MlirType`].
    ret_ty: MlirType,
    /// Direct-entry `.ocmx` and `func.call` eligibility.
    eligibility: DirectEntryEligibility,
}

/// Emits `hloml.make_rec_closures` for a mutually recursive group of `fun` and `function` definitions.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `fn_entries` - `(name, params, body)` slice.
/// * `fn_cases_entries` - `(name, arms)` slice.
/// * `exported` - Output exported variable names.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on body lowering failure.
fn emit_rec_function_group(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    fn_entries: &[(String, Vec<FuncParam>, ExprId)],
    fn_cases_entries: &[(String, Vec<MatchArm>)],
    exported: &mut Vec<String>,
) -> OlangResult<()> {
    let mut peer_names: Vec<String> = fn_entries.iter().map(|(n, _, _)| n.clone()).collect();
    peer_names.extend(fn_cases_entries.iter().map(|(n, _)| n.clone()));
    let peer_set: BTreeSet<String> = peer_names.iter().cloned().collect();

    let mut shared_free = BTreeSet::new();
    for (_, params, body) in fn_entries {
        let mut bset = peer_set.clone();
        scan_params_free_vars(ctx.ast, params, &mut bset, &mut shared_free)?;
        scan_expr_free_vars(ctx.ast, *body, &mut bset, &mut shared_free)?;
    }
    for (_, arms) in fn_cases_entries {
        scan_arms_free_vars(ctx.ast, arms, &peer_set, &mut shared_free)?;
    }

    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut protos = Vec::with_capacity(peer_names.len());
    for (fname, params, body) in fn_entries {
        let sym = ctx.fresh_symbol(&format!("rec_{fname}"));
        let eff_tys = runtime_param_types(params);
        let sem_tys = semantic_param_types(ctx, params);
        let (leading_opt_labels, mut eligibility) = classify_direct_params(params);
        if params.iter().any(|p| matches!(p, FuncParam::Module { .. })) {
            eligibility = DirectEntryEligibility::Ineligible;
        }
        protos.push(RecPeerProto {
            name: fname.clone(),
            sym,
            leading_opt_labels,
            sem_param_tys: sem_tys,
            arity: eff_tys.len(),
            ret_ty: ctx.expr_mlir_type(*body),
            eligibility,
        });
    }
    for (fname, arms) in fn_cases_entries {
        let sym = ctx.fresh_symbol(&format!("rec_cases_{fname}"));
        let sem_scrut_ty = arms
            .iter()
            .find_map(|a| ctx.typed.pat_types.get(&a.pat).copied())
            .map_or(v_ty, |sty| crate::lower_type_id(&ctx.typed.arena, sty));
        let ret_ty = arms
            .iter()
            .find_map(|a| match a.rhs {
                MatchRhs::Expr(eid) => Some(ctx.expr_mlir_type(eid)),
                MatchRhs::RefutationDot => None,
            })
            .unwrap_or(v_ty);
        protos.push(RecPeerProto {
            name: fname.clone(),
            sym,
            leading_opt_labels: Vec::new(),
            sem_param_tys: vec![sem_scrut_ty],
            arity: 1,
            ret_ty,
            eligibility: DirectEntryEligibility::Eligible,
        });
    }

    let saved = SavedScope::capture(ctx, Some(&shared_free));
    let outer_caps = saved.outer_capture_vals();
    let lifted_syms: Vec<String> = protos.iter().map(|p| p.sym.clone()).collect();
    let mut member_specs = Vec::with_capacity(protos.len());
    for ((_, params, body), proto) in fn_entries.iter().zip(protos.iter()) {
        member_specs.push(compile_rec_param_member(
            ctx, &saved, &protos, &proto.sym, params, *body,
        )?);
    }
    for ((_, arms), proto) in fn_cases_entries
        .iter()
        .zip(protos.iter().skip(fn_entries.len()))
    {
        member_specs.push(compile_rec_cases_member(
            ctx,
            &saved,
            &protos,
            &proto.sym,
            proto.ret_ty,
            arms,
        )?);
    }
    saved.restore(ctx);

    let single_direct_rec =
        maybe_register_single_direct_rec(ctx, &protos, &member_specs, &outer_caps);

    let rec_closures = fb.hloml().make_rec_closures(&lifted_syms, &outer_caps);
    for (fname, &cl_val) in peer_names.iter().zip(rec_closures.iter()) {
        ctx.val_env.insert(fname.clone(), cl_val);
        exported.push(fname.clone());
    }
    if let Some((rname, mut z)) = single_direct_rec {
        z.defining_ssa_id = ctx.val_env.get(&rname).map(|v| v.id);
        if ctx.dynamic_scope_depth == 0 && !ctx.active_mod_prefix.is_empty() {
            let qual_key = format!("{}.{rname}", ctx.active_mod_prefix.join("."));
            ctx.nested_zero_cap_fns.insert(qual_key, z.clone());
        }
        ctx.zero_cap_fns.insert(rname, z);
    }
    Ok(())
}

/// Synthesizes and registers a `%self_cl`-free direct helper for eligible single-member `let rec` groups.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `protos` - Group [`RecPeerProto`] descriptors.
/// * `member_specs` - Lifted [`FunctionSpec`]s parallel to `protos`.
/// * `outer_caps` - Captured outer environment values.
///
/// # Returns
/// Optional `(name, ZeroCapFn)` when `%self_cl` does not escape.
fn maybe_register_single_direct_rec(
    ctx: &mut LowerCtx<'_>,
    protos: &[RecPeerProto],
    member_specs: &[FunctionSpec],
    outer_caps: &[SsaVal],
) -> Option<(String, ZeroCapFn)> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        if let ([proto], [rec_spec]) = (protos, member_specs)
            && outer_caps.is_empty()
            && proto.eligibility == DirectEntryEligibility::Eligible
        {
            let direct_sym = format!("{}_direct", proto.sym);
            crate::ocmx_lower::try_synthesize_direct_rec_fn(rec_spec, &direct_sym).map(|dspec| {
                let param_tys = dspec.arg_types.clone();
                let worker_sym = format!("{direct_sym}$unboxed");
                let unboxed_worker = if let Some((worker_spec, wrapper_spec)) =
                    crate::ocmx_lower::try_build_unboxed_worker_spec(
                        &dspec,
                        &worker_sym,
                        &proto.sem_param_tys,
                        SymbolVisibility::Private,
                    ) {
                    let wtys = worker_spec.arg_types.clone();
                    ctx.module_builder.add_function(worker_spec);
                    ctx.module_builder.add_function(wrapper_spec);
                    Some((worker_sym, wtys))
                } else {
                    ctx.module_builder.add_function(dspec);
                    None
                };
                (
                    proto.name.clone(),
                    ZeroCapFn {
                        sym: direct_sym,
                        leading_opt_labels: proto.leading_opt_labels.clone(),
                        semantic_param_tys: proto.sem_param_tys.clone(),
                        param_tys,
                        ret_ty: proto.ret_ty,
                        eligibility: DirectEntryEligibility::Eligible,
                        defining_ssa_id: None,
                        unboxed_worker,
                    },
                )
            })
        } else {
            None
        }
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        if let Some(proto) = protos.first() {
            let _ = &proto.sem_param_tys;
        }
        let _ = (ctx, member_specs, outer_caps);
        None
    }
}

/// Registers mutually recursive [`crate::DirectRecPeer`] entries for the active lifted member body.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `entry` - Lifted function entry block [`SsaVal`] arguments.
fn bind_rec_peers_in_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    entry: &[SsaVal],
) {
    let cursor = saved.captures.len().saturating_add(protos.len());
    let prefix_args: Vec<SsaVal> = entry.iter().take(cursor).copied().collect();
    ctx.rec_peers.clear();
    for (proto, &pv) in protos.iter().zip(entry.iter().skip(saved.captures.len())) {
        ctx.val_env.insert(proto.name.clone(), pv);
        if proto.eligibility == DirectEntryEligibility::Eligible
            && proto.leading_opt_labels.is_empty()
        {
            ctx.rec_peers.insert(
                proto.name.clone(),
                crate::DirectRecPeer {
                    sym: proto.sym.clone(),
                    prefix_args: prefix_args.clone(),
                    arity: proto.arity,
                    ret_ty: proto.ret_ty,
                },
            );
        }
    }
}

/// Compiles one parameterized member function of a `make_rec_closures` group.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `sym` - Pre-minted function symbol name.
/// * `params` - Formal [`FuncParam`]s.
/// * `body_id` - Body [`ExprId`].
///
/// # Returns
/// Completed member [`olang_mlir::builder::FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on lowering failure.
fn compile_rec_param_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    sym: &str,
    params: &[FuncParam],
    body_id: ExprId,
) -> OlangResult<FunctionSpec> {
    let eff_tys = runtime_param_types(params);
    let mut arg_tys: Vec<MlirType> = saved.captures.iter().map(|(_, v)| v.ty).collect();
    for _ in protos {
        arg_tys.push(MlirType::Hloml(HlomlType::Closure));
    }
    arg_tys.extend_from_slice(&eff_tys);

    let ret_ty = ctx.expr_mlir_type(body_id);
    let mut sub_fb = FunctionBuilder::new(sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    let cursor = saved.captures.len().saturating_add(protos.len());
    bind_rec_peers_in_member(ctx, saved, protos, &entry);
    let body_span = ctx.ast.get(body_id)?.span;
    bind_runtime_func_params(ctx, &mut sub_fb, params, &entry, cursor, body_span)?;
    let out = lower_expr(ctx, &mut sub_fb, body_id)?;
    let coerced = sub_fb.hloml().coerce_to(out, ret_ty);
    sub_fb.func_return(&[coerced]);
    let spec = sub_fb.finish();
    ctx.register_finished_fn(spec.clone(), body_span);
    Ok(spec)
}

/// Compiles one `function | arms` member of a `make_rec_closures` group.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `saved` - Shared [`SavedScope`].
/// * `protos` - Pre-computed [`RecPeerProto`] slice.
/// * `sym` - Pre-minted function symbol name.
/// * `ret_ty` - Member return [`MlirType`].
/// * `arms` - [`MatchArm`] slice.
///
/// # Returns
/// Completed member [`olang_mlir::builder::FunctionSpec`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on arm lowering failure.
fn compile_rec_cases_member(
    ctx: &mut LowerCtx<'_>,
    saved: &SavedScope,
    protos: &[RecPeerProto],
    sym: &str,
    ret_ty: MlirType,
    arms: &[MatchArm],
) -> OlangResult<FunctionSpec> {
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = saved.captures.iter().map(|(_, v)| v.ty).collect();
    for _ in protos {
        arg_tys.push(MlirType::Hloml(HlomlType::Closure));
    }
    arg_tys.push(v_ty);
    let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let span = arms.first().map_or(zero_span, |a| a.span);

    let mut sub_fb = FunctionBuilder::new(sym, SymbolVisibility::Private, &arg_tys, &[ret_ty]);
    let entry = sub_fb.entry_args().to_vec();
    saved.enter_sub_fn(ctx, &entry);
    bind_rec_peers_in_member(ctx, saved, protos, &entry);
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
    let spec = sub_fb.finish();
    ctx.register_finished_fn(spec.clone(), span);
    Ok(spec)
}

/// Pre-allocates a dummy heap block matching the shape of a constructive `let rec` data definition.
///
/// # Arguments
/// * `ctx` - [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `expr_id` - Constructive RHS [`ExprId`].
///
/// # Returns
/// Placeholder block [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn alloc_cyclic_data_placeholder(
    ctx: &LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    expr_id: ExprId,
) -> OlangResult<SsaVal> {
    let dummy = fb.hloml().const_int(0);
    let node = ctx.ast.get(expr_id)?;
    match &node.kind {
        Expr::Construct {
            ctor: ConstructorHead::Cons(_, _),
            ..
        } => {
            let z = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(z, &[dummy, dummy]))
        }
        Expr::Tuple(items) => {
            let slots = vec![dummy; items.len().max(1)];
            Ok(fb.hloml().construct_tuple(&slots))
        }
        Expr::Record { fields, .. } => {
            let slots = vec![dummy; fields.len().max(1)];
            Ok(fb.hloml().construct_record(&slots))
        }
        Expr::Construct { .. }
        | Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => {
            let z = fb.hloml().const_int(0);
            Ok(fb.hloml().construct_adt(z, &[dummy]))
        }
    }
}

/// Evaluates the constructive `let rec` RHS and backpatches `placeholder` fields via `hloml.mutate_field`.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `placeholder` - Pre-allocated placeholder [`SsaVal`].
/// * `expr_id` - Constructive RHS [`ExprId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on RHS lowering failure.
fn backpatch_cyclic_data_rhs(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    placeholder: SsaVal,
    expr_id: ExprId,
) -> OlangResult<()> {
    let built = lower_expr(ctx, fb, expr_id)?;
    let slot_count: usize = match &ctx.ast.get(expr_id)?.kind {
        Expr::Construct {
            ctor: ConstructorHead::Cons(_, _),
            ..
        } => 2,
        Expr::Tuple(items) => items.len().max(1),
        Expr::Record { fields, .. } => fields.len().max(1),
        Expr::Construct { .. }
        | Expr::Ident(_)
        | Expr::Constant(_)
        | Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Function(_)
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::PolyVariant { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Constraint { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Lazy(_)
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => 1,
    };
    for pos in 0..slot_count {
        let idx = fb.hloml().const_int(i64::try_from(pos).unwrap_or(0));
        let val = fb
            .hloml()
            .project_field(built, idx, MlirType::Hloml(HlomlType::Val));
        let _ = fb.hloml().mutate_field(placeholder, idx, val);
    }
    Ok(())
}

/// Evaluates `args` in OCaml right-to-left order while returning them in positional call order.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `args` - Call-site [`CallArg`] slice.
///
/// # Returns
/// Evaluated [`SsaVal`]s ordered `0..args.len()`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
pub(crate) fn lower_call_args_rtl(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    args: &[CallArg],
) -> OlangResult<Vec<SsaVal>> {
    let mut rev_vals = Vec::with_capacity(args.len());
    for a in args.iter().rev() {
        rev_vals.push(lower_call_arg_val(ctx, fb, a)?);
    }
    rev_vals.reverse();
    Ok(rev_vals)
}

/// Lowers `func args...` function, method, labeled/optional, or direct recursive peer applications.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `call_expr_id` - Enclosing `Expr::Apply` [`ExprId`].
/// * `func_id` - Callee [`ExprId`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected return [`MlirType`].
///
/// # Returns
/// Application result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on subexpression lowering failure.
pub fn apply_expression(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    call_expr_id: ExprId,
    func_id: ExprId,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    if let Some(direct) = try_lower_builtin_call(ctx, fb, call_expr_id, func_id, args, expected_ty)?
    {
        return Ok(direct);
    }
    let mut unwrapped_func = func_id;
    while let Expr::Attributed { expr, .. }
    | Expr::Constraint { expr, .. }
    | Expr::Coerce { expr, .. } = &ctx.ast.get(unwrapped_func)?.kind
    {
        unwrapped_func = *expr;
    }
    let func_kind = ctx.ast.get(unwrapped_func)?.kind.clone();
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if let Expr::SendMethod { recv, method_name } = func_kind {
        return lower_send_method_application(ctx, fb, recv, &method_name, args, expected_ty);
    }
    if let Expr::Ident(qid) = func_kind
        && let Some(res) = try_lower_ident_application(ctx, fb, func_id, &qid, args, expected_ty)?
    {
        return Ok(res);
    }

    if let Some(sem_specs) = extract_sem_arrow_specs(ctx, func_id) {
        return lower_commuted_application(ctx, fb, func_id, &sem_specs, args, expected_ty);
    }

    if args.iter().all(|a| is_nolabel(&a.label))
        && let Some((root_func_id, combined_args)) =
            try_flatten_nested_closure_apply(ctx, unwrapped_func, args)?
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, &combined_args)?;
        let callee_val = lower_expr(ctx, fb, root_func_id)?;
        return Ok(fb.hloml().apply(callee_val, &arg_vals, expected_ty));
    }

    let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
    let callee_val = lower_expr(ctx, fb, func_id)?;
    Ok(fb.hloml().apply(callee_val, &arg_vals, expected_ty))
}

/// Attempts direct `.ocmx`, recursive-peer, 0-capture, or labeled commutation dispatch for `Expr::Ident` callees.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `func_id` - Callee [`ExprId`].
/// * `qid` - Callee [`olang_syntax::ast::QualIdent`].
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// `Ok(Some(SsaVal))` if handled directly, or `Ok(None)` to fall back to closure application.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
fn try_lower_ident_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    func_id: ExprId,
    qid: &olang_syntax::ast::QualIdent<olang_syntax::ast::ValueName>,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<Option<SsaVal>> {
    let key = value_name_str(&qid.name);
    if let Some(mp) = &qid.module_path {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            return crate::ocmx_lower::try_lower_cross_module_ocmx_call(
                ctx,
                fb,
                mp,
                &key,
                args,
                expected_ty,
            );
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            let _ = mp;
            return Ok(None);
        }
    }
    if let Some(peer) = ctx.rec_peers.get(&key).cloned()
        && args.len() == peer.arity
        && args.iter().all(|a| is_nolabel(&a.label))
        && ctx
            .val_env
            .get(&key)
            .is_some_and(|v| usize::try_from(v.id).unwrap_or(usize::MAX) < peer.prefix_args.len())
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
        let v_ty = MlirType::Hloml(HlomlType::Val);
        let mut full_args =
            Vec::with_capacity(peer.prefix_args.len().saturating_add(arg_vals.len()));
        full_args.extend_from_slice(&peer.prefix_args);
        for av in arg_vals {
            full_args.push(fb.hloml().coerce_to(av, v_ty));
        }
        let raw = fb.func_call(&peer.sym, &full_args, peer.ret_ty);
        return Ok(Some(fb.hloml().coerce_to(raw, expected_ty)));
    }
    if let Some(z) = resolve_zero_cap_fn(ctx, &key).cloned()
        && z.eligibility == DirectEntryEligibility::Eligible
        && args.iter().all(|a| is_nolabel(&a.label))
        && (z.leading_opt_labels.is_empty() && args.len() == z.param_tys.len()
            || !z.leading_opt_labels.is_empty()
                && z.leading_opt_labels.len().saturating_add(args.len()) == z.param_tys.len())
    {
        let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
        let omitted = z.param_tys.len().saturating_sub(arg_vals.len());
        let mut full_vals = Vec::with_capacity(z.param_tys.len());
        for _ in 0..omitted {
            full_vals.push(fb.hloml().const_int(0));
        }
        full_vals.extend(arg_vals);
        let (target_sym, target_ptys) = z
            .unboxed_worker
            .as_ref()
            .map_or((z.sym.as_str(), z.param_tys.as_slice()), |(wsym, wtys)| {
                (wsym.as_str(), wtys.as_slice())
            });
        let mut coerced_args = Vec::with_capacity(full_vals.len());
        for (av, &pty) in full_vals.into_iter().zip(target_ptys.iter()) {
            coerced_args.push(fb.hloml().coerce_to(av, pty));
        }
        let raw = fb.func_call(target_sym, &coerced_args, z.ret_ty);
        return Ok(Some(fb.hloml().coerce_to(raw, expected_ty)));
    }
    if let Some(param_specs) = ctx.fn_params.get(&key).cloned() {
        return lower_commuted_application(ctx, fb, func_id, &param_specs, args, expected_ty)
            .map(Some);
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let shadowed = ctx.val_env.contains_key(&key)
            || ctx
                .active_self
                .as_ref()
                .is_some_and(|s| s.ivar_slots.contains_key(&key));
        if !shadowed && ctx.typed.external_modules.contains_key("Stdlib") {
            return crate::ocmx_lower::try_lower_unit_ocmx_call(
                ctx,
                fb,
                "Stdlib",
                &key,
                args,
                expected_ty,
            );
        }
    }
    Ok(None)
}

/// Flattens chained positional `((f a0) a1) ... ak` applications over a dynamic closure callee into
/// `(f, [a0, a1, ..., ak])` so a single variadic `hloml.apply` is emitted.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `cur_func` - Unwrapped inner callee [`ExprId`].
/// * `outer_args` - Outermost positional [`CallArg`] slice.
///
/// # Returns
/// `Ok(Some((root_callee, combined_args)))` when at least one inner positional closure application was peeled.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid AST handles.
fn try_flatten_nested_closure_apply(
    ctx: &LowerCtx<'_>,
    mut cur_func: ExprId,
    outer_args: &[CallArg],
) -> OlangResult<Option<(ExprId, Vec<CallArg>)>> {
    let mut segments: Vec<Vec<CallArg>> = Vec::new();
    while let Expr::Apply { func, args } = &ctx.ast.get(cur_func)?.kind {
        if args.iter().any(|a| !is_nolabel(&a.label))
            || extract_sem_arrow_specs(ctx, *func).is_some()
        {
            break;
        }
        let mut next = *func;
        while let Expr::Attributed { expr, .. }
        | Expr::Constraint { expr, .. }
        | Expr::Coerce { expr, .. } = &ctx.ast.get(next)?.kind
        {
            next = *expr;
        }
        let can_peel = match &ctx.ast.get(next)?.kind {
            Expr::Apply { .. } => true,
            Expr::Ident(qid) => qid.module_path.as_ref().map_or_else(
                || {
                    let key = value_name_str(&qid.name);
                    ctx.val_env.contains_key(&key)
                        && !ctx.rec_peers.contains_key(&key)
                        && resolve_zero_cap_fn(ctx, &key).is_none()
                },
                |mp| {
                    let flat = crate::format_mod_path_flat(mp);
                    let root = flat.split('.').next().unwrap_or(flat.as_str());
                    ctx.mod_env.contains_key(root)
                },
            ),
            Expr::Constant(_)
            | Expr::Let { .. }
            | Expr::LetOp { .. }
            | Expr::LetLocalItem { .. }
            | Expr::Function(_)
            | Expr::Match { .. }
            | Expr::Try { .. }
            | Expr::Tuple(_)
            | Expr::Construct { .. }
            | Expr::PolyVariant { .. }
            | Expr::Record { .. }
            | Expr::Field { .. }
            | Expr::SetField { .. }
            | Expr::Array { .. }
            | Expr::Index { .. }
            | Expr::AtomicLoc { .. }
            | Expr::IfThenElse { .. }
            | Expr::Sequence { .. }
            | Expr::While { .. }
            | Expr::For { .. }
            | Expr::Constraint { .. }
            | Expr::Coerce { .. }
            | Expr::SendMethod { .. }
            | Expr::NewInstance(_)
            | Expr::SetInstVar { .. }
            | Expr::CloneObject(_)
            | Expr::ImmediateObject(_)
            | Expr::PackModule { .. }
            | Expr::Assert(_)
            | Expr::Lazy(_)
            | Expr::Extension { .. }
            | Expr::Attributed { .. } => false,
        };
        if !can_peel {
            break;
        }
        segments.push(args.clone());
        cur_func = next;
    }
    if segments.is_empty() {
        return Ok(None);
    }
    let mut combined = Vec::new();
    for seg in segments.into_iter().rev() {
        combined.extend(seg);
    }
    combined.extend_from_slice(outer_args);
    Ok(Some((cur_func, combined)))
}

/// Lowers an applied object/super method send (`obj#meth a0 ...`).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `recv` - Receiver [`ExprId`].
/// * `method_name` - Method [`LowerIdent`].
/// * `args` - Call arguments.
/// * `expected_ty` - Result [`MlirType`].
///
/// # Returns
/// Method send result [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on receiver or argument lowering failure.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn lower_send_method_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    recv: ExprId,
    method_name: &LowerIdent,
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let arg_vals = lower_call_args_rtl(ctx, fb, args)?;
    if let Expr::Ident(q) = &ctx.ast.get(recv)?.kind.clone()
        && q.module_path.is_none()
        && let Some(self_ctx) = &ctx.active_self
    {
        let recv_name = value_name_str(&q.name);
        if !ctx.val_env.contains_key(&recv_name) {
            let super_key = format!("{recv_name}#{}", method_name.as_str());
            let tag = fb.hloml().const_int(compute_tag_hash_i64(&super_key));
            return Ok(fb
                .hloml()
                .send_method(self_ctx.self_obj, tag, &arg_vals, expected_ty));
        }
    }
    let recv_val = lower_expr(ctx, fb, recv)?;
    let tag = fb
        .hloml()
        .const_int(compute_tag_hash_i64(method_name.as_str()));
    Ok(fb
        .hloml()
        .send_method(recv_val, tag, &arg_vals, expected_ty))
}

/// Extracts [`ClosureParamSpec`]s from `ctx.typed.expr_types[func_id]` when the callee's semantic
/// arrow signature contains at least one `~lbl` or `?opt` parameter.
///
/// # Arguments
/// * `ctx` - Active [`LowerCtx`].
/// * `func_id` - Callee expression [`ExprId`].
///
/// # Returns
/// Optional [`ClosureParamSpec`] vector when labeled/optional parameters are present.
fn extract_sem_arrow_specs(ctx: &LowerCtx<'_>, func_id: ExprId) -> Option<Vec<ClosureParamSpec>> {
    let mut cur = *ctx.typed.expr_types.get(&func_id)?;
    let mut specs = Vec::new();
    let mut has_labeled_or_opt = false;
    while let Ok(root) = ctx.typed.arena.repr(cur) {
        match ctx.typed.arena.get(root) {
            Ok(olang_sema::types::Ty::Arrow {
                label, codomain, ..
            }) => {
                if !matches!(label, ParamLabel::Nolabel) {
                    has_labeled_or_opt = true;
                }
                let has_def = if matches!(label, ParamLabel::Optional(_)) {
                    AttrFlag::Enabled
                } else {
                    AttrFlag::Disabled
                };
                specs.push(ClosureParamSpec {
                    label: label.clone(),
                    has_default: has_def,
                });
                cur = *codomain;
            }
            Ok(olang_sema::types::Ty::ModArrow { codomain, .. }) => {
                specs.push(ClosureParamSpec {
                    label: ParamLabel::Nolabel,
                    has_default: AttrFlag::Disabled,
                });
                cur = *codomain;
            }
            _ => break,
        }
    }
    has_labeled_or_opt.then_some(specs)
}

/// Lowers a single [`CallArg`] (supporting OCaml 5.5 `(module M)` `PackModule` dictionary arguments).
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `arg` - Call-site [`CallArg`].
///
/// # Returns
/// Evaluated [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on expression lowering failure.
fn lower_call_arg_val(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    arg: &CallArg,
) -> OlangResult<SsaVal> {
    if let Expr::PackModule { expr, sig_ty } = ctx.ast.get(arg.expr)?.kind.clone() {
        return crate::module_object_lower::lower_pack_module_expr(
            ctx,
            fb,
            arg.expr,
            expr,
            sig_ty.as_ref(),
        );
    }
    lower_expr(ctx, fb, arg.expr)
}

/// Commutes `~lbl`/`?opt` call arguments into formal declaration order, synthesizing option/eta wrappers.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `func_id` - Callee [`ExprId`].
/// * `specs` - Formal [`ClosureParamSpec`] slice.
/// * `args` - Call-site [`CallArg`] slice.
/// * `expected_ty` - Expected result [`MlirType`].
///
/// # Returns
/// Application or partial-commutation closure [`SsaVal`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on argument lowering failure.
fn lower_commuted_application(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    func_id: ExprId,
    specs: &[ClosureParamSpec],
    args: &[CallArg],
    expected_ty: MlirType,
) -> OlangResult<SsaVal> {
    let vals = lower_call_args_rtl(ctx, fb, args)?;
    let callee_val = lower_expr(ctx, fb, func_id)?;
    let evaluated: Vec<(ParamLabel, SsaVal)> = args
        .iter()
        .zip(vals)
        .map(|(a, v)| (a.label.clone(), v))
        .collect();
    let mut consumed = BTreeSet::new();

    let has_unlabeled = args.iter().any(|a| is_nolabel(&a.label));
    let mut ordered_slots: Vec<Option<SsaVal>> = Vec::with_capacity(specs.len());

    for pspec in specs {
        let matched = match_call_slot(fb, pspec, &evaluated, &mut consumed, has_unlabeled);
        ordered_slots.push(matched);
    }

    let mut extra_args = Vec::new();
    for (idx, (_, val)) in evaluated.iter().enumerate() {
        if !consumed.contains(&idx) {
            extra_args.push(*val);
        }
    }

    if ordered_slots.iter().all(Option::is_some) {
        let mut call_vals: Vec<SsaVal> = ordered_slots.into_iter().flatten().collect();
        call_vals.extend(extra_args);
        return Ok(fb.hloml().apply(callee_val, &call_vals, expected_ty));
    }

    Ok(synthesize_partial_commutation_closure(
        ctx,
        fb,
        callee_val,
        &ordered_slots,
        expected_ty,
    ))
}

/// Resolves one formal [`ClosureParamSpec`] against unconsumed call-site arguments.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pspec` - Target [`ClosureParamSpec`].
/// * `evaluated` - Evaluated `(ParamLabel, SsaVal)` call arguments.
/// * `consumed` - Mutable set of consumed call-site argument indices.
/// * `has_unlabeled` - Whether any unlabeled argument is present at this call site.
///
/// # Returns
/// `Some(val)` when filled (or defaulted), or `None` when still awaiting partial application.
pub(crate) fn match_call_slot(
    fb: &mut FunctionBuilder,
    pspec: &ClosureParamSpec,
    evaluated: &[(ParamLabel, SsaVal)],
    consumed: &mut BTreeSet<usize>,
    has_unlabeled: bool,
) -> Option<SsaVal> {
    match &pspec.label {
        ParamLabel::Nolabel => {
            let (idx, (_, val)) = evaluated
                .iter()
                .enumerate()
                .find(|(i, (lbl, _))| !consumed.contains(i) && is_nolabel(lbl))?;
            let _ = consumed.insert(idx);
            Some(*val)
        }
        ParamLabel::Labeled(target) => {
            let (idx, (_, val)) = evaluated.iter().enumerate().find(|(i, (lbl, _))| {
                !consumed.contains(i)
                    && match lbl {
                        ParamLabel::Labeled(l) => l.as_str() == target.as_str(),
                        ParamLabel::Nolabel | ParamLabel::Optional(_) => false,
                    }
            })?;
            let _ = consumed.insert(idx);
            Some(*val)
        }
        ParamLabel::Optional(target) => {
            if let Some((idx, (lbl, val))) = evaluated.iter().enumerate().find(|(i, (lbl, _))| {
                !consumed.contains(i)
                    && match lbl {
                        ParamLabel::Labeled(l) | ParamLabel::Optional(l) => {
                            l.as_str() == target.as_str()
                        }
                        ParamLabel::Nolabel => false,
                    }
            }) {
                let _ = consumed.insert(idx);
                let is_labeled = match lbl {
                    ParamLabel::Labeled(_) => true,
                    ParamLabel::Nolabel | ParamLabel::Optional(_) => false,
                };
                if is_labeled {
                    let zero = fb.hloml().const_int(0);
                    return Some(fb.hloml().construct_adt(zero, &[*val]));
                }
                return Some(*val);
            }
            if has_unlabeled {
                let zero = fb.hloml().const_int(0);
                Some(fb.hloml().construct_adt(zero, &[]))
            } else {
                None
            }
        }
    }
}

/// Synthesizes an eta-wrapper closure capturing already-supplied labeled arguments and awaiting missing slots.
///
/// # Arguments
/// * `ctx` - Mutable [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `callee_val` - Callee [`SsaVal`].
/// * `ordered_slots` - Filled (`Some`) and missing (`None`) formal slots.
/// * `expected_ty` - Expected closure [`MlirType`].
///
/// # Returns
/// Eta-commuted `!hloml.closure` [`SsaVal`].
fn synthesize_partial_commutation_closure(
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    callee_val: SsaVal,
    ordered_slots: &[Option<SsaVal>],
    expected_ty: MlirType,
) -> SsaVal {
    let mut captures = vec![callee_val];
    for slot in ordered_slots.iter().flatten() {
        captures.push(*slot);
    }
    let missing_count = ordered_slots.iter().filter(|s| s.is_none()).count().max(1);
    let v_ty = MlirType::Hloml(HlomlType::Val);
    let mut arg_tys: Vec<MlirType> = captures.iter().map(|v| v.ty).collect();
    for _ in 0..missing_count {
        arg_tys.push(v_ty);
    }

    let sym = ctx.fresh_symbol("commute_eta");
    let mut sub_fb = FunctionBuilder::new(&sym, SymbolVisibility::Private, &arg_tys, &[v_ty]);
    let entry = sub_fb.entry_args().to_vec();
    let fn_cap = entry.first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Closure),
    });
    let mut cap_iter = entry.iter().skip(1).copied();
    let mut rem_iter = entry.iter().skip(captures.len()).copied();
    let mut full_args = Vec::with_capacity(ordered_slots.len());
    let fallback_v = SsaVal { id: 0, ty: v_ty };
    for slot in ordered_slots {
        let next_v = if slot.is_some() {
            cap_iter.next().unwrap_or(fallback_v)
        } else {
            rem_iter.next().unwrap_or(fallback_v)
        };
        full_args.push(next_v);
    }
    let res = sub_fb.hloml().apply(fn_cap, &full_args, v_ty);
    sub_fb.func_return(&[res]);
    ctx.module_builder.add_function(sub_fb.finish());

    let arity = i64::try_from(missing_count).unwrap_or(1);
    let cl = fb.hloml().make_closure(&sym, arity, &captures);
    fb.hloml().coerce_to(cl, expected_ty)
}
