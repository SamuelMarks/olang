// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Minimal lexical capture free-variable scanner across expressions, patterns, modules, and classes.

use super::root_mod_ident;
use crate::pattern_compile::collect_pattern_vars;
use crate::value_name_str;
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::AttrPayload;
use olang_syntax::ast::CallArg;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::LetOpBinding;
use olang_syntax::ast::LocalDeclItem;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::RecordExprField;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::PatId;
use std::collections::BTreeSet;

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
pub(super) fn scan_apply_free_vars(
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
pub(super) fn scan_pair_free_vars(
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
pub(super) fn scan_labeled_slice_free_vars<L>(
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
pub(super) fn scan_slice_free_vars(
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
pub(super) fn rec_free(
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
pub(super) fn scan_fn_free_vars(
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
pub(super) fn scan_local_item_free_vars(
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
pub(super) fn scan_mod_expr_free_vars(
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
pub(super) fn scan_if_free_vars(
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
pub(super) fn scan_let_op_free_vars(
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
pub(super) fn scan_construct_free_vars(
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
pub(super) fn scan_record_free_vars(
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
pub(super) fn scan_index_free_vars(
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
pub(super) fn scan_for_free_vars(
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
pub(super) fn scan_let_free_vars(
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
pub(super) fn scan_pattern_free_refs(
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
pub(super) fn scan_object_body_free_vars(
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
pub(super) fn scan_class_fields_free_vars(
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
pub(super) fn scan_class_expr_free_vars(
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
