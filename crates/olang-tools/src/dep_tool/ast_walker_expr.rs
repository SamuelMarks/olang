// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Local-shadowing-aware AST dependency walker for expressions, local bindings, objects, and classes.

use super::ast_walker::{
    bind_opt_upper, record_opt_mod_path, walk_exception_kind, walk_func_param, walk_mod_expr,
    walk_mod_type, walk_opt_expr, walk_opt_type_expr, walk_pat, walk_type_decl, walk_type_expr,
};
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::ClassSigField;
use olang_syntax::ast::ClassType;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LocalDeclItem;
use olang_syntax::ast::MatchRhs;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ClassTypeId;
use olang_types::compiler::ExprId;
use olang_types::compiler::TypeExprId;
use std::collections::BTreeSet;

/// Walks an [`ExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_id` - Expression handle.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_expr(
    arena: &AstArena,
    expr_id: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(expr_id)?.kind {
        Expr::Ident(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::NewInstance(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Expr::Constant(_) | Expr::PolyVariant { arg: None, .. } | Expr::Extension { .. } => {}
        Expr::Let { bindings, body, .. } => walk_let_expr(arena, bindings, *body, bound, out)?,
        Expr::LetOp {
            first, ands, body, ..
        } => walk_let_op_expr(arena, first, ands, *body, bound, out)?,
        Expr::LetLocalItem { item, body } => walk_local_item(arena, item, *body, bound, out)?,
        Expr::Function(FunctionExpr::Fun {
            params,
            ret_ty,
            body,
        }) => walk_fun_expr(arena, params, *ret_ty, *body, bound, out)?,
        Expr::Function(FunctionExpr::Cases(arms)) => walk_arms(arena, arms, bound, out)?,
        Expr::Apply { func, args } => walk_apply_expr(arena, *func, args, bound, out)?,
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => walk_match_or_try(arena, *scrutinee, arms, bound, out)?,
        Expr::Tuple(items) => walk_labeled_exprs(arena, items, bound, out)?,
        Expr::CloneObject(items) => walk_labeled_exprs(arena, items, bound, out)?,
        Expr::Construct { ctor, arg } => walk_construct_expr(arena, ctor, *arg, bound, out)?,
        Expr::PolyVariant { arg: Some(a), .. }
        | Expr::Assert(a)
        | Expr::Lazy(a)
        | Expr::SendMethod { recv: a, .. }
        | Expr::SetInstVar { value: a, .. }
        | Expr::Attributed { expr: a, .. } => walk_expr(arena, *a, bound, out)?,
        Expr::Record { base, fields } => walk_record_expr(arena, *base, fields, bound, out)?,
        Expr::Field { base, field } | Expr::AtomicLoc { base, field } => {
            walk_field_access(arena, *base, field, None, bound, out)?;
        }
        Expr::SetField { base, field, value } => {
            walk_field_access(arena, *base, field, Some(*value), bound, out)?;
        }
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => walk_index_expr(arena, *base, indices, *assign, bound, out)?,
        Expr::Array { elems, .. } => walk_expr_slice(arena, elems, bound, out)?,
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => walk_if_expr(arena, *cond, *then_br, *else_br, bound, out)?,
        Expr::Sequence { first, second }
        | Expr::While {
            cond: first,
            body: second,
        } => walk_expr_slice(arena, &[*first, *second], bound, out)?,
        Expr::For {
            start,
            finish,
            body,
            ..
        } => walk_expr_slice(arena, &[*start, *finish, *body], bound, out)?,
        Expr::Constraint { expr, ty } => walk_coerce_expr(arena, *expr, None, *ty, bound, out)?,
        Expr::Coerce {
            expr,
            ground,
            target,
        } => walk_coerce_expr(arena, *expr, *ground, *target, bound, out)?,
        Expr::ImmediateObject(ob) => walk_object_body(arena, ob, bound, out)?,
        Expr::PackModule { expr, .. } => walk_mod_expr(arena, *expr, bound, out)?,
    }
    Ok(())
}

/// Walks every [`ExprId`] in `exprs`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `exprs` - Slice of expression handles.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_expr_slice(
    arena: &AstArena,
    exprs: &[ExprId],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &e in exprs {
        walk_expr(arena, e, bound, out)?;
    }
    Ok(())
}

/// Walks `(label, ExprId)` pairs in tuples or `{< ... >}` object-clone expressions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Slice of `(tag, ExprId)` pairs.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_labeled_exprs<T>(
    arena: &AstArena,
    items: &[(T, ExprId)],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for (_, e) in items {
        walk_expr(arena, *e, bound, out)?;
    }
    Ok(())
}

/// Walks `func arg1 ... argN` function application expressions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `func` - Callee [`ExprId`].
/// * `args` - Application argument slice.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_apply_expr(
    arena: &AstArena,
    func: ExprId,
    args: &[olang_syntax::ast::CallArg],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, func, bound, out)?;
    for a in args {
        walk_expr(arena, a.expr, bound, out)?;
    }
    Ok(())
}

/// Walks `match scrutinee with arms` or `try scrutinee with arms`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `scrutinee` - Scrutinee or `try` body [`ExprId`].
/// * `arms` - Match arm slice.
/// * `bound` - Locally bound module names.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_match_or_try(
    arena: &AstArena,
    scrutinee: ExprId,
    arms: &[olang_syntax::ast::MatchArm],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, scrutinee, bound, out)?;
    walk_arms(arena, arms, bound, out)
}

/// Walks `base.field`, `[%atomic.loc base.field]`, or `base.field <- value`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Base [`ExprId`].
/// * `field` - Qualified field identifier.
/// * `rhs` - Optional assigned [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_field_access(
    arena: &AstArena,
    base: ExprId,
    field: &olang_syntax::ast::QualIdent<olang_types::compiler::LowerIdent>,
    rhs: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    record_opt_mod_path(field.module_path.as_ref(), bound, out);
    walk_opt_expr(arena, rhs, bound, out)
}

/// Walks `if cond then then_br [else else_br]`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `cond` - Condition [`ExprId`].
/// * `then_br` - `then` [`ExprId`].
/// * `else_br` - Optional `else` [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_if_expr(
    arena: &AstArena,
    cond: ExprId,
    then_br: ExprId,
    else_br: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, cond, bound, out)?;
    walk_expr(arena, then_br, bound, out)?;
    if let Some(eb) = else_br {
        walk_expr(arena, eb, bound, out)?;
    }
    Ok(())
}

/// Walks `let` / `let rec` value bindings and continuation body.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `bindings` - [`olang_syntax::ast::LetBinding`] slice.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_let_expr(
    arena: &AstArena,
    bindings: &[olang_syntax::ast::LetBinding],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for b in bindings {
        walk_pat(arena, b.pat, &mut inner, out)?;
        for p in &b.params {
            walk_func_param(arena, p, &mut inner, out)?;
        }
        walk_expr(arena, b.expr, &inner, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `let+ ... and+ ... in body` binding operators.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `first` - Head [`olang_syntax::ast::LetOpBinding`].
/// * `ands` - Additional `(op, binding)` clauses.
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_let_op_expr(
    arena: &AstArena,
    first: &olang_syntax::ast::LetOpBinding,
    ands: &[(String, olang_syntax::ast::LetOpBinding)],
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    walk_pat(arena, first.pat, &mut inner, out)?;
    walk_expr(arena, first.expr, bound, out)?;
    for (_, ab) in ands {
        walk_pat(arena, ab.pat, &mut inner, out)?;
        walk_expr(arena, ab.expr, bound, out)?;
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks `fun params [: ret_ty] -> body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `params` - Parameter list.
/// * `ret_ty` - Optional return [`TypeExprId`].
/// * `body` - Body [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_fun_expr(
    arena: &AstArena,
    params: &[FuncParam],
    ret_ty: Option<TypeExprId>,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    for p in params {
        walk_func_param(arena, p, &mut inner, out)?;
    }
    walk_opt_type_expr(arena, ret_ty, &inner, out)?;
    walk_expr(arena, body, &inner, out)
}

/// Walks `(expr [: ground] :> target)` coercions.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr` - Inner [`ExprId`].
/// * `ground` - Optional ground [`TypeExprId`].
/// * `target` - Target [`TypeExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_coerce_expr(
    arena: &AstArena,
    expr: ExprId,
    ground: Option<TypeExprId>,
    target: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, expr, bound, out)?;
    if let Some(g) = ground {
        walk_type_expr(arena, g, bound, out)?;
    }
    walk_type_expr(arena, target, bound, out)
}

/// Walks [`Expr::Construct`] heads and optional payload.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ctor` - [`ConstructorHead`].
/// * `arg` - Optional payload [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_construct_expr(
    arena: &AstArena,
    ctor: &ConstructorHead<ExprId>,
    arg: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match ctor {
        ConstructorHead::Named(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ConstructorHead::Cons(h, t) => {
            walk_expr(arena, *h, bound, out)?;
            walk_expr(arena, *t, bound, out)?;
        }
        ConstructorHead::Nil => {}
    }
    walk_opt_expr(arena, arg, bound, out)
}

/// Walks [`Expr::Record`] base and field initializers.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Optional base record [`ExprId`].
/// * `fields` - Record field list.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_record_expr(
    arena: &AstArena,
    base: Option<ExprId>,
    fields: &[olang_syntax::ast::RecordExprField],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_opt_expr(arena, base, bound, out)?;
    for rf in fields {
        record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
        walk_opt_expr(arena, rf.value, bound, out)?;
    }
    Ok(())
}

/// Walks [`Expr::Index`] base, indices, and optional assignment value.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `base` - Container [`ExprId`].
/// * `indices` - Index expression slice.
/// * `assign` - Optional RHS [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_index_expr(
    arena: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    walk_expr(arena, base, bound, out)?;
    for &i in indices {
        walk_expr(arena, i, bound, out)?;
    }
    if let Some(v) = assign {
        walk_expr(arena, v, bound, out)?;
    }
    Ok(())
}

/// Walks `let <local_item> in body`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `item` - [`LocalDeclItem`].
/// * `body` - Continuation [`ExprId`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_local_item(
    arena: &AstArena,
    item: &LocalDeclItem,
    body: ExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    let mut inner = bound.clone();
    match item {
        LocalDeclItem::Module(mb) => {
            walk_mod_expr(arena, mb.expr, &inner, out)?;
            bind_opt_upper(mb.name.as_ref(), &mut inner);
        }
        LocalDeclItem::Open { expr, .. } => walk_mod_expr(arena, *expr, &inner, out)?,
        LocalDeclItem::Type { decls, .. } => {
            for d in decls {
                walk_type_decl(arena, d, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType {
            sig_ty: Some(st), ..
        } => {
            walk_mod_type(arena, *st, &inner, out)?;
        }
        LocalDeclItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, &inner, out)?,
        LocalDeclItem::Class(cs) => {
            for c in cs {
                walk_class_expr(arena, c.body, &inner, out)?;
            }
        }
        LocalDeclItem::ClassType(cts) => {
            for ct in cts {
                walk_class_type(arena, ct.body, &inner, out)?;
            }
        }
        LocalDeclItem::ModuleType { sig_ty: None, .. } => {}
    }
    walk_expr(arena, body, &inner, out)
}

/// Walks match/function arms collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `arms` - [`olang_syntax::ast::MatchArm`] slice.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_arms(
    arena: &AstArena,
    arms: &[olang_syntax::ast::MatchArm],
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for arm in arms {
        let mut inner = bound.clone();
        walk_pat(arena, arm.pat, &mut inner, out)?;
        if let Some(g) = arm.guard {
            walk_expr(arena, g, &inner, out)?;
        }
        if let MatchRhs::Expr(e) = &arm.rhs {
            walk_expr(arena, *e, &inner, out)?;
        }
    }
    Ok(())
}

/// Walks an [`olang_syntax::ast::ObjectBody`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ob` - [`olang_syntax::ast::ObjectBody`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_object_body(
    arena: &AstArena,
    ob: &olang_syntax::ast::ObjectBody,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for f in &ob.fields {
        walk_class_field(arena, f, bound, out)?;
    }
    Ok(())
}

/// Walks a single [`ClassField`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `field` - [`ClassField`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_class_field(
    arena: &AstArena,
    field: &ClassField,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match field {
        ClassField::Inherit { class_expr, .. } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
        }
        ClassField::Val { ty, init, .. } => {
            walk_opt_type_expr(arena, *ty, bound, out)?;
            walk_opt_expr(arena, *init, bound, out)?;
        }
        ClassField::Method { params, body, .. } => {
            let mut inner = bound.clone();
            for p in params {
                walk_func_param(arena, p, &mut inner, out)?;
            }
            walk_opt_expr(arena, *body, &inner, out)?;
        }
        ClassField::Initializer(e) => walk_expr(arena, *e, bound, out)?,
        ClassField::Constraint(t1, t2) => {
            walk_type_expr(arena, *t1, bound, out)?;
            walk_type_expr(arena, *t2, bound, out)?;
        }
        ClassField::Attributed { field: sub, .. } => walk_class_field(arena, sub, bound, out)?,
        ClassField::FloatingAttr(_) | ClassField::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ClassExprId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ce_id` - Class expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_class_expr(
    arena: &AstArena,
    ce_id: ClassExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ce_id)?.kind {
        ClassExpr::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassExpr::Structure(ob) => walk_object_body(arena, ob, bound, out)?,
        ClassExpr::Fun { param, body } => {
            let mut inner = bound.clone();
            walk_func_param(arena, param, &mut inner, out)?;
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Apply { class_expr, args } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            for a in args {
                walk_expr(arena, a.expr, bound, out)?;
            }
        }
        ClassExpr::Let { bindings, body, .. } => {
            let mut inner = bound.clone();
            for b in bindings {
                walk_pat(arena, b.pat, &mut inner, out)?;
                walk_expr(arena, b.expr, &inner, out)?;
            }
            walk_class_expr(arena, *body, &inner, out)?;
        }
        ClassExpr::Constraint {
            class_expr,
            class_ty,
        } => {
            walk_class_expr(arena, *class_expr, bound, out)?;
            walk_class_type(arena, *class_ty, bound, out)?;
        }
        ClassExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ClassTypeId`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ct_id` - Class-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_class_type(
    arena: &AstArena,
    ct_id: ClassTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ct_id)?.kind {
        ClassType::Path { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &t in args {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ClassType::Signature { self_ty, fields } => {
            walk_opt_type_expr(arena, *self_ty, bound, out)?;
            for f in fields {
                walk_class_sig_field(arena, f, bound, out)?;
            }
        }
        ClassType::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_class_type(arena, *codomain, bound, out)?;
        }
        ClassType::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a single [`ClassSigField`].
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `field` - [`ClassSigField`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_class_sig_field(
    arena: &AstArena,
    field: &ClassSigField,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match field {
        ClassSigField::Inherit(ct) => walk_class_type(arena, *ct, bound, out)?,
        ClassSigField::Val { ty, .. } | ClassSigField::Method { ty, .. } => {
            walk_type_expr(arena, *ty, bound, out)?;
        }
        ClassSigField::Constraint(t1, t2) => {
            walk_type_expr(arena, *t1, bound, out)?;
            walk_type_expr(arena, *t2, bound, out)?;
        }
        ClassSigField::Attributed { field: sub, .. } => {
            walk_class_sig_field(arena, sub, bound, out)?;
        }
        ClassSigField::FloatingAttr(_) | ClassSigField::Extension { .. } => {}
    }
    Ok(())
}
