// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5 constructive `let rec` value-initialization staticness and recursion-safety analysis.

use super::expr_apply::expr_ty_is_unboxed;
use crate::resolve::value_name_key;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::UnboxedFlag;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ClassDecl;
use olang_syntax::ast::ClassExpr;
use olang_syntax::ast::ClassField;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::Expr;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctionExpr;
use olang_syntax::ast::LetBinding;
use olang_syntax::ast::LetOpBinding;
use olang_syntax::ast::LocalDeclItem;
use olang_syntax::ast::MatchArm;
use olang_syntax::ast::MatchRhs;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ObjectBody;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::RecFlag;
use olang_syntax::ast::RecordExprField;
use olang_syntax::ast::StructItem;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::ClassExprId;
use olang_types::compiler::ExprId;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::ModExprId;
use olang_types::compiler::PatId;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// Verifies static constructive safety of `let rec` bindings (`let rec x = x` and `[@@unboxed]`
/// wrappers `let rec x = Wrap x` rejected; `let rec ones = 1 :: ones` allowed).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `bindings` - [`LetBinding`] slice.
/// * `source_map` - [`SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if a non-function `let rec` RHS dereferences a sibling unguarded.
pub(super) fn verify_let_rec_safety(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    bindings: &[LetBinding],
    source_map: &SourceMap,
) -> OlangResult<()> {
    let mut rec_names = BTreeSet::new();
    for b in bindings {
        collect_pat_var_names(ast, b.pat, &mut rec_names)?;
    }
    for b in bindings {
        if !b.params.is_empty() {
            continue;
        }
        if !is_constructive_rec_rhs(ast, arena, expr_types, b.expr, &rec_names)? {
            let loc = source_map.resolve_offset(b.span.start());
            return Err(OlangError::RecursiveModuleUnsafe {
                file: loc.file,
                line: loc.line.get(),
                cycle_summary: String::from(
                    "unguarded recursive value definition in 'let rec' (not a function or contractive constructor)",
                ),
            });
        }
    }
    Ok(())
}

/// Collects all bound value identifier keys introduced anywhere inside `pat_id`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_id` - Root [`PatId`].
/// * `out` - Destination identifier set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn collect_pat_var_names(
    ast: &AstArena,
    pat_id: PatId,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &ast.get(pat_id)?.kind {
        Pattern::Var(v) => {
            out.insert(value_name_key(v));
        }
        Pattern::Alias { pat, alias } => {
            out.insert(alias.as_str().to_owned());
            collect_pat_var_names(ast, *pat, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                collect_pat_var_names(ast, *p, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                collect_pat_var_names(ast, *hd, out)?;
                collect_pat_var_names(ast, *tl, out)?;
            }
            if let Some(a) = arg {
                collect_pat_var_names(ast, *a, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. }
        | Pattern::Constraint { pat: a, .. }
        | Pattern::Attributed { pat: a, .. }
        | Pattern::Lazy(a)
        | Pattern::Exception(a)
        | Pattern::Open { pat: a, .. } => {
            collect_pat_var_names(ast, *a, out)?;
        }
        Pattern::Record { fields, .. } => {
            for rf in fields {
                if let Some(sub) = rf.pat {
                    collect_pat_var_names(ast, sub, out)?;
                } else {
                    out.insert(rf.field.name.as_str().to_owned());
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for e in elems {
                collect_pat_var_names(ast, *e, out)?;
            }
        }
        Pattern::Or { left, right }
        | Pattern::Effect {
            eff_pat: left,
            cont_pat: right,
        } => {
            collect_pat_var_names(ast, *left, out)?;
            collect_pat_var_names(ast, *right, out)?;
        }
        Pattern::Any
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::TypeDispatch(_)
        | Pattern::UnpackModule { .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}

/// Checks whether a parameterless `let rec` RHS is statically constructive (lambda, `lazy`, or
/// contractive boxed constructor/tuple/record; `[@@unboxed]` wrappers are runtime-transparent!).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `expr_id` - Candidate [`ExprId`].
/// * `rec_names` - Names bound in the `let rec` group.
///
/// # Returns
/// `Ok(true)` if constructive or free of `rec_names`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn is_constructive_rec_rhs(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(expr_id)?.kind {
        Expr::Function(_) | Expr::Lazy(_) | Expr::Constant(_) => Ok(true),
        Expr::Constraint { expr, .. } | Expr::Attributed { expr, .. } => {
            is_constructive_rec_rhs(ast, arena, expr_types, *expr, rec_names)
        }
        Expr::Ident(qv) => {
            Ok(!(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name))))
        }
        Expr::Construct { ctor, arg } => {
            is_constructive_construct_rhs(ast, arena, expr_types, (expr_id, *arg), ctor, rec_names)
        }
        Expr::PolyVariant { arg, .. } => arg.map_or(Ok(true), |a| {
            expr_guarded_under_ctor(ast, arena, expr_types, a, rec_names)
        }),
        Expr::Tuple(items) => {
            for (_, e) in items {
                if !expr_guarded_under_ctor(ast, arena, expr_types, *e, rec_names)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Expr::Record { base: None, fields } => {
            let unboxed = if expr_ty_is_unboxed(arena, expr_types.get(&expr_id).copied()) {
                UnboxedFlag::Unboxed
            } else {
                UnboxedFlag::Boxed
            };
            are_record_fields_constructive(ast, arena, expr_types, fields, rec_names, unboxed)
        }
        Expr::Let { .. }
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Apply { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Record { base: Some(_), .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
        | Expr::Sequence { .. }
        | Expr::While { .. }
        | Expr::For { .. }
        | Expr::Coerce { .. }
        | Expr::SendMethod { .. }
        | Expr::NewInstance(_)
        | Expr::SetInstVar { .. }
        | Expr::CloneObject(_)
        | Expr::ImmediateObject(_)
        | Expr::PackModule { .. }
        | Expr::Assert(_)
        | Expr::Extension { .. } => Ok(!expr_mentions_rec(ast, expr_id, rec_names)?),
    }
}

/// Checks whether a variant or `[@@unboxed]` constructor application is a constructive `let rec` RHS.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `construct_node` - Pair `(expr_id, arg)` of the constructor expression and optional payload.
/// * `ctor` - [`ConstructorHead<ExprId>`].
/// * `rec_names` - Names bound in the `let rec` group.
///
/// # Returns
/// `Ok(true)` if the constructor application is statically constructive.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn is_constructive_construct_rhs(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    construct_node: (ExprId, Option<ExprId>),
    ctor: &ConstructorHead<ExprId>,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let (expr_id, arg) = construct_node;
    if let ConstructorHead::Cons(hd, tl) = ctor {
        return Ok(
            expr_guarded_under_ctor(ast, arena, expr_types, *hd, rec_names)?
                && expr_guarded_under_ctor(ast, arena, expr_types, *tl, rec_names)?,
        );
    }
    if expr_ty_is_unboxed(arena, expr_types.get(&expr_id).copied()) {
        return arg.map_or(Ok(true), |a| {
            if let Expr::Record { base: None, fields } = &ast.get(a)?.kind {
                are_record_fields_constructive(
                    ast,
                    arena,
                    expr_types,
                    fields,
                    rec_names,
                    UnboxedFlag::Unboxed,
                )
            } else {
                is_constructive_rec_rhs(ast, arena, expr_types, a, rec_names)
            }
        });
    }
    arg.map_or(Ok(true), |a| {
        expr_guarded_under_ctor(ast, arena, expr_types, a, rec_names)
    })
}

/// Checks whether all field initializers of a record literal satisfy `let rec` constructiveness.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `fields` - [`RecordExprField`] slice.
/// * `rec_names` - Names bound in the `let rec` group.
/// * `unboxed` - Whether the enclosing record or inline-record wrapper is `[@@unboxed]`.
///
/// # Returns
/// `Ok(true)` if every field initializer is constructive (when unboxed) or guarded (when boxed).
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn are_record_fields_constructive(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    fields: &[RecordExprField],
    rec_names: &BTreeSet<String>,
    unboxed: UnboxedFlag,
) -> OlangResult<bool> {
    let is_unboxed = unboxed == UnboxedFlag::Unboxed;
    for rf in fields {
        match rf.value {
            Some(ve) => {
                let ok = if is_unboxed {
                    is_constructive_rec_rhs(ast, arena, expr_types, ve, rec_names)?
                } else {
                    expr_guarded_under_ctor(ast, arena, expr_types, ve, rec_names)?
                };
                if !ok {
                    return Ok(false);
                }
            }
            None if is_unboxed
                && rf.field.module_path.is_none()
                && rec_names.contains(rf.field.name.as_str()) =>
            {
                return Ok(false);
            }
            None => {}
        }
    }
    Ok(true)
}

/// Checks that an expression appearing directly under a contractive constructor does not apply functions to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `expr_types` - Inferred expression [`TypeId`]s.
/// * `expr_id` - Sub-expression [`ExprId`].
/// * `rec_names` - Recursive names.
///
/// # Returns
/// `Ok(true)` if valid under a contractive constructor.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn expr_guarded_under_ctor(
    ast: &AstArena,
    arena: &TypeArena,
    expr_types: &BTreeMap<ExprId, TypeId>,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if matches!(
        ast.get(expr_id)?.kind,
        Expr::Ident(_) | Expr::Constant(_) | Expr::Function(_) | Expr::Lazy(_)
    ) {
        return Ok(true);
    }
    is_constructive_rec_rhs(ast, arena, expr_types, expr_id, rec_names)
}

/// Checks whether `expr_id` references any identifier in `rec_names` (respecting local shadowing).
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `expr_id` - Root [`ExprId`].
/// * `rec_names` - Recursive binding names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn expr_mentions_rec(
    ast: &AstArena,
    expr_id: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if rec_names.is_empty() {
        return Ok(false);
    }
    match &ast.get(expr_id)?.kind {
        Expr::Ident(qv) => {
            Ok(qv.module_path.is_none() && rec_names.contains(&value_name_key(&qv.name)))
        }
        Expr::Constant(_) | Expr::NewInstance(_) | Expr::Extension { .. } => Ok(false),
        Expr::PackModule { expr, .. } => mod_expr_mentions_rec(ast, *expr, rec_names),
        Expr::ImmediateObject(obody) => object_body_mentions_rec(ast, obody, rec_names),
        Expr::LetLocalItem { item, body } => Ok(local_item_mentions_rec(ast, item, rec_names)?
            || expr_mentions_rec(ast, *body, rec_names)?),
        Expr::Apply { func, args } => Ok(expr_mentions_rec(ast, *func, rec_names)?
            || any_expr_mentions_rec(ast, args.iter().map(|a| a.expr), rec_names)?),
        Expr::Sequence { first, second }
        | Expr::SetField {
            base: first,
            value: second,
            ..
        }
        | Expr::While {
            cond: first,
            body: second,
        } => Ok(expr_mentions_rec(ast, *first, rec_names)?
            || expr_mentions_rec(ast, *second, rec_names)?),
        Expr::IfThenElse {
            cond,
            then_br,
            else_br,
        } => Ok(expr_mentions_rec(ast, *cond, rec_names)?
            || expr_mentions_rec(ast, *then_br, rec_names)?
            || match *else_br {
                Some(e) => expr_mentions_rec(ast, e, rec_names)?,
                None => false,
            }),
        Expr::Let {
            rec_flag,
            bindings,
            body,
        } => expr_mentions_rec_in_let(ast, *rec_flag, bindings, *body, rec_names),
        Expr::LetOp {
            first, ands, body, ..
        } => expr_mentions_rec_in_let_op(ast, first, ands, *body, rec_names),
        Expr::Match { scrutinee, arms }
        | Expr::Try {
            body: scrutinee,
            arms,
        } => Ok(expr_mentions_rec(ast, *scrutinee, rec_names)?
            || expr_mentions_rec_in_arms(ast, arms, rec_names)?),
        Expr::Function(FunctionExpr::Fun { params, body, .. }) => {
            expr_mentions_rec_in_fun(ast, params, *body, rec_names)
        }
        Expr::Function(FunctionExpr::Cases(arms)) => {
            expr_mentions_rec_in_arms(ast, arms, rec_names)
        }
        Expr::Tuple(items) => any_expr_mentions_rec(ast, items.iter().map(|(_, e)| *e), rec_names),
        Expr::Array { elems, .. } => any_expr_mentions_rec(ast, elems.iter().copied(), rec_names),
        Expr::CloneObject(updates) => {
            any_expr_mentions_rec(ast, updates.iter().map(|(_, e)| *e), rec_names)
        }
        Expr::Construct { ctor, arg } => {
            if let ConstructorHead::Cons(hd, tl) = ctor {
                Ok(expr_mentions_rec(ast, *hd, rec_names)?
                    || expr_mentions_rec(ast, *tl, rec_names)?)
            } else {
                arg.map_or(Ok(false), |a| expr_mentions_rec(ast, a, rec_names))
            }
        }
        Expr::PolyVariant { arg, .. } => {
            arg.map_or(Ok(false), |a| expr_mentions_rec(ast, a, rec_names))
        }
        Expr::Record { base, fields } => expr_mentions_rec_in_record(ast, *base, fields, rec_names),
        Expr::Field { base: e, .. }
        | Expr::AtomicLoc { base: e, .. }
        | Expr::Constraint { expr: e, .. }
        | Expr::Coerce { expr: e, .. }
        | Expr::SendMethod { recv: e, .. }
        | Expr::SetInstVar { value: e, .. }
        | Expr::Assert(e)
        | Expr::Lazy(e)
        | Expr::Attributed { expr: e, .. } => expr_mentions_rec(ast, *e, rec_names),
        Expr::Index {
            base,
            indices,
            assign,
            ..
        } => expr_mentions_rec_in_index(ast, *base, indices, *assign, rec_names),
        Expr::For {
            var,
            start,
            finish,
            body,
            ..
        } => expr_mentions_rec_in_for(ast, var.as_ref(), (*start, *finish, *body), rec_names),
    }
}

/// Checks whether a [`LocalDeclItem`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `item` - [`LocalDeclItem`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `item` mentions any name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn local_item_mentions_rec(
    ast: &AstArena,
    item: &LocalDeclItem,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match item {
        LocalDeclItem::Module(mb) => mod_expr_mentions_rec(ast, mb.expr, rec_names),
        LocalDeclItem::Open { expr, .. } => mod_expr_mentions_rec(ast, *expr, rec_names),
        LocalDeclItem::Class(cdecls) => {
            for cd in cdecls {
                if class_decl_mentions_rec(ast, cd, rec_names)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        LocalDeclItem::Type { .. }
        | LocalDeclItem::ModuleType { .. }
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Exception(_) => Ok(false),
    }
}

/// Checks whether a [`ModExprId`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `me_id` - [`ModExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `me_id` mentions any unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn mod_expr_mentions_rec(
    ast: &AstArena,
    me_id: ModExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(me_id)?.kind {
        ModExpr::Path(_) | ModExpr::Extension { .. } => Ok(false),
        ModExpr::Functor { body, .. } | ModExpr::Constraint { expr: body, .. } => {
            mod_expr_mentions_rec(ast, *body, rec_names)
        }
        ModExpr::Apply { functor, arg } => Ok(mod_expr_mentions_rec(ast, *functor, rec_names)?
            || match arg {
                Some(a) => mod_expr_mentions_rec(ast, *a, rec_names)?,
                None => false,
            }),
        ModExpr::Unpack { expr, .. } => expr_mentions_rec(ast, *expr, rec_names),
        ModExpr::Struct(items) => struct_items_mention_rec(ast, items, rec_names),
    }
}

/// Checks whether a structure item sequence mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `items` - Slice of [`olang_types::compiler::StructItemId`]s.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any item mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn struct_items_mention_rec(
    ast: &AstArena,
    items: &[olang_types::compiler::StructItemId],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    for &it in items {
        if active.is_empty() {
            return Ok(false);
        }
        match &ast.get(it)?.kind {
            StructItem::Eval(e) => {
                if expr_mentions_rec(ast, *e, &active)? {
                    return Ok(true);
                }
            }
            StructItem::Value {
                rec_flag, bindings, ..
            } => {
                let mut bound = BTreeSet::new();
                for b in bindings {
                    collect_pat_var_names(ast, b.pat, &mut bound)?;
                }
                if *rec_flag == RecFlag::Recursive {
                    for k in &bound {
                        active.remove(k);
                    }
                }
                for b in bindings {
                    let mut pvars = BTreeSet::new();
                    for p in &b.params {
                        if let FuncParam::Val { pat, .. } = p {
                            collect_pat_var_names(ast, *pat, &mut pvars)?;
                        }
                    }
                    let sub: BTreeSet<String> = active.difference(&pvars).cloned().collect();
                    if expr_mentions_rec(ast, b.expr, &sub)? {
                        return Ok(true);
                    }
                }
                if *rec_flag == RecFlag::NonRecursive {
                    for k in &bound {
                        active.remove(k);
                    }
                }
            }
            StructItem::Module(mb) => {
                if mod_expr_mentions_rec(ast, mb.expr, &active)? {
                    return Ok(true);
                }
            }
            StructItem::RecModule(rbs) => {
                for rb in rbs {
                    if mod_expr_mentions_rec(ast, rb.expr, &active)? {
                        return Ok(true);
                    }
                }
            }
            StructItem::Include(me) | StructItem::Open { expr: me, .. } => {
                if mod_expr_mentions_rec(ast, *me, &active)? {
                    return Ok(true);
                }
            }
            StructItem::Class(cdecls) => {
                for cd in cdecls {
                    if class_decl_mentions_rec(ast, cd, &active)? {
                        return Ok(true);
                    }
                }
            }
            StructItem::External(_)
            | StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::ModuleType { .. }
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(false)
}

/// Checks whether a [`ClassDecl`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `cd` - [`ClassDecl`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `cd` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn class_decl_mentions_rec(
    ast: &AstArena,
    cd: &ClassDecl,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    for p in &cd.term_params {
        if let FuncParam::Val { pat, default, .. } = p {
            if let Some(def_e) = default
                && expr_mentions_rec(ast, *def_e, &active)?
            {
                return Ok(true);
            }
            let mut pvars = BTreeSet::new();
            collect_pat_var_names(ast, *pat, &mut pvars)?;
            for k in pvars {
                active.remove(&k);
            }
        }
    }
    class_expr_mentions_rec(ast, cd.body, &active)
}

/// Checks whether a [`ClassExprId`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `ce_id` - [`ClassExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `ce_id` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn class_expr_mentions_rec(
    ast: &AstArena,
    ce_id: ClassExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match &ast.get(ce_id)?.kind {
        ClassExpr::Path { .. } | ClassExpr::Extension { .. } => Ok(false),
        ClassExpr::Structure(obody) => object_body_mentions_rec(ast, obody, rec_names),
        ClassExpr::Constraint { class_expr, .. } => {
            class_expr_mentions_rec(ast, *class_expr, rec_names)
        }
        ClassExpr::Apply { class_expr, args } => {
            Ok(class_expr_mentions_rec(ast, *class_expr, rec_names)?
                || any_expr_mentions_rec(ast, args.iter().map(|a| a.expr), rec_names)?)
        }
        ClassExpr::Fun { param, body } => {
            let mut active = rec_names.clone();
            if let FuncParam::Val { pat, default, .. } = param {
                if let Some(def_e) = default
                    && expr_mentions_rec(ast, *def_e, &active)?
                {
                    return Ok(true);
                }
                let mut pvars = BTreeSet::new();
                collect_pat_var_names(ast, *pat, &mut pvars)?;
                for k in pvars {
                    active.remove(&k);
                }
            }
            class_expr_mentions_rec(ast, *body, &active)
        }
        ClassExpr::Let {
            rec_flag,
            bindings,
            body,
        } => {
            let mut shadowed = BTreeSet::new();
            for b in bindings {
                collect_pat_var_names(ast, b.pat, &mut shadowed)?;
            }
            let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
            let rhs_names = if *rec_flag == RecFlag::Recursive {
                &filtered
            } else {
                rec_names
            };
            for b in bindings {
                let mut pvars = BTreeSet::new();
                for p in &b.params {
                    if let FuncParam::Val { pat, .. } = p {
                        collect_pat_var_names(ast, *pat, &mut pvars)?;
                    }
                }
                let sub: BTreeSet<String> = rhs_names.difference(&pvars).cloned().collect();
                if expr_mentions_rec(ast, b.expr, &sub)? {
                    return Ok(true);
                }
            }
            class_expr_mentions_rec(ast, *body, &filtered)
        }
    }
}

/// Checks whether an immediate [`ObjectBody`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `obody` - [`ObjectBody`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any field or initializer mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn object_body_mentions_rec(
    ast: &AstArena,
    obody: &ObjectBody,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut active = rec_names.clone();
    if let Some(sp) = obody.self_pat {
        let mut svars = BTreeSet::new();
        collect_pat_var_names(ast, sp, &mut svars)?;
        for k in svars {
            active.remove(&k);
        }
    }
    for f in &obody.fields {
        if class_field_mentions_rec(ast, f, &active)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks whether a [`ClassField`] mentions any unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `field` - [`ClassField`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if `field` mentions an unshadowed name in `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid AST handles.
pub(super) fn class_field_mentions_rec(
    ast: &AstArena,
    field: &ClassField,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    match field {
        ClassField::Inherit { class_expr, .. } => {
            class_expr_mentions_rec(ast, *class_expr, rec_names)
        }
        ClassField::Val { init: Some(e), .. } | ClassField::Initializer(e) => {
            expr_mentions_rec(ast, *e, rec_names)
        }
        ClassField::Method {
            params,
            body: Some(e),
            ..
        } => expr_mentions_rec_in_fun(ast, params, *e, rec_names),
        ClassField::Attributed { field: sub, .. } => class_field_mentions_rec(ast, sub, rec_names),
        ClassField::Val { init: None, .. }
        | ClassField::Method { body: None, .. }
        | ClassField::Constraint(..)
        | ClassField::FloatingAttr(_)
        | ClassField::Extension { .. } => Ok(false),
    }
}

/// Returns `Ok(true)` if an indexing/slice assignment expression mentions any recursive binding.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Indexed container [`ExprId`].
/// * `indices` - Index operand [`ExprId`]s.
/// * `assign` - Optional RHS [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any sub-expression mentions an unshadowed identifier in `rec_names`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_index(
    ast: &AstArena,
    base: ExprId,
    indices: &[ExprId],
    assign: Option<ExprId>,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    Ok(expr_mentions_rec(ast, base, rec_names)?
        || any_expr_mentions_rec(ast, indices.iter().copied(), rec_names)?
        || match assign {
            Some(a) => expr_mentions_rec(ast, a, rec_names)?,
            None => false,
        })
}

/// Returns `Ok(true)` if any expression in `exprs` mentions an unshadowed identifier in `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `exprs` - Iterator of [`ExprId`]s.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any element mentions `rec_names`.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn any_expr_mentions_rec<I: IntoIterator<Item = ExprId>>(
    ast: &AstArena,
    exprs: I,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    for e in exprs {
        if expr_mentions_rec(ast, e, rec_names)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `let` bindings and continuation body for references to `rec_names`, accounting for shadowing.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `rec_flag` - `Recursive` vs `NonRecursive`.
/// * `bindings` - [`LetBinding`] slice.
/// * `body` - Continuation [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed name in `rec_names` is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_let(
    ast: &AstArena,
    rec_flag: RecFlag,
    bindings: &[LetBinding],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut shadowed = BTreeSet::new();
    for b in bindings {
        collect_pat_var_names(ast, b.pat, &mut shadowed)?;
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    let rhs_names = if rec_flag == RecFlag::Recursive {
        &filtered
    } else {
        rec_names
    };
    for b in bindings {
        let mut param_shadow = BTreeSet::new();
        for p in &b.params {
            if let FuncParam::Val { pat, .. } = p {
                collect_pat_var_names(ast, *pat, &mut param_shadow)?;
            }
        }
        let b_names: BTreeSet<String> = rhs_names.difference(&param_shadow).cloned().collect();
        if expr_mentions_rec(ast, b.expr, &b_names)? {
            return Ok(true);
        }
    }
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `match` / `function` / `try` arms for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arms` - [`MatchArm`] slice.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_arms(
    ast: &AstArena,
    arms: &[MatchArm],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    for arm in arms {
        let mut pat_vars = BTreeSet::new();
        collect_pat_var_names(ast, arm.pat, &mut pat_vars)?;
        let filtered: BTreeSet<String> = rec_names.difference(&pat_vars).cloned().collect();
        if let Some(g) = arm.guard
            && expr_mentions_rec(ast, g, &filtered)?
        {
            return Ok(true);
        }
        if let MatchRhs::Expr(rhs) = arm.rhs
            && expr_mentions_rec(ast, rhs, &filtered)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `fun params -> body` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `params` - Function [`FuncParam`] slice.
/// * `body` - Body [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_fun(
    ast: &AstArena,
    params: &[FuncParam],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let mut shadowed = BTreeSet::new();
    for p in params {
        if let FuncParam::Val { pat, .. } = p {
            collect_pat_var_names(ast, *pat, &mut shadowed)?;
        }
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `let* ... and+ ... in body` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `first` - Leading [`LetOpBinding`].
/// * `ands` - Parallel `and+` bindings.
/// * `body` - Continuation [`ExprId`].
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_let_op(
    ast: &AstArena,
    first: &LetOpBinding,
    ands: &[(String, LetOpBinding)],
    body: ExprId,
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if expr_mentions_rec(ast, first.expr, rec_names)? {
        return Ok(true);
    }
    let mut shadowed = BTreeSet::new();
    collect_pat_var_names(ast, first.pat, &mut shadowed)?;
    for (_, ab) in ands {
        if expr_mentions_rec(ast, ab.expr, rec_names)? {
            return Ok(true);
        }
        collect_pat_var_names(ast, ab.pat, &mut shadowed)?;
    }
    let filtered: BTreeSet<String> = rec_names.difference(&shadowed).cloned().collect();
    expr_mentions_rec(ast, body, &filtered)
}

/// Checks `{ base with f = e; ... }` record literals (including punned fields) for references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `base` - Optional `with` base [`ExprId`].
/// * `fields` - [`RecordExprField`] slice.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_record(
    ast: &AstArena,
    base: Option<ExprId>,
    fields: &[RecordExprField],
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    if let Some(b) = base
        && expr_mentions_rec(ast, b, rec_names)?
    {
        return Ok(true);
    }
    for rf in fields {
        if let Some(ve) = rf.value {
            if expr_mentions_rec(ast, ve, rec_names)? {
                return Ok(true);
            }
        } else if rec_names.contains(rf.field.name.as_str()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Checks `for var = start to finish do body done` for unshadowed references to `rec_names`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `var` - Optional loop variable [`LowerIdent`].
/// * `bounds_body` - `(start, finish, body)` [`ExprId`] triple.
/// * `rec_names` - Active recursive names.
///
/// # Returns
/// `Ok(true)` if any unshadowed recursive name is mentioned.
///
/// # Errors
/// Returns [`OlangError`] on invalid arena handles.
pub(super) fn expr_mentions_rec_in_for(
    ast: &AstArena,
    var: Option<&LowerIdent>,
    bounds_body: (ExprId, ExprId, ExprId),
    rec_names: &BTreeSet<String>,
) -> OlangResult<bool> {
    let (start, finish, body) = bounds_body;
    if expr_mentions_rec(ast, start, rec_names)? || expr_mentions_rec(ast, finish, rec_names)? {
        return Ok(true);
    }
    let mut filtered = rec_names.clone();
    if let Some(v) = var {
        filtered.remove(v.as_str());
    }
    expr_mentions_rec(ast, body, &filtered)
}

/// Records top-level unguarded constructor patterns into `covered_top_ctors` for `.` refutation checking.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `pat_kind` - Arm [`Pattern`] kind.
/// * `covered_top_ctors` - Destination covered constructor set.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub(super) fn record_covered_arm_ctor(
    ast: &AstArena,
    pat_kind: &Pattern,
    covered_top_ctors: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Pattern::Construct {
        ctor: ConstructorHead::Named(qc),
        ..
    } = pat_kind
    {
        covered_top_ctors.insert(qc.name.as_str().to_owned());
    } else if let Pattern::Tuple { items, .. } = pat_kind {
        let mut names = Vec::with_capacity(items.len());
        for (_, sub_p) in items {
            if let Pattern::Construct {
                ctor: ConstructorHead::Named(qc),
                ..
            } = &ast.get(*sub_p)?.kind
            {
                names.push(qc.name.as_str().to_owned());
            }
        }
        if names.len() == items.len() {
            covered_top_ctors.insert(names.join(","));
        }
    }
    Ok(())
}

/// Ensures simultaneous `let b1 and b2` bindings do not bind the same variable twice.
///
/// # Arguments
/// * `seen` - Set of variable names already bound in this `let ... and ...` group.
/// * `name` - Candidate variable name.
/// * `source_map` - [`SourceMap`].
/// * `span` - Binding [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if `name` was already bound in `seen`.
pub(super) fn ensure_unique_group_var(
    seen: &mut BTreeSet<String>,
    name: &str,
    source_map: &SourceMap,
    span: SourceSpan,
) -> OlangResult<()> {
    if !seen.insert(name.to_owned()) {
        let loc = source_map.resolve_offset(span.start());
        return Err(OlangError::PatternCheck {
            file: loc.file,
            line: loc.line.get(),
            column: loc.column.get(),
            reason: format!("variable '{name}' is bound several times in this 'let' group"),
        });
    }
    Ok(())
}
