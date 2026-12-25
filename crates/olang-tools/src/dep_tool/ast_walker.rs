// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Local-shadowing-aware AST dependency walker for structures, signatures, types, modules, and patterns.

use super::ast_walker_expr::{walk_class_expr, walk_class_type, walk_expr};
use olang_error::OlangResult;
use olang_syntax::ast::AstArena;
use olang_syntax::ast::ConstructorArgs;
use olang_syntax::ast::ConstructorHead;
use olang_syntax::ast::ExceptionDeclKind;
use olang_syntax::ast::FuncParam;
use olang_syntax::ast::FunctorParam;
use olang_syntax::ast::ModExpr;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModType;
use olang_syntax::ast::ObjectTypeField;
use olang_syntax::ast::Pattern;
use olang_syntax::ast::PolyVariantField;
use olang_syntax::ast::SigItem;
use olang_syntax::ast::StructItem;
use olang_syntax::ast::TypeDecl;
use olang_syntax::ast::TypeDeclKind;
use olang_syntax::ast::TypeExpr;
use olang_syntax::ast::WithConstraint;
use olang_types::compiler::ExprId;
use olang_types::compiler::ModExprId;
use olang_types::compiler::ModTypeId;
use olang_types::compiler::PatId;
use olang_types::compiler::SigItemId;
use olang_types::compiler::StructItemId;
use olang_types::compiler::TypeExprId;
use olang_types::compiler::UpperIdent;
use std::collections::BTreeSet;

/// Records the root uppercase module name of `mp` into `out` if not in `bound`.
///
/// # Arguments
/// * `mp` - Inspected [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
fn record_mod_path(mp: &ModPath, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match mp {
        ModPath::Ident(u) => {
            if !bound.contains(u.as_str()) {
                out.insert(u.as_str().to_owned());
            }
        }
        ModPath::Dot(base, _) => record_mod_path(base, bound, out),
        ModPath::Apply(f, a) => {
            record_mod_path(f, bound, out);
            record_mod_path(a, bound, out);
        }
    }
}

/// Records an optional [`ModPath`] reference when `Some`.
///
/// # Arguments
/// * `mp` - Optional [`ModPath`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
pub(super) fn record_opt_mod_path(
    mp: Option<&ModPath>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let _ = mp.map(|p| record_mod_path(p, bound, out));
}

/// Inserts an optional [`UpperIdent`] module binder into `bound` when `Some`.
///
/// # Arguments
/// * `name` - Optional [`UpperIdent`].
/// * `bound` - Mutable locally bound module set.
pub(super) fn bind_opt_upper(name: Option<&UpperIdent>, bound: &mut BTreeSet<String>) {
    let _ = name.map(|u| bound.insert(u.as_str().to_owned()));
}

/// Walks an optional [`TypeExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_opt` - Optional [`TypeExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_opt_type_expr(
    arena: &AstArena,
    ty_opt: Option<TypeExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(t) = ty_opt {
        walk_type_expr(arena, t, bound, out)?;
    }
    Ok(())
}

/// Walks an optional [`ExprId`] when `Some`.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `expr_opt` - Optional [`ExprId`].
/// * `bound` - Locally bound module names.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_opt_expr(
    arena: &AstArena,
    expr_opt: Option<ExprId>,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(e) = expr_opt {
        walk_expr(arena, e, bound, out)?;
    }
    Ok(())
}

/// Walks a [`FunctorParam`] list, extending `bound` for named parameters.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FunctorParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - Output external module set.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_functor_param(
    arena: &AstArena,
    param: &FunctorParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let FunctorParam::Named { name, sig_ty } = param {
        walk_mod_type(arena, *sig_ty, bound, out)?;
        bind_opt_upper(name.as_ref(), bound);
    }
    Ok(())
}

/// Walks a slice of [`StructItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Structure item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on out-of-bounds arena handles.
pub(super) fn walk_struct_items(
    arena: &AstArena,
    items: &[StructItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            StructItem::Eval(e) => walk_expr(arena, *e, bound, out)?,
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    let mut inner = bound.clone();
                    walk_pat(arena, b.pat, &mut inner, out)?;
                    for p in &b.params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    walk_expr(arena, b.expr, &inner, out)?;
                }
            }
            StructItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            StructItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            StructItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                    walk_opt_type_expr(arena, c.gadt_ret, bound, out)?;
                }
            }
            StructItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            StructItem::Module(mb) => {
                let mut inner = bound.clone();
                for fp in &mb.params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                if let Some(st) = mb.sig_ty {
                    walk_mod_type(arena, st, &inner, out)?;
                }
                walk_mod_expr(arena, mb.expr, &inner, out)?;
                bind_opt_upper(mb.name.as_ref(), bound);
            }
            StructItem::RecModule(recs) => {
                for r in recs {
                    bound.insert(r.name.as_str().to_owned());
                }
                for r in recs {
                    walk_mod_type(arena, r.sig_ty, bound, out)?;
                    walk_mod_expr(arena, r.expr, bound, out)?;
                }
            }
            StructItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                walk_mod_expr(arena, *expr, bound, out)?;
            }
            StructItem::Class(cdecls) => {
                for cd in cdecls {
                    let mut inner = bound.clone();
                    for p in &cd.term_params {
                        walk_func_param(arena, p, &mut inner, out)?;
                    }
                    if let Some(ct) = cd.sig_ty {
                        walk_class_type(arena, ct, &inner, out)?;
                    }
                    walk_class_expr(arena, cd.body, &inner, out)?;
                }
            }
            StructItem::ClassType(ctdecls) => {
                for ctd in ctdecls {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a slice of [`SigItemId`]s collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `items` - Signature item handles.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on out-of-bounds arena handles.
pub(super) fn walk_sig_items(
    arena: &AstArena,
    items: &[SigItemId],
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    for &id in items {
        match &arena.get(id)?.kind {
            SigItem::Value { ty, .. } => walk_type_expr(arena, *ty, bound, out)?,
            SigItem::External(ext) => walk_type_expr(arena, ext.ty, bound, out)?,
            SigItem::Type { decls, .. } => {
                for d in decls {
                    walk_type_decl(arena, d, bound, out)?;
                }
            }
            SigItem::TypeExt(te) => {
                record_opt_mod_path(te.path.module_path.as_ref(), bound, out);
                for c in &te.constructors {
                    walk_ctor_args(arena, &c.args, bound, out)?;
                }
            }
            SigItem::Exception(ed) => walk_exception_kind(arena, &ed.kind, bound, out)?,
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                let mut inner = bound.clone();
                for fp in params {
                    walk_functor_param(arena, fp, &mut inner, out)?;
                }
                walk_mod_type(arena, *sig_ty, &inner, out)?;
                bind_opt_upper(name.as_ref(), bound);
            }
            SigItem::RecModule(recs) => {
                for (u, _) in recs {
                    bound.insert(u.as_str().to_owned());
                }
                for (_, st) in recs {
                    walk_mod_type(arena, *st, bound, out)?;
                }
            }
            SigItem::ModuleType {
                sig_ty: Some(st), ..
            }
            | SigItem::Include(st) => {
                walk_mod_type(arena, *st, bound, out)?;
            }
            SigItem::Open { path, .. } => record_mod_path(path, bound, out),
            SigItem::Class(cts) | SigItem::ClassType(cts) => {
                for ctd in cts {
                    walk_class_type(arena, ctd.body, bound, out)?;
                }
            }
            SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks a [`TypeDecl`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `decl` - [`TypeDecl`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_type_decl(
    arena: &AstArena,
    decl: &TypeDecl,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    if let Some(m) = decl.manifest {
        walk_type_expr(arena, m, bound, out)?;
    }
    match &decl.kind {
        TypeDeclKind::Variant(ctors) => {
            for c in ctors {
                walk_ctor_args(arena, &c.args, bound, out)?;
                if let Some(r) = c.gadt_ret {
                    walk_type_expr(arena, r, bound, out)?;
                }
            }
        }
        TypeDeclKind::Record(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
        TypeDeclKind::Abstract | TypeDeclKind::Open | TypeDeclKind::External(_) => {}
    }
    for (t1, t2) in &decl.constraints {
        walk_type_expr(arena, *t1, bound, out)?;
        walk_type_expr(arena, *t2, bound, out)?;
    }
    Ok(())
}

/// Walks [`ConstructorArgs`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `args` - [`ConstructorArgs`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
fn walk_ctor_args(
    arena: &AstArena,
    args: &ConstructorArgs,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match args {
        ConstructorArgs::Tuple(tys) => {
            for &t in tys {
                walk_type_expr(arena, t, bound, out)?;
            }
        }
        ConstructorArgs::InlineRecord(fields) => {
            for f in fields {
                walk_type_expr(arena, f.ty, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks an [`ExceptionDeclKind`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `kind` - [`ExceptionDeclKind`].
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_exception_kind(
    arena: &AstArena,
    kind: &ExceptionDeclKind,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match kind {
        ExceptionDeclKind::Constructor { args, gadt_ret } => {
            walk_ctor_args(arena, args, bound, out)?;
            walk_opt_type_expr(arena, *gadt_ret, bound, out)?;
        }
        ExceptionDeclKind::Rebind(qid) => {
            record_opt_mod_path(qid.module_path.as_ref(), bound, out);
        }
    }
    Ok(())
}

/// Walks a [`TypeExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `ty_id` - Type expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_type_expr(
    arena: &AstArena,
    ty_id: TypeExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(ty_id)?.kind {
        TypeExpr::Any | TypeExpr::Var(_) | TypeExpr::Extension { .. } => {}
        TypeExpr::Tuple(items) => {
            for (_, t) in items {
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
        TypeExpr::Arrow {
            domain, codomain, ..
        } => {
            walk_type_expr(arena, *domain, bound, out)?;
            walk_type_expr(arena, *codomain, bound, out)?;
        }
        TypeExpr::ModArrow { name, sig_ty, body } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            let mut inner = bound.clone();
            inner.insert(name.as_str().to_owned());
            walk_type_expr(arena, *body, &inner, out)?;
        }
        TypeExpr::Constr { args, path } | TypeExpr::ClassPath { args, path } => {
            record_opt_mod_path(path.module_path.as_ref(), bound, out);
            for &a in args {
                walk_type_expr(arena, a, bound, out)?;
            }
        }
        TypeExpr::Object { fields, .. } => {
            for f in fields {
                match f {
                    ObjectTypeField::Method { ty, .. } | ObjectTypeField::Inherit(ty) => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                }
            }
        }
        TypeExpr::Alias { ty, .. } | TypeExpr::Poly { body: ty, .. } => {
            walk_type_expr(arena, *ty, bound, out)?;
        }
        TypeExpr::PolyVariant { fields, .. } => {
            for f in fields {
                match f {
                    PolyVariantField::Tag { payloads, .. } => {
                        for &t in payloads {
                            walk_type_expr(arena, t, bound, out)?;
                        }
                    }
                    PolyVariantField::Inherit(t) => walk_type_expr(arena, *t, bound, out)?,
                }
            }
        }
        TypeExpr::Package(pkg) => {
            record_opt_mod_path(pkg.path.module_path.as_ref(), bound, out);
            for (q, t) in &pkg.constraints {
                record_opt_mod_path(q.module_path.as_ref(), bound, out);
                walk_type_expr(arena, *t, bound, out)?;
            }
        }
    }
    Ok(())
}

/// Walks a [`ModTypeId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `mt_id` - Module-type handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_mod_type(
    arena: &AstArena,
    mt_id: ModTypeId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(mt_id)?.kind {
        ModType::Path(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        ModType::Sig(items) => {
            let mut inner = bound.clone();
            walk_sig_items(arena, items, &mut inner, out)?;
        }
        ModType::Functor { param, result } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_type(arena, *result, &inner, out)?;
        }
        ModType::With { base, constraints } => {
            walk_mod_type(arena, *base, bound, out)?;
            for c in constraints {
                match c {
                    WithConstraint::TypeEq { ty, .. }
                    | WithConstraint::TypeSubst { ty, .. }
                    | WithConstraint::TypeRebind { manifest: ty, .. } => {
                        walk_type_expr(arena, *ty, bound, out)?;
                    }
                    WithConstraint::ModuleEq { target, .. }
                    | WithConstraint::ModuleSubst { target, .. } => {
                        record_mod_path(target, bound, out);
                    }
                    WithConstraint::ModuleTypeEq { sig_ty, .. }
                    | WithConstraint::ModuleTypeSubst { sig_ty, .. } => {
                        walk_mod_type(arena, *sig_ty, bound, out)?;
                    }
                }
            }
        }
        ModType::ModuleTypeOf(me) => walk_mod_expr(arena, *me, bound, out)?,
        ModType::Alias(mp) => record_mod_path(mp, bound, out),
        ModType::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`ModExprId`] collecting external module references.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `me_id` - Module-expression handle.
/// * `bound` - Locally bound modules.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_mod_expr(
    arena: &AstArena,
    me_id: ModExprId,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(me_id)?.kind {
        ModExpr::Path(mp) => record_mod_path(mp, bound, out),
        ModExpr::Struct(items) => {
            let mut inner = bound.clone();
            walk_struct_items(arena, items, &mut inner, out)?;
        }
        ModExpr::Functor { param, body } => {
            let mut inner = bound.clone();
            walk_functor_param(arena, param, &mut inner, out)?;
            walk_mod_expr(arena, *body, &inner, out)?;
        }
        ModExpr::Apply { functor, arg } => {
            walk_mod_expr(arena, *functor, bound, out)?;
            if let Some(a) = arg {
                walk_mod_expr(arena, *a, bound, out)?;
            }
        }
        ModExpr::Constraint { expr, sig_ty } => {
            walk_mod_expr(arena, *expr, bound, out)?;
            walk_mod_type(arena, *sig_ty, bound, out)?;
        }
        ModExpr::Unpack { expr, sig_ty } => {
            walk_expr(arena, *expr, bound, out)?;
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
        }
        ModExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Walks a [`FuncParam`], extending `bound` when `(module M : S)` is encountered.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `param` - [`FuncParam`].
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_func_param(
    arena: &AstArena,
    param: &FuncParam,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match param {
        FuncParam::Val { default, pat, .. } => {
            walk_opt_expr(arena, *default, bound, out)?;
            walk_pat(arena, *pat, bound, out)?;
        }
        FuncParam::Module { name, sig_ty } => {
            walk_mod_type(arena, *sig_ty, bound, out)?;
            bind_opt_upper(name.as_ref(), bound);
        }
        FuncParam::NewType(_) => {}
    }
    Ok(())
}

/// Walks a [`PatId`], extending `bound` if `(module M)` unpacks a first-class module.
///
/// # Arguments
/// * `arena` - [`AstArena`].
/// * `pat_id` - Pattern handle.
/// * `bound` - Mutable locally bound module set.
/// * `out` - External module accumulator.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid handles.
pub(super) fn walk_pat(
    arena: &AstArena,
    pat_id: PatId,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) -> OlangResult<()> {
    match &arena.get(pat_id)?.kind {
        Pattern::Alias { pat, .. }
        | Pattern::Attributed { pat, .. }
        | Pattern::Lazy(pat)
        | Pattern::Exception(pat) => {
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Tuple { items, .. } => {
            for (_, p) in items {
                walk_pat(arena, *p, bound, out)?;
            }
        }
        Pattern::Construct { ctor, arg, .. } => {
            match ctor {
                ConstructorHead::Named(q) => {
                    record_opt_mod_path(q.module_path.as_ref(), bound, out);
                }
                ConstructorHead::Cons(h, t) => {
                    walk_pat(arena, *h, bound, out)?;
                    walk_pat(arena, *t, bound, out)?;
                }
                ConstructorHead::Nil => {}
            }
            if let Some(a) = arg {
                walk_pat(arena, *a, bound, out)?;
            }
        }
        Pattern::PolyVariant { arg: Some(a), .. } => walk_pat(arena, *a, bound, out)?,
        Pattern::Record { fields, .. } => {
            for rf in fields {
                record_opt_mod_path(rf.field.module_path.as_ref(), bound, out);
                if let Some(p) = rf.pat {
                    walk_pat(arena, p, bound, out)?;
                }
            }
        }
        Pattern::Array { elems, .. } => {
            for &e in elems {
                walk_pat(arena, e, bound, out)?;
            }
        }
        Pattern::Or { left, right } => {
            walk_pat(arena, *left, bound, out)?;
            walk_pat(arena, *right, bound, out)?;
        }
        Pattern::Constraint { pat, ty } => {
            walk_pat(arena, *pat, bound, out)?;
            walk_type_expr(arena, *ty, bound, out)?;
        }
        Pattern::TypeDispatch(q) => record_opt_mod_path(q.module_path.as_ref(), bound, out),
        Pattern::UnpackModule { name, sig_ty } => {
            record_opt_mod_path(
                sig_ty
                    .as_ref()
                    .and_then(|pkg| pkg.path.module_path.as_ref()),
                bound,
                out,
            );
            bind_opt_upper(name.as_ref(), bound);
        }
        Pattern::Effect { eff_pat, cont_pat } => {
            walk_pat(arena, *eff_pat, bound, out)?;
            walk_pat(arena, *cont_pat, bound, out)?;
        }
        Pattern::Open { module_path, pat } => {
            record_mod_path(module_path, bound, out);
            walk_pat(arena, *pat, bound, out)?;
        }
        Pattern::Any
        | Pattern::Var(_)
        | Pattern::Constant(_)
        | Pattern::Interval { .. }
        | Pattern::PolyVariant { arg: None, .. }
        | Pattern::Extension { .. } => {}
    }
    Ok(())
}
