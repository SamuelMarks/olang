// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-unit OCaml module dependency DAG extractor and Kahn topological sorter.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_syntax::{
    ast::{
        AstArena, Expr, FuncParam, FunctionExpr, FunctorParam, LocalDeclItem, ModExpr, ModPath,
        ModType, ModTypeName, Pattern, SigItem, StructItem, TypeExpr, WithConstraint,
    },
    lexer::{TokenKind, tokenize},
    parser::{parse_implementation, parse_interface},
};
use olang_types::compiler::{
    ExprId, ModExprId, ModTypeId, PatId, SigItemId, StructItemId, TypeExprId,
    is_ocaml_ident_continue,
};

/// Canonical 80-unit acyclic compilation sequence from `stdlib/BUILD_ORDER.md`.
pub const STDLIB_BUILD_ORDER: [&str; 80] = [
    "camlinternalFormatBasics",
    "camlinternalAtomic",
    "camlinternalLazy",
    "camlinternalMod",
    "camlinternalOO",
    "oo",
    "stdlib",
    "unit",
    "bool",
    "char",
    "uchar",
    "sys",
    "obj",
    "int",
    "int32",
    "int64",
    "nativeint",
    "float",
    "complex",
    "bytes",
    "bytesLabels",
    "string",
    "stringLabels",
    "fun",
    "option",
    "result",
    "either",
    "pair",
    "list",
    "listLabels",
    "seq",
    "array",
    "arrayLabels",
    "iarray",
    "dynarray",
    "pqueue",
    "repr",
    "queue",
    "stack",
    "hashtbl",
    "map",
    "set",
    "moreLabels",
    "stdLabels",
    "buffer",
    "digest",
    "random",
    "lexing",
    "parsing",
    "effect",
    "atomic",
    "type",
    "mutex",
    "condition",
    "semaphore",
    "domain",
    "lazy",
    "weak",
    "ephemeron",
    "gc",
    "callback",
    "marshal",
    "printexc",
    "camlinternalFormat",
    "printf",
    "format",
    "scanf",
    "in_channel",
    "out_channel",
    "filename",
    "arg",
    "bigarray",
    "unix",
    "unixLabels",
    "str",
    "runtime_events",
    "thread",
    "event",
    "dynlink",
    "std_exit",
];

/// Controls whether pure `module M = Target` aliases record dependency edges (`-no-alias-deps`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AliasDepsMode {
    /// Record pure module-alias targets as dependencies (standard OCaml default).
    #[default]
    TrackAliasDeps,
    /// Omit pure `module M = Target` alias targets from compile/link dependencies (`-no-alias-deps`).
    NoAliasDeps,
}

/// Lexically scoped byte-offset interval `[start, end)` during which a local module `name` shadows external units.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ScopedModuleBinding {
    /// Bound uppercase module identifier (`"M"`).
    name: String,
    /// Inclusive start byte offset in the source buffer.
    start: usize,
    /// Exclusive end byte offset in the source buffer.
    end: usize,
}

/// Accumulator threaded through AST module-reference and lexical-scope traversal.
struct DepScanContext {
    /// Policy governing pure `module M = Target` aliases (`-no-alias-deps`).
    alias_mode: AliasDepsMode,
    /// Recorded local module binding intervals.
    scopes: Vec<ScopedModuleBinding>,
    /// Byte spans `(start, end)` of skipped pure module-alias items under [`AliasDepsMode::NoAliasDeps`].
    skipped_alias_spans: Vec<(usize, usize)>,
    /// Discovered free external root module names.
    out: BTreeSet<String>,
}

/// Reports whether `name` is shadowed by a local module binding at `byte_offset`.
///
/// # Arguments
/// * `scopes` - Recorded [`ScopedModuleBinding`] intervals.
/// * `name` - Candidate uppercase module identifier.
/// * `byte_offset` - Source byte offset of the reference.
///
/// # Returns
/// `true` if `byte_offset` falls inside `[start, end)` of any binding for `name`.
fn is_module_bound_at(scopes: &[ScopedModuleBinding], name: &str, byte_offset: usize) -> bool {
    scopes
        .iter()
        .any(|s| s.name == name && byte_offset >= s.start && byte_offset < s.end)
}

/// Builds the active bound-module set at `byte_offset` from `scopes`.
///
/// # Arguments
/// * `scopes` - Recorded [`ScopedModuleBinding`] intervals.
/// * `byte_offset` - Source byte offset of the AST node.
///
/// # Returns
/// Set of module names bound at `byte_offset`.
fn bound_set_at(scopes: &[ScopedModuleBinding], byte_offset: usize) -> BTreeSet<String> {
    scopes
        .iter()
        .filter(|s| byte_offset >= s.start && byte_offset < s.end)
        .map(|s| s.name.clone())
        .collect()
}

/// Derives the canonical OCaml uppercase compilation unit name from a file path (`foo_bar.ml` -> `"Foo_bar"`).
///
/// # Arguments
/// * `path` - `.ml`, `.mli`, or `.o` file path.
///
/// # Returns
/// Capitalized OCaml unit name.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `path` lacks an ASCII-alphabetic file stem.
pub fn unit_name_from_path(path: &Path) -> OlangResult<String> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let mut chars = stem.chars();
    let Some(first) = chars.next() else {
        return Err(OlangError::InvalidDomainValue {
            type_name: "UnitName",
            rejected_value: path.display().to_string(),
            constraint: "source path must have a non-empty file stem",
        });
    };
    if !first.is_ascii_alphabetic() {
        return Err(OlangError::InvalidDomainValue {
            type_name: "UnitName",
            rejected_value: stem.to_owned(),
            constraint: "OCaml unit stem must start with an ASCII letter",
        });
    }
    let mut out = String::with_capacity(stem.len());
    out.push(first.to_ascii_uppercase());
    for ch in chars {
        if is_ocaml_ident_continue(ch) {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    Ok(out)
}

/// Records root uppercase module names referenced inside `mp` that are not in `bound`.
///
/// # Arguments
/// * `mp` - Inspected [`ModPath`].
/// * `bound` - Locally bound module identifiers to ignore.
/// * `out` - Output external module set.
fn collect_mod_path_roots(mp: &ModPath, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match mp {
        ModPath::Ident(u) => {
            if !bound.contains(u.as_str()) {
                out.insert(u.as_str().to_owned());
            }
        }
        ModPath::Dot(base, _) => collect_mod_path_roots(base, bound, out),
        ModPath::Apply(func, arg) => {
            collect_mod_path_roots(func, bound, out);
            collect_mod_path_roots(arg, bound, out);
        }
    }
}

/// Collects external module references inside a [`ModTypeId`].
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `mt_id` - Target [`ModTypeId`].
/// * `bound` - Locally bound module names.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_mod_type_refs(
    arena: &AstArena,
    mt_id: ModTypeId,
    bound: &BTreeSet<String>,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    let mt_node = arena.get(mt_id)?;
    let mt_end = mt_node.span.end().get();
    match &mt_node.kind {
        ModType::Path(q) => {
            if let Some(mp) = &q.module_path {
                collect_mod_path_roots(mp, bound, &mut ctx.out);
            } else if let ModTypeName::Upper(u) = &q.name
                && !bound.contains(u.as_str())
            {
                ctx.out.insert(u.as_str().to_owned());
            }
        }
        ModType::Alias(mp) => collect_mod_path_roots(mp, bound, &mut ctx.out),
        ModType::Sig(items) => {
            collect_sig_items_refs(arena, items, mt_end, bound.clone(), ctx)?;
        }
        ModType::Functor { param, result } => {
            let mut inner_bound = bound.clone();
            if let FunctorParam::Named { name, sig_ty } = param {
                collect_mod_type_refs(arena, *sig_ty, &inner_bound, ctx)?;
                if let Some(n) = name {
                    let sig_end = arena.get(*sig_ty)?.span.end().get();
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: sig_end,
                        end: mt_end,
                    });
                    inner_bound.insert(n.as_str().to_owned());
                }
            }
            collect_mod_type_refs(arena, *result, &inner_bound, ctx)?;
        }
        ModType::With { base, constraints } => {
            collect_mod_type_refs(arena, *base, bound, ctx)?;
            for c in constraints {
                match c {
                    WithConstraint::ModuleEq { target, .. }
                    | WithConstraint::ModuleSubst { target, .. } => {
                        collect_mod_path_roots(target, bound, &mut ctx.out);
                    }
                    WithConstraint::ModuleTypeEq { sig_ty, .. }
                    | WithConstraint::ModuleTypeSubst { sig_ty, .. } => {
                        collect_mod_type_refs(arena, *sig_ty, bound, ctx)?;
                    }
                    WithConstraint::TypeRebind { manifest, .. }
                    | WithConstraint::TypeEq { ty: manifest, .. }
                    | WithConstraint::TypeSubst { ty: manifest, .. } => {
                        let _ = manifest;
                    }
                }
            }
        }
        ModType::ModuleTypeOf(me) => collect_mod_expr_refs(arena, *me, bound, ctx)?,
        ModType::Extension { .. } => {}
    }
    Ok(())
}

/// Collects external module references inside a [`ModExprId`].
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `me_id` - Target [`ModExprId`].
/// * `bound` - Locally bound module names.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_mod_expr_refs(
    arena: &AstArena,
    me_id: ModExprId,
    bound: &BTreeSet<String>,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    let me_node = arena.get(me_id)?;
    let me_end = me_node.span.end().get();
    match &me_node.kind {
        ModExpr::Path(mp) => collect_mod_path_roots(mp, bound, &mut ctx.out),
        ModExpr::Struct(items) => {
            collect_struct_items_refs(arena, items, me_end, bound.clone(), ctx)?;
        }
        ModExpr::Functor { param, body } => {
            let mut inner_bound = bound.clone();
            if let FunctorParam::Named { name, sig_ty } = param {
                collect_mod_type_refs(arena, *sig_ty, &inner_bound, ctx)?;
                if let Some(n) = name {
                    let sig_end = arena.get(*sig_ty)?.span.end().get();
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: sig_end,
                        end: me_end,
                    });
                    inner_bound.insert(n.as_str().to_owned());
                }
            }
            collect_mod_expr_refs(arena, *body, &inner_bound, ctx)?;
        }
        ModExpr::Apply { functor, arg } => {
            collect_mod_expr_refs(arena, *functor, bound, ctx)?;
            if let Some(a) = arg {
                collect_mod_expr_refs(arena, *a, bound, ctx)?;
            }
        }
        ModExpr::Constraint { expr, sig_ty } => {
            collect_mod_expr_refs(arena, *expr, bound, ctx)?;
            collect_mod_type_refs(arena, *sig_ty, bound, ctx)?;
        }
        ModExpr::Unpack { sig_ty, .. } => {
            if let Some(pkg) = sig_ty
                && let Some(mp) = &pkg.path.module_path
            {
                collect_mod_path_roots(mp, bound, &mut ctx.out);
            }
        }
        ModExpr::Extension { .. } => {}
    }
    Ok(())
}

/// Walks ordered [`StructItemId`]s accumulating external module references while tracking scoped `module` bindings.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `items` - Ordered structure item handles.
/// * `block_end` - Exclusive end byte offset of the enclosing structure or file.
/// * `bound` - Initial locally bound module names.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_struct_items_refs(
    arena: &AstArena,
    items: &[StructItemId],
    block_end: usize,
    mut bound: BTreeSet<String>,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    for &id in items {
        let item_node = arena.get(id)?;
        let item_start = item_node.span.start().get();
        let item_end = item_node.span.end().get();
        match &item_node.kind {
            StructItem::Module(mb) => {
                let is_pure_alias = ctx.alias_mode == AliasDepsMode::NoAliasDeps
                    && mb.params.is_empty()
                    && mb.sig_ty.is_none()
                    && matches!(arena.get(mb.expr)?.kind, ModExpr::Path(_));
                if is_pure_alias {
                    ctx.skipped_alias_spans.push((item_start, item_end));
                } else {
                    let mut inner_bound = bound.clone();
                    for p in &mb.params {
                        if let FunctorParam::Named { name, sig_ty } = p {
                            collect_mod_type_refs(arena, *sig_ty, &inner_bound, ctx)?;
                            if let Some(n) = name {
                                let sig_end = arena.get(*sig_ty)?.span.end().get();
                                ctx.scopes.push(ScopedModuleBinding {
                                    name: n.as_str().to_owned(),
                                    start: sig_end,
                                    end: item_end,
                                });
                                inner_bound.insert(n.as_str().to_owned());
                            }
                        }
                    }
                    if let Some(st) = mb.sig_ty {
                        collect_mod_type_refs(arena, st, &inner_bound, ctx)?;
                    }
                    collect_mod_expr_refs(arena, mb.expr, &inner_bound, ctx)?;
                }
                if let Some(n) = &mb.name {
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: item_start,
                        end: block_end,
                    });
                    bound.insert(n.as_str().to_owned());
                }
            }
            StructItem::RecModule(rbs) => {
                for rb in rbs {
                    ctx.scopes.push(ScopedModuleBinding {
                        name: rb.name.as_str().to_owned(),
                        start: item_start,
                        end: block_end,
                    });
                    bound.insert(rb.name.as_str().to_owned());
                }
                for rb in rbs {
                    collect_mod_type_refs(arena, rb.sig_ty, &bound, ctx)?;
                    collect_mod_expr_refs(arena, rb.expr, &bound, ctx)?;
                }
            }
            StructItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                collect_mod_type_refs(arena, *st, &bound, ctx)?;
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                collect_mod_expr_refs(arena, *expr, &bound, ctx)?;
            }
            StructItem::Value { bindings, .. } => {
                for b in bindings {
                    if let Pattern::UnpackModule { name: Some(n), .. } = &arena.get(b.pat)?.kind {
                        ctx.scopes.push(ScopedModuleBinding {
                            name: n.as_str().to_owned(),
                            start: item_end,
                            end: block_end,
                        });
                        bound.insert(n.as_str().to_owned());
                    }
                }
            }
            StructItem::Eval(_)
            | StructItem::External(_)
            | StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::ModuleType { sig_ty: None, .. }
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_)
            | StructItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Walks ordered [`SigItemId`]s accumulating external module references while tracking scoped `module` specs.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `items` - Ordered signature item handles.
/// * `block_end` - Exclusive end byte offset of the enclosing signature or file.
/// * `bound` - Initial locally bound module names.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena indices.
fn collect_sig_items_refs(
    arena: &AstArena,
    items: &[SigItemId],
    block_end: usize,
    mut bound: BTreeSet<String>,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    for &id in items {
        let item_node = arena.get(id)?;
        let item_start = item_node.span.start().get();
        let item_end = item_node.span.end().get();
        match &item_node.kind {
            SigItem::Module {
                name,
                params,
                sig_ty,
            } => {
                let is_pure_alias = ctx.alias_mode == AliasDepsMode::NoAliasDeps
                    && params.is_empty()
                    && matches!(arena.get(*sig_ty)?.kind, ModType::Alias(_));
                if is_pure_alias {
                    ctx.skipped_alias_spans.push((item_start, item_end));
                } else {
                    let mut inner_bound = bound.clone();
                    for p in params {
                        if let FunctorParam::Named {
                            name: pn,
                            sig_ty: pst,
                        } = p
                        {
                            collect_mod_type_refs(arena, *pst, &inner_bound, ctx)?;
                            if let Some(n) = pn {
                                let sig_end = arena.get(*pst)?.span.end().get();
                                ctx.scopes.push(ScopedModuleBinding {
                                    name: n.as_str().to_owned(),
                                    start: sig_end,
                                    end: item_end,
                                });
                                inner_bound.insert(n.as_str().to_owned());
                            }
                        }
                    }
                    collect_mod_type_refs(arena, *sig_ty, &inner_bound, ctx)?;
                }
                if let Some(n) = name {
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: item_start,
                        end: block_end,
                    });
                    bound.insert(n.as_str().to_owned());
                }
            }
            SigItem::RecModule(rbs) => {
                for (n, _) in rbs {
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: item_start,
                        end: block_end,
                    });
                    bound.insert(n.as_str().to_owned());
                }
                for (_, st) in rbs {
                    collect_mod_type_refs(arena, *st, &bound, ctx)?;
                }
            }
            SigItem::ModuleType {
                sig_ty: Some(st), ..
            } => {
                collect_mod_type_refs(arena, *st, &bound, ctx)?;
            }
            SigItem::Open { path, .. } => collect_mod_path_roots(path, &bound, &mut ctx.out),
            SigItem::Include(st) => collect_mod_type_refs(arena, *st, &bound, ctx)?,
            SigItem::Value { .. }
            | SigItem::External(_)
            | SigItem::Type { .. }
            | SigItem::TypeExt(_)
            | SigItem::Exception(_)
            | SigItem::ModuleType { sig_ty: None, .. }
            | SigItem::Class(_)
            | SigItem::ClassType(_)
            | SigItem::FloatingAttr(_)
            | SigItem::Extension { .. } => {}
        }
    }
    Ok(())
}

/// Records scoped module parameters (`(module M : S)`) inside `params` across `[sig_end, scope_end)`.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `params` - Formal function parameters.
/// * `scope_end` - Exclusive end byte offset of the enclosing function or binding.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn collect_func_params_module_scopes(
    arena: &AstArena,
    params: &[FuncParam],
    scope_end: usize,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    for param in params {
        if let FuncParam::Module { name, sig_ty } = param {
            let st_node = arena.get(*sig_ty)?;
            let active_bound = bound_set_at(&ctx.scopes, st_node.span.start().get());
            collect_mod_type_refs(arena, *sig_ty, &active_bound, ctx)?;
            if let Some(n) = name {
                ctx.scopes.push(ScopedModuleBinding {
                    name: n.as_str().to_owned(),
                    start: st_node.span.end().get(),
                    end: scope_end,
                });
            }
        }
    }
    Ok(())
}

/// Inspects a `let module ... in body` / `let open ... in body` / `let module type ...` item for scopes and refs.
///
/// # Arguments
/// * `arena` - Owning [`AstArena`].
/// * `item` - [`LocalDeclItem`] node.
/// * `expr_start` - Start byte offset of the `LetLocalItem` expression.
/// * `body_span` - `(body_start, body_end)` byte offsets of the `in body` continuation.
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on out-of-bounds arena handles.
fn collect_local_decl_item_scopes_and_refs(
    arena: &AstArena,
    item: &LocalDeclItem,
    expr_start: usize,
    body_span: (usize, usize),
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    let (body_start, body_end) = body_span;
    let active_bound = bound_set_at(&ctx.scopes, expr_start);
    match item {
        LocalDeclItem::Module(mb) => {
            let is_pure_alias = ctx.alias_mode == AliasDepsMode::NoAliasDeps
                && mb.params.is_empty()
                && mb.sig_ty.is_none()
                && matches!(arena.get(mb.expr)?.kind, ModExpr::Path(_));
            if is_pure_alias {
                ctx.skipped_alias_spans
                    .push((mb.span.start().get(), mb.span.end().get()));
            } else {
                let mut inner_bound = active_bound;
                for p in &mb.params {
                    if let FunctorParam::Named { name, sig_ty } = p {
                        collect_mod_type_refs(arena, *sig_ty, &inner_bound, ctx)?;
                        if let Some(n) = name {
                            let sig_end = arena.get(*sig_ty)?.span.end().get();
                            ctx.scopes.push(ScopedModuleBinding {
                                name: n.as_str().to_owned(),
                                start: sig_end,
                                end: mb.span.end().get(),
                            });
                            inner_bound.insert(n.as_str().to_owned());
                        }
                    }
                }
                if let Some(st) = mb.sig_ty {
                    collect_mod_type_refs(arena, st, &inner_bound, ctx)?;
                }
                collect_mod_expr_refs(arena, mb.expr, &inner_bound, ctx)?;
            }
            if let Some(n) = &mb.name {
                ctx.scopes.push(ScopedModuleBinding {
                    name: n.as_str().to_owned(),
                    start: body_start,
                    end: body_end,
                });
            }
        }
        LocalDeclItem::Open { expr, .. } => {
            collect_mod_expr_refs(arena, *expr, &active_bound, ctx)?;
        }
        LocalDeclItem::ModuleType {
            sig_ty: Some(st), ..
        } => {
            collect_mod_type_refs(arena, *st, &active_bound, ctx)?;
        }
        LocalDeclItem::Type { .. }
        | LocalDeclItem::ModuleType { sig_ty: None, .. }
        | LocalDeclItem::Class(_)
        | LocalDeclItem::ClassType(_)
        | LocalDeclItem::Exception(_) => {}
    }
    Ok(())
}

/// Walks arena expression, type-expression, and pattern pools collecting local module scopes (`let module M = ... in`)
/// and expression-embedded module references (`let open`, `(module M)`, `M.(p)`).
///
/// # Arguments
/// * `arena` - Parsed [`AstArena`].
/// * `ctx` - Mutable [`DepScanContext`].
///
/// # Errors
/// Returns [`OlangError`] on invalid nested arena handles.
fn collect_arena_local_module_scopes_and_refs(
    arena: &AstArena,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    let mut expr_raw = 0_u32;
    while let Ok(enode) = arena.get(ExprId::new(expr_raw)) {
        expr_raw = expr_raw.saturating_add(1);
        let estart = enode.span.start().get();
        let eend = enode.span.end().get();
        if let Expr::LetLocalItem { item, body } = &enode.kind {
            let bnode = arena.get(*body)?;
            collect_local_decl_item_scopes_and_refs(
                arena,
                item,
                estart,
                (bnode.span.start().get(), bnode.span.end().get()),
                ctx,
            )?;
        } else if let Expr::PackModule { expr, sig_ty } = &enode.kind {
            let active_bound = bound_set_at(&ctx.scopes, estart);
            collect_mod_expr_refs(arena, *expr, &active_bound, ctx)?;
            if let Some(pkg) = sig_ty
                && let Some(mp) = &pkg.path.module_path
            {
                collect_mod_path_roots(mp, &active_bound, &mut ctx.out);
            }
        } else if let Expr::Function(FunctionExpr::Fun { params, .. }) = &enode.kind {
            collect_func_params_module_scopes(arena, params, eend, ctx)?;
        } else if let Expr::Let { bindings, body, .. } = &enode.kind {
            let bspan = arena.get(*body)?.span;
            for b in bindings {
                collect_func_params_module_scopes(arena, &b.params, b.span.end().get(), ctx)?;
                if let Pattern::UnpackModule { name: Some(n), .. } = &arena.get(b.pat)?.kind {
                    ctx.scopes.push(ScopedModuleBinding {
                        name: n.as_str().to_owned(),
                        start: bspan.start().get(),
                        end: bspan.end().get(),
                    });
                }
            }
        }
    }

    let mut ty_raw = 0_u32;
    while let Ok(tnode) = arena.get(TypeExprId::new(ty_raw)) {
        ty_raw = ty_raw.saturating_add(1);
        if let TypeExpr::ModArrow { name, sig_ty, body } = &tnode.kind {
            let active_bound = bound_set_at(&ctx.scopes, tnode.span.start().get());
            collect_mod_type_refs(arena, *sig_ty, &active_bound, ctx)?;
            let bspan = arena.get(*body)?.span;
            ctx.scopes.push(ScopedModuleBinding {
                name: name.as_str().to_owned(),
                start: bspan.start().get(),
                end: bspan.end().get(),
            });
        } else if let TypeExpr::Package(pkg) = &tnode.kind
            && let Some(mp) = &pkg.path.module_path
        {
            let active_bound = bound_set_at(&ctx.scopes, tnode.span.start().get());
            collect_mod_path_roots(mp, &active_bound, &mut ctx.out);
        }
    }

    let mut pat_raw = 0_u32;
    while let Ok(pnode) = arena.get(PatId::new(pat_raw)) {
        pat_raw = pat_raw.saturating_add(1);
        if let Pattern::Open { module_path, .. } = &pnode.kind {
            let active_bound = bound_set_at(&ctx.scopes, pnode.span.start().get());
            collect_mod_path_roots(module_path, &active_bound, &mut ctx.out);
        }
    }
    Ok(())
}

/// Scans lexical tokens for dotted root module prefixes `M.`, honoring exact AST [`ScopedModuleBinding`] intervals.
///
/// # Arguments
/// * `path` - Source file path.
/// * `source` - UTF-8 OCaml source text.
/// * `ctx` - [`DepScanContext`] carrying AST module scope intervals and skipped alias spans.
///
/// # Errors
/// Returns [`OlangError`] on lexical failure.
fn scan_dotted_module_tokens(
    path: &Path,
    source: &str,
    ctx: &mut DepScanContext,
) -> OlangResult<()> {
    let (tokens, _) = tokenize(path, source)?;
    for (idx, cur) in tokens.iter().enumerate() {
        if let TokenKind::Upper(u) = &cur.kind {
            let prev_kind = idx
                .checked_sub(1)
                .and_then(|p| tokens.get(p))
                .map(|t| &t.kind);
            let next_kind = tokens.get(idx.saturating_add(1)).map(|t| &t.kind);
            let tok_offset = cur.span.start().get();
            let in_skipped_alias = ctx
                .skipped_alias_spans
                .iter()
                .any(|&(s, e)| tok_offset >= s && tok_offset < e);
            if !in_skipped_alias
                && !matches!(prev_kind, Some(TokenKind::Dot))
                && matches!(next_kind, Some(TokenKind::Dot))
                && !is_module_bound_at(&ctx.scopes, u.as_str(), tok_offset)
            {
                ctx.out.insert(u.as_str().to_owned());
            }
        }
    }
    Ok(())
}

/// Extracts all free external uppercase module references from a `.ml` implementation unit.
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_ml(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_free_module_refs_ml_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts free external uppercase module references from `.ml` source honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.ml` file path.
/// * `source` - UTF-8 OCaml implementation text.
/// * `alias_mode` - [`AliasDepsMode`] controlling pure `module M = Target` alias edges.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_ml_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let self_unit = unit_name_from_path(path)?;
    let unit = parse_implementation(path, source)?;
    let mut bound = BTreeSet::new();
    bound.insert(self_unit.clone());
    let mut ctx = DepScanContext {
        alias_mode,
        scopes: vec![ScopedModuleBinding {
            name: self_unit.clone(),
            start: 0,
            end: usize::MAX,
        }],
        skipped_alias_spans: Vec::new(),
        out: BTreeSet::new(),
    };
    collect_struct_items_refs(&unit.arena, &unit.items, usize::MAX, bound, &mut ctx)?;
    collect_arena_local_module_scopes_and_refs(&unit.arena, &mut ctx)?;
    scan_dotted_module_tokens(path, source, &mut ctx)?;
    ctx.out.remove(&self_unit);
    Ok(ctx.out)
}

/// Extracts all free external uppercase module references from a `.mli` interface unit.
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_mli(path: &Path, source: &str) -> OlangResult<BTreeSet<String>> {
    extract_free_module_refs_mli_with_mode(path, source, AliasDepsMode::TrackAliasDeps)
}

/// Extracts free external uppercase module references from `.mli` source honoring `alias_mode` (`-no-alias-deps`).
///
/// # Arguments
/// * `path` - `.mli` file path.
/// * `source` - UTF-8 OCaml interface text.
/// * `alias_mode` - [`AliasDepsMode`] controlling pure `module M = Target` alias edges.
///
/// # Returns
/// Sorted set of referenced external module unit names.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
pub fn extract_free_module_refs_mli_with_mode(
    path: &Path,
    source: &str,
    alias_mode: AliasDepsMode,
) -> OlangResult<BTreeSet<String>> {
    let self_unit = unit_name_from_path(path)?;
    let unit = parse_interface(path, source)?;
    let mut bound = BTreeSet::new();
    bound.insert(self_unit.clone());
    let mut ctx = DepScanContext {
        alias_mode,
        scopes: vec![ScopedModuleBinding {
            name: self_unit.clone(),
            start: 0,
            end: usize::MAX,
        }],
        skipped_alias_spans: Vec::new(),
        out: BTreeSet::new(),
    };
    collect_sig_items_refs(&unit.arena, &unit.items, usize::MAX, bound, &mut ctx)?;
    collect_arena_local_module_scopes_and_refs(&unit.arena, &mut ctx)?;
    scan_dotted_module_tokens(path, source, &mut ctx)?;
    ctx.out.remove(&self_unit);
    Ok(ctx.out)
}

/// Node in a multi-unit compilation dependency DAG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitDepNode {
    /// Capitalized OCaml compilation unit name (e.g. `"Foo"`).
    pub unit_name: String,
    /// Source `.ml` file path.
    pub path: PathBuf,
    /// Referenced external module names.
    pub deps: BTreeSet<String>,
}

/// Topologically sorts `units` via Kahn's algorithm, rejecting cyclic `.ml` dependencies.
///
/// # Arguments
/// * `units` - Ordered slice of [`UnitDepNode`]s supplied to the driver.
///
/// # Returns
/// Topological permutation of `0..units.len()` indices where every dependency precedes its dependents.
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if `units` contains a dependency cycle or duplicate unit name.
pub fn toposort_units(units: &[UnitDepNode]) -> OlangResult<Vec<usize>> {
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, u) in units.iter().enumerate() {
        if name_to_idx.insert(u.unit_name.as_str(), idx).is_some() {
            return Err(OlangError::RecursiveModuleUnsafe {
                file: u.path.clone(),
                line: 1,
                cycle_summary: format!("duplicate implementation unit '{}'", u.unit_name),
            });
        }
    }

    let n = units.len();
    let mut in_degree = vec![0_usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (v_idx, u) in units.iter().enumerate() {
        for dep_name in &u.deps {
            if let Some(&u_idx) = name_to_idx.get(dep_name.as_str()) {
                let _ = in_degree
                    .get_mut(v_idx)
                    .map(|deg| *deg = deg.saturating_add(1));
                let _ = dependents.get_mut(u_idx).map(|adj| adj.push(v_idx));
            }
        }
    }

    let mut ready = BTreeSet::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(idx);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(u_idx) = ready.pop_first() {
        order.push(u_idx);
        for &v_idx in dependents.get(u_idx).into_iter().flatten() {
            let next_deg = in_degree.get_mut(v_idx).map(|deg| {
                *deg = deg.saturating_sub(1);
                *deg
            });
            if next_deg == Some(0) {
                ready.insert(v_idx);
            }
        }
    }

    if order.len() == n {
        return Ok(order);
    }

    let cycle_summary = format_remaining_cycle(units, &in_degree, &name_to_idx);
    let empty_path = PathBuf::new();
    let first_cyclic_path = in_degree
        .iter()
        .enumerate()
        .find(|(_, d)| **d > 0)
        .and_then(|(i, _)| units.get(i))
        .map_or(empty_path, |u| u.path.clone());
    Err(OlangError::RecursiveModuleUnsafe {
        file: first_cyclic_path,
        line: 1,
        cycle_summary,
    })
}

/// Partitions `units` into parallel Kahn topological waves (`waves[w]` depends only on `waves[0..w]`).
///
/// Every unit index within a single wave has zero unresolved dependencies on sibling units in the
/// same or later waves and can therefore be compiled concurrently across worker threads.
///
/// # Arguments
/// * `units` - Ordered slice of [`UnitDepNode`]s supplied to the driver.
///
/// # Returns
/// Ordered vector of non-empty waves of `0..units.len()` indices.
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if `units` contains a dependency cycle or duplicate unit name.
pub fn toposort_unit_waves(units: &[UnitDepNode]) -> OlangResult<Vec<Vec<usize>>> {
    let _ = toposort_units(units)?;
    if units.is_empty() {
        return Ok(Vec::new());
    }
    let name_to_idx: BTreeMap<&str, usize> = units
        .iter()
        .enumerate()
        .map(|(idx, u)| (u.unit_name.as_str(), idx))
        .collect();
    let n = units.len();
    let mut in_degree = vec![0_usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (v_idx, u) in units.iter().enumerate() {
        for dep_name in &u.deps {
            if let Some(&u_idx) = name_to_idx.get(dep_name.as_str()) {
                let _ = in_degree
                    .get_mut(v_idx)
                    .map(|deg| *deg = deg.saturating_add(1));
                let _ = dependents.get_mut(u_idx).map(|adj| adj.push(v_idx));
            }
        }
    }
    let mut ready: BTreeSet<usize> = in_degree
        .iter()
        .enumerate()
        .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
        .collect();
    let mut waves = Vec::new();
    while !ready.is_empty() {
        let wave: Vec<usize> = std::mem::take(&mut ready).into_iter().collect();
        for &u_idx in &wave {
            for &v_idx in dependents.get(u_idx).into_iter().flatten() {
                let next_deg = in_degree.get_mut(v_idx).map(|deg| {
                    *deg = deg.saturating_sub(1);
                    *deg
                });
                if next_deg == Some(0) {
                    ready.insert(v_idx);
                }
            }
        }
        waves.push(wave);
    }
    Ok(waves)
}

/// Partitions `stems` (a subset of `STDLIB_BUILD_ORDER`) into parallel dependency waves using `deps_by_stem`.
///
/// Note that in OCaml's standard library, `stdlib` (`Stdlib`) is implicitly opened by every unit
/// other than the `0..=6` bootstrap units preceding `"stdlib"` in [`STDLIB_BUILD_ORDER`], so units
/// after `"stdlib"` also wait for `"stdlib"` (unless they appear before `"stdlib"`).
///
/// # Arguments
/// * `stems` - Ordered stdlib unit stems to schedule.
/// * `deps_by_stem` - Map `stem -> referenced_stdlib_stems`.
///
/// # Returns
/// Ordered parallel compilation waves of stdlib stems.
#[must_use]
pub fn stdlib_build_waves(
    stems: &[String],
    deps_by_stem: &BTreeMap<String, Vec<String>>,
) -> Vec<Vec<String>> {
    if stems.is_empty() {
        return Vec::new();
    }
    let stdlib_rank = STDLIB_BUILD_ORDER
        .iter()
        .position(|&s| s == "stdlib")
        .unwrap_or(6);
    let mut cap_to_stem: BTreeMap<String, String> = BTreeMap::new();
    for stem in stems {
        let _ = unit_name_from_path(&PathBuf::from(format!("{stem}.ml")))
            .map(|cap| cap_to_stem.insert(cap, stem.clone()));
    }
    let has_stdlib = stems.iter().any(|s| s == "stdlib");
    let nodes: Vec<UnitDepNode> = stems
        .iter()
        .map(|stem| {
            let mut deps: BTreeSet<String> = deps_by_stem
                .get(stem.as_str())
                .into_iter()
                .flatten()
                .filter_map(|raw| {
                    let stripped = raw.strip_prefix("Stdlib.").unwrap_or(raw.as_str());
                    let head = stripped.split_once('.').map_or(stripped, |(h, _)| h);
                    cap_to_stem
                        .get(head)
                        .or_else(|| stems.iter().find(|cand| cand.as_str() == head))
                })
                .filter(|d| d.as_str() != stem.as_str())
                .cloned()
                .collect();
            let rank = STDLIB_BUILD_ORDER
                .iter()
                .position(|&s| s == stem.as_str())
                .unwrap_or(usize::MAX);
            if has_stdlib && rank > stdlib_rank {
                deps.insert(String::from("stdlib"));
            }
            UnitDepNode {
                unit_name: stem.clone(),
                path: PathBuf::from(format!("{stem}.ml")),
                deps,
            }
        })
        .collect();
    toposort_unit_waves(&nodes).map_or_else(
        |_| stems.iter().map(|s| vec![s.clone()]).collect(),
        |idx_waves| {
            idx_waves
                .into_iter()
                .map(|w| {
                    w.into_iter()
                        .filter_map(|i| stems.get(i).cloned())
                        .collect()
                })
                .collect()
        },
    )
}

/// Extracts a human-readable `A -> B -> A` cycle witness from unscheduled Kahn nodes.
///
/// # Arguments
/// * `units` - Input [`UnitDepNode`] slice.
/// * `in_degree` - Residual in-degree counts (`> 0` indicates cycle membership/reachability).
/// * `name_to_idx` - Map from unit name to index.
///
/// # Returns
/// Formatted cycle string.
fn format_remaining_cycle(
    units: &[UnitDepNode],
    in_degree: &[usize],
    name_to_idx: &BTreeMap<&str, usize>,
) -> String {
    let start = in_degree
        .iter()
        .enumerate()
        .find(|(_, d)| **d > 0)
        .map_or(0, |(i, _)| i);
    let mut trail: Vec<usize> = Vec::new();
    let mut cur = start;
    while !trail.contains(&cur) {
        trail.push(cur);
        let next_opt = units.get(cur).and_then(|u| {
            u.deps
                .iter()
                .filter_map(|d| name_to_idx.get(d.as_str()).copied())
                .find(|&dep_i| in_degree.get(dep_i).copied().unwrap_or(0) > 0)
        });
        cur = next_opt.unwrap_or(cur);
    }
    let pos = trail.iter().position(|&x| x == cur).unwrap_or(0);
    let mut names: Vec<&str> = trail
        .get(pos..)
        .unwrap_or_default()
        .iter()
        .rev()
        .filter_map(|&i| units.get(i).map(|u| u.unit_name.as_str()))
        .collect();
    names.extend(names.first().copied());
    format!("cyclic module dependency: {}", names.join(" -> "))
}
