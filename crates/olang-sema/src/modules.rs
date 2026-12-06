// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module calculus, applicative & generative functors, and `module rec` safety.
//!
//! Implements structures (`struct ... end`), signatures (`sig ... end`), signature ascription with
//! runtime slot-thinning [`ModuleCoercion`] witnesses, `include`, `open`, `with type/module =`
//! sharing, `with type/module :=` destructive substitution, `module type of` recovery, applicative
//! vs generative functor applications, Tarjan SCC `module rec` static initialization verification,
//! first-class modules, and OCaml 5.5 module-dependent arrow path substitution.

use std::collections::{BTreeMap, BTreeSet};

use olang_error::{OlangError, OlangResult};
use olang_syntax::ast::{
    AstArena, Expr, FunctorParam, ModExpr, ModPath, ModType, ModuleBinding, PrivateFlag,
    RecModuleBinding, SigItem, StructItem, Variance, WithConstraint,
};
use olang_types::{
    compiler::{ModExprId, ModTypeId, SigItemId, StampId, StructItemId, TypeLevel},
    span::SourceSpan,
};

use crate::{
    checker::TypeChecker,
    classes::{check_class_decls, check_class_type_decls},
    resolve::{Namespace, mod_type_name_str, value_name_key},
    types::{
        DynamicSlot, ModuleCoercion, ModuleSigBody, PolyTagSpec, SemFunctorParam, SemSig,
        SemTypeKind, SigId, SigModuleEntry, SigOrderedItem, SigValueEntry, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, UnboxedFlag,
    },
    unify::{UnifyMode, generalize, span_to_site, unify},
};

/// Parameters controlling functor result or 5.5 module-dependent signature instantiation.
pub struct FunctorSubstSpec<'a> {
    /// Formal parameter module [`StampId`] to replace.
    pub param_stamp: StampId,
    /// Optional formal parameter [`SigId`] scoping abstract type substitution to this parameter only.
    pub formal_param_sig: Option<SigId>,
    /// Actual argument signature [`SigId`].
    pub arg_sig: SigId,
    /// Functor identity [`StampId`] (used for applicative stamp memoization).
    pub functor_stamp: StampId,
    /// Argument identity [`StampId`].
    pub arg_stamp: StampId,
    /// Display prefix (`"F(A)"` or `"A"`).
    pub display_prefix: &'a str,
    /// `true` for applicative `F(A)` (memoized stamps), `false` for generative `F ()` (fresh stamps!).
    pub applicative: bool,
}

/// Checks a sequence of `.ml` [`StructItemId`]s in the current scope, returning the resulting [`ModuleSigBody`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Ordered [`StructItemId`] slice.
///
/// # Returns
/// Elaborated [`ModuleSigBody`] with ordered exports and dynamic slot descriptors.
///
/// # Errors
/// Returns [`OlangError`] on any item typing, signature mismatch, or `module rec` cycle error.
pub fn check_struct_items(
    tc: &mut TypeChecker<'_>,
    items: &[StructItemId],
) -> OlangResult<ModuleSigBody> {
    let mut body = ModuleSigBody::default();
    for &item_id in items {
        check_single_struct_item(tc, item_id, &mut body)?;
    }
    Ok(body)
}

/// Checks one [`StructItemId`] and appends exported components into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `item_id` - Surface [`StructItemId`].
/// * `body` - Mutable [`ModuleSigBody`] accumulator.
///
/// # Errors
/// Returns [`OlangError`] on item errors.
fn check_single_struct_item(
    tc: &mut TypeChecker<'_>,
    item_id: StructItemId,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let node = tc.ast.get(item_id)?.clone();
    match node.kind {
        StructItem::Eval(expr_id) => {
            let _ = tc.check_expr(expr_id, None)?;
        }
        StructItem::Value { rec_flag, bindings } => {
            for (name, scheme) in tc.check_let_bindings(rec_flag, &bindings)? {
                body.values.insert(
                    name.clone(),
                    SigValueEntry {
                        scheme,
                        symbol_id: None,
                    },
                );
                body.ordered_items.push(SigOrderedItem::Value(name.clone()));
                body.dynamic_slots.push(DynamicSlot::Value(name));
            }
        }
        StructItem::External(ext) => {
            let (name, scheme) = tc.register_external_decl(&ext)?;
            body.values.insert(
                name.clone(),
                SigValueEntry {
                    scheme,
                    symbol_id: None,
                },
            );
            body.ordered_items.push(SigOrderedItem::Value(name.clone()));
            body.dynamic_slots.push(DynamicSlot::Value(name));
        }
        StructItem::Type { rec_flag, decls } => {
            let infos = tc.register_type_decls(rec_flag, &decls, None)?;
            export_type_decls_to_body(&infos, body);
        }
        StructItem::TypeExt(ext) => {
            for c in tc.register_type_extension(&ext)? {
                body.ctors.insert(c.name.clone(), c);
            }
        }
        StructItem::Exception(exn) => {
            let c = tc.register_exception_decl(&exn)?;
            body.ordered_items
                .push(SigOrderedItem::Exception(c.name.clone()));
            body.dynamic_slots
                .push(DynamicSlot::Exception(c.name.clone()));
            body.ctors.insert(c.name.clone(), c);
        }
        StructItem::Module(mb) => export_struct_module(tc, &mb, body)?,
        StructItem::RecModule(rec_list) => export_struct_rec_modules(tc, &rec_list, body)?,
        StructItem::ModuleType { name, sig_ty } => {
            export_struct_mod_type(tc, &name, sig_ty, node.span, body)?;
        }
        StructItem::Open { expr, .. } => {
            let (_, sig_id, _) = check_mod_expr(tc, expr)?;
            if let SemSig::Structure(sbody) = tc.arena.get_sig(sig_id)?.clone() {
                tc.env.open_sig_body(&sbody);
            }
        }
        StructItem::Include(expr) => include_struct_expr(tc, expr, node.span, body)?,
        StructItem::Class(cdecls) => {
            for c in check_class_decls(tc, &cdecls, false)? {
                body.ordered_items
                    .push(SigOrderedItem::Class(c.name.clone()));
                body.dynamic_slots.push(DynamicSlot::Class(c.name.clone()));
                body.classes.insert(c.name.clone(), c);
            }
        }
        StructItem::ClassType(ctdecls) => {
            for ct in check_class_type_decls(tc, &ctdecls, false)? {
                body.ordered_items
                    .push(SigOrderedItem::ClassType(ct.name.clone()));
                body.class_types.insert(ct.name.clone(), ct);
            }
        }
        StructItem::FloatingAttr(_) | StructItem::Extension { .. } => {}
    }
    Ok(())
}

/// Exports elaborated [`TypeDeclInfo`]s and their ctors/fields into `body`.
///
/// # Arguments
/// * `infos` - Elaborated [`TypeDeclInfo`] slice.
/// * `body` - Mutable [`ModuleSigBody`].
fn export_type_decls_to_body(infos: &[TypeDeclInfo], body: &mut ModuleSigBody) {
    for tinfo in infos {
        body.types.insert(tinfo.display_name.clone(), tinfo.stamp);
        body.ordered_items.push(SigOrderedItem::Type(
            tinfo.display_name.clone(),
            tinfo.stamp,
        ));
        match &tinfo.kind {
            SemTypeKind::Variant(ctors) => {
                for c in ctors {
                    body.ctors.insert(c.name.clone(), c.clone());
                }
            }
            SemTypeKind::Record(fields) => {
                for f in fields {
                    body.fields.insert(f.name.clone(), f.clone());
                }
            }
            SemTypeKind::Abstract
            | SemTypeKind::Alias(_)
            | SemTypeKind::Open
            | SemTypeKind::External(_) => {}
        }
    }
}

/// Checks and exports a non-recursive `module` structure item into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `mb` - Surface [`ModuleBinding`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on module errors.
fn export_struct_module(
    tc: &mut TypeChecker<'_>,
    mb: &ModuleBinding,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    if let Some((mname, mstamp, msig)) = check_module_binding(tc, mb)? {
        body.modules.insert(
            mname.clone(),
            SigModuleEntry {
                stamp: mstamp,
                sig_id: msig,
            },
        );
        body.ordered_items
            .push(SigOrderedItem::Module(mname.clone()));
        body.dynamic_slots.push(DynamicSlot::Module(mname));
    }
    Ok(())
}

/// Checks and exports a `module rec` structure item into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on `module rec` errors.
fn export_struct_rec_modules(
    tc: &mut TypeChecker<'_>,
    rec_list: &[RecModuleBinding],
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    for (mname, mstamp, msig) in check_rec_modules(tc, rec_list)? {
        body.modules.insert(
            mname.clone(),
            SigModuleEntry {
                stamp: mstamp,
                sig_id: msig,
            },
        );
        body.ordered_items
            .push(SigOrderedItem::Module(mname.clone()));
        body.dynamic_slots.push(DynamicSlot::Module(mname));
    }
    Ok(())
}

/// Checks and exports a `module type` structure item into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - [`olang_syntax::ast::ModTypeName`].
/// * `sig_ty` - Optional [`ModTypeId`].
/// * `span` - Item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid module types.
fn export_struct_mod_type(
    tc: &mut TypeChecker<'_>,
    name: &olang_syntax::ast::ModTypeName,
    sig_ty: Option<ModTypeId>,
    span: SourceSpan,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let sid = if let Some(mt) = sig_ty {
        check_mod_type(tc, mt)?
    } else {
        tc.arena.alloc_sig(SemSig::Structure(Box::default()))
    };
    let key = mod_type_name_str(name).to_owned();
    let sym = tc.symbols.record_def(
        Namespace::ModuleType,
        &key,
        Some(tc.source_map.resolve_offset(span.start())),
        None,
    );
    tc.env.insert_mod_type(key.clone(), sid, Some(sym));
    body.mod_types.insert(key.clone(), sid);
    body.ordered_items
        .push(SigOrderedItem::ModuleType(key, sig_ty.map(|_| sid)));
    Ok(())
}

/// Evaluates `include expr` inside a structure and splices its exports into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `expr` - Included [`ModExprId`].
/// * `span` - Item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] if `expr` is a functor or ill-typed.
fn include_struct_expr(
    tc: &mut TypeChecker<'_>,
    expr: ModExprId,
    span: SourceSpan,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let (_, sig_id, _) = check_mod_expr(tc, expr)?;
    let SemSig::Structure(inc_body) = tc.arena.get_sig(sig_id)?.clone() else {
        return Err(sig_err(
            tc,
            span,
            "include",
            "cannot 'include' a functor without applying it",
        ));
    };
    tc.env.open_sig_body(&inc_body);
    splice_sig_body(body, &inc_body);
    Ok(())
}

/// Checks a `.mli` or `sig ... end` sequence of [`SigItemId`]s, returning the resulting [`ModuleSigBody`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - Ordered [`SigItemId`] slice.
///
/// # Returns
/// Elaborated [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid signature items.
pub fn check_sig_items(
    tc: &mut TypeChecker<'_>,
    items: &[SigItemId],
) -> OlangResult<ModuleSigBody> {
    let mut body = ModuleSigBody::default();
    tc.env.push_scope();
    let res = check_sig_items_in_current_scope(tc, items, &mut body);
    tc.env.pop_scope();
    res?;
    Ok(body)
}

/// Elaborates [`SigItemId`]s into `body` within the caller's scope.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `items` - [`SigItemId`] slice.
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid signature items.
pub fn check_sig_items_in_current_scope(
    tc: &mut TypeChecker<'_>,
    items: &[SigItemId],
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    for &sid in items {
        check_single_sig_item(tc, sid, body)?;
    }
    Ok(())
}

/// Elaborates and exports a `val name : ty` specification into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - [`olang_syntax::ast::ValueName`].
/// * `ty` - [`olang_types::compiler::TypeExprId`].
/// * `span` - Item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid type expressions.
fn export_sig_value(
    tc: &mut TypeChecker<'_>,
    name: &olang_syntax::ast::ValueName,
    ty: olang_types::compiler::TypeExprId,
    span: SourceSpan,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    tc.type_var_env.clear();
    let saved = tc.level;
    tc.level = saved.next_nested();
    let lowered = tc.lower_type_expr(ty)?;
    tc.level = saved;
    let scheme = generalize(
        tc.arena,
        lowered,
        saved,
        crate::types::Expansiveness::NonExpansive,
    )?;
    let key = value_name_key(name);
    let sym = tc.symbols.record_def(
        Namespace::Value,
        &key,
        Some(tc.source_map.resolve_offset(span.start())),
        Some(scheme.clone()),
    );
    tc.env.insert_value(key.clone(), scheme.clone(), Some(sym));
    body.values.insert(
        key.clone(),
        SigValueEntry {
            scheme,
            symbol_id: Some(sym),
        },
    );
    body.ordered_items.push(SigOrderedItem::Value(key.clone()));
    body.dynamic_slots.push(DynamicSlot::Value(key));
    Ok(())
}

/// Elaborates one [`SigItemId`] into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `sid` - [`SigItemId`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid signature items.
fn check_single_sig_item(
    tc: &mut TypeChecker<'_>,
    sid: SigItemId,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let node = tc.ast.get(sid)?.clone();
    match node.kind {
        SigItem::Value { name, ty } => export_sig_value(tc, &name, ty, node.span, body)?,
        SigItem::External(ext) => {
            let (key, scheme) = tc.register_external_decl(&ext)?;
            body.values.insert(
                key.clone(),
                SigValueEntry {
                    scheme,
                    symbol_id: None,
                },
            );
            body.ordered_items.push(SigOrderedItem::Value(key.clone()));
            body.dynamic_slots.push(DynamicSlot::Value(key));
        }
        SigItem::Type { rec_flag, decls } => {
            let infos = tc.register_type_decls(rec_flag, &decls, None)?;
            export_type_decls_to_body(&infos, body);
        }
        SigItem::TypeExt(ext) => {
            for c in tc.register_type_extension(&ext)? {
                body.ctors.insert(c.name.clone(), c);
            }
        }
        SigItem::Exception(exn) => {
            let c = tc.register_exception_decl(&exn)?;
            body.ordered_items
                .push(SigOrderedItem::Exception(c.name.clone()));
            body.dynamic_slots
                .push(DynamicSlot::Exception(c.name.clone()));
            body.ctors.insert(c.name.clone(), c);
        }
        SigItem::Module {
            name,
            params,
            sig_ty,
        } => export_sig_module(tc, name.as_ref(), &params, sig_ty, node.span, body)?,
        SigItem::RecModule(specs) => check_sig_rec_modules(tc, &specs, body)?,
        SigItem::ModuleType { name, sig_ty } => export_sig_mod_type(tc, &name, sig_ty, body)?,
        SigItem::Open { path, .. } => {
            let (_, sig_id, _) =
                tc.env
                    .resolve_mod_path(tc.arena, &path, tc.source_map, node.span, tc.symbols)?;
            if let SemSig::Structure(sbody) = tc.arena.get_sig(sig_id)?.clone() {
                tc.env.open_sig_body(&sbody);
            }
        }
        SigItem::Include(mt_id) => {
            let sid = check_mod_type(tc, mt_id)?;
            if let SemSig::Structure(inc_body) = tc.arena.get_sig(sid)?.clone() {
                tc.env.open_sig_body(&inc_body);
                splice_sig_body(body, &inc_body);
            }
        }
        SigItem::Class(cdecls) => {
            for c in check_class_type_decls(tc, &cdecls, true)? {
                body.ordered_items
                    .push(SigOrderedItem::Class(c.name.clone()));
                body.dynamic_slots.push(DynamicSlot::Class(c.name.clone()));
                body.classes.insert(c.name.clone(), c);
            }
        }
        SigItem::ClassType(ctdecls) => {
            for ct in check_class_type_decls(tc, &ctdecls, false)? {
                body.ordered_items
                    .push(SigOrderedItem::ClassType(ct.name.clone()));
                body.class_types.insert(ct.name.clone(), ct);
            }
        }
        SigItem::FloatingAttr(_) | SigItem::Extension { .. } => {}
    }
    Ok(())
}

/// Elaborates a `module Name ... : Sig` specification into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - Optional [`olang_types::compiler::UpperIdent`].
/// * `params` - [`FunctorParam`] slice.
/// * `sig_ty` - Result [`ModTypeId`].
/// * `span` - Item [`SourceSpan`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid signatures.
fn export_sig_module(
    tc: &mut TypeChecker<'_>,
    name: Option<&olang_types::compiler::UpperIdent>,
    params: &[FunctorParam],
    sig_ty: ModTypeId,
    span: SourceSpan,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let msig = wrap_functor_sig_params(tc, params, sig_ty)?;
    if let Some(uname) = name {
        let mstamp = tc.arena.fresh_stamp();
        let sym = tc.symbols.record_def(
            Namespace::Module,
            uname.as_str(),
            Some(tc.source_map.resolve_offset(span.start())),
            None,
        );
        tc.env
            .insert_module(uname.as_str(), mstamp, msig, Some(sym));
        prefix_abstract_types_in_sig(tc.arena, msig, uname.as_str(), false)?;
        body.modules.insert(
            uname.as_str().to_owned(),
            SigModuleEntry {
                stamp: mstamp,
                sig_id: msig,
            },
        );
        body.ordered_items
            .push(SigOrderedItem::Module(uname.as_str().to_owned()));
        body.dynamic_slots
            .push(DynamicSlot::Module(uname.as_str().to_owned()));
    }
    Ok(())
}

/// Elaborates a `module type Name [= Sig]` specification into `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `name` - [`olang_syntax::ast::ModTypeName`].
/// * `sig_ty` - Optional [`ModTypeId`].
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid module types.
fn export_sig_mod_type(
    tc: &mut TypeChecker<'_>,
    name: &olang_syntax::ast::ModTypeName,
    sig_ty: Option<ModTypeId>,
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let sid = if let Some(mt) = sig_ty {
        check_mod_type(tc, mt)?
    } else {
        tc.arena.alloc_sig(SemSig::Structure(Box::default()))
    };
    let key = mod_type_name_str(name).to_owned();
    tc.env.insert_mod_type(key.clone(), sid, None);
    body.mod_types.insert(key.clone(), sid);
    body.ordered_items
        .push(SigOrderedItem::ModuleType(key, sig_ty.map(|_| sid)));
    Ok(())
}

/// Checks `module rec M1 : S1 and M2 : S2` mutually recursive signature specifications.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `specs` - Slice of `(UpperIdent, ModTypeId)` pairs.
/// * `body` - Mutable [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError`] on invalid recursive module types.
fn check_sig_rec_modules(
    tc: &mut TypeChecker<'_>,
    specs: &[(olang_types::compiler::UpperIdent, ModTypeId)],
    body: &mut ModuleSigBody,
) -> OlangResult<()> {
    let mut placeholders = Vec::with_capacity(specs.len());
    for (uname, _) in specs {
        let st = tc.arena.fresh_stamp();
        let sid = tc.arena.alloc_sig(SemSig::Structure(Box::default()));
        tc.env.insert_module(uname.as_str(), st, sid, None);
        placeholders.push((uname.clone(), st, sid));
    }
    for ((uname, mt_id), (_, st, sid)) in specs.iter().zip(placeholders) {
        let actual_sid = check_mod_type(tc, *mt_id)?;
        let actual_sem = tc.arena.get_sig(actual_sid)?.clone();
        tc.arena.replace_sig(sid, actual_sem)?;
        body.modules.insert(
            uname.as_str().to_owned(),
            SigModuleEntry {
                stamp: st,
                sig_id: sid,
            },
        );
        body.ordered_items
            .push(SigOrderedItem::Module(uname.as_str().to_owned()));
        body.dynamic_slots
            .push(DynamicSlot::Module(uname.as_str().to_owned()));
    }
    Ok(())
}

/// Checks a non-recursive `module Name (P1) [: Sig] = Expr` binding.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `mb` - Surface [`ModuleBinding`].
///
/// # Returns
/// `Ok(Some((name, stamp, sig_id)))` when named, or `Ok(None)` for `module _ = ...`.
///
/// # Errors
/// Returns [`OlangError`] on functor, body, or signature ascription errors.
pub fn check_module_binding(
    tc: &mut TypeChecker<'_>,
    mb: &ModuleBinding,
) -> OlangResult<Option<(String, StampId, SigId)>> {
    let (mstamp, final_sig) = check_functor_params_and_body(
        tc,
        &mb.params,
        mb.sig_ty,
        mb.expr,
        mb.name
            .as_ref()
            .map(olang_types::compiler::UpperIdent::as_str),
        mb.span,
    )?;
    if let Some(uname) = &mb.name {
        let sym = tc.symbols.record_def(
            Namespace::Module,
            uname.as_str(),
            Some(tc.source_map.resolve_offset(mb.span.start())),
            None,
        );
        tc.env
            .insert_module(uname.as_str(), mstamp, final_sig, Some(sym));
        return Ok(Some((uname.as_str().to_owned(), mstamp, final_sig)));
    }
    Ok(None)
}

/// Recursively elaborates shorthand functor parameters `(X : S) () ... [: RetSig] = Body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `params` - Remaining [`FunctorParam`] slice.
/// * `ret_sig` - Optional result signature annotation [`ModTypeId`].
/// * `body_expr` - Body [`ModExprId`].
/// * `mod_display_name` - Optional bound module name for sealing abstract type display names (`"A.t"`).
/// * `span` - Binding [`SourceSpan`].
///
/// # Returns
/// Pair `(module_stamp, sig_id)`.
///
/// # Errors
/// Returns [`OlangError`] on body or signature subsumption mismatch.
fn check_functor_params_and_body(
    tc: &mut TypeChecker<'_>,
    params: &[FunctorParam],
    ret_sig: Option<ModTypeId>,
    body_expr: ModExprId,
    mod_display_name: Option<&str>,
    span: SourceSpan,
) -> OlangResult<(StampId, SigId)> {
    if let Some((first, rest)) = params.split_first() {
        tc.env.push_scope();
        let sem_param = match first {
            FunctorParam::Unit => SemFunctorParam::Unit,
            FunctorParam::Named { name, sig_ty } => {
                let psid = check_mod_type(tc, *sig_ty)?;
                let pstamp = tc.arena.fresh_stamp();
                let bound_psid = if let Some(uname) = name {
                    let fresh_psid = freshen_functor_param_sig(tc.arena, psid, uname.as_str())?;
                    tc.env
                        .insert_module(uname.as_str(), pstamp, fresh_psid, None);
                    fresh_psid
                } else {
                    psid
                };
                SemFunctorParam::Named {
                    name: name.clone(),
                    param_stamp: pstamp,
                    sig_id: bound_psid,
                }
            }
        };
        let inner_res = check_functor_params_and_body(tc, rest, ret_sig, body_expr, None, span);
        tc.env.pop_scope();
        let (_, body_sig) = inner_res?;
        let f_stamp = tc.arena.fresh_stamp();
        let f_sig = tc.arena.alloc_sig(SemSig::Functor {
            param: sem_param,
            result: body_sig,
        });
        return Ok((f_stamp, f_sig));
    }

    let (est, impl_sig, _) = check_mod_expr(tc, body_expr)?;
    if let Some(ascribed_id) = ret_sig {
        let target_sig = check_mod_type(tc, ascribed_id)?;
        let _ = check_sig_subsumption(tc, impl_sig, target_sig, span)?;
        let sealed = seal_ascribed_signature(tc.arena, target_sig, mod_display_name)?;
        return Ok((est, sealed));
    }
    if let Some(mname) = mod_display_name {
        let is_alias = matches!(tc.ast.get(body_expr)?.kind, ModExpr::Path(_));
        if !is_alias {
            prefix_abstract_types_in_sig(tc.arena, impl_sig, mname, true)?;
        }
    }
    Ok((est, impl_sig))
}

/// Checks a surface [`ModExprId`], returning `(module_stamp, sig_id, display_name)`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `id` - Surface [`ModExprId`].
///
/// # Returns
/// Triple `(StampId, SigId, display_name)`.
///
/// # Errors
/// Returns [`OlangError`] on unbound modules, functor arity/signature mismatch, or ill-typed structures.
pub fn check_mod_expr(
    tc: &mut TypeChecker<'_>,
    id: ModExprId,
) -> OlangResult<(StampId, SigId, String)> {
    let node = tc.ast.get(id)?.clone();
    match node.kind {
        ModExpr::Path(mp) => {
            tc.env
                .resolve_mod_path(tc.arena, &mp, tc.source_map, node.span, tc.symbols)
        }
        ModExpr::Struct(items) => {
            tc.env.push_scope();
            let res = check_struct_items(tc, &items);
            tc.env.pop_scope();
            let body = res?;
            let sig_id = tc.arena.alloc_sig(SemSig::Structure(Box::new(body)));
            let stamp = tc.arena.fresh_stamp();
            tc.env.register_module_stamp(stamp, sig_id);
            Ok((stamp, sig_id, String::from("$struct")))
        }
        ModExpr::Functor { param, body } => {
            let (st, sig_id) =
                check_functor_params_and_body(tc, &[param], None, body, None, node.span)?;
            Ok((st, sig_id, String::from("$functor")))
        }
        ModExpr::Apply { functor, arg } => check_functor_apply(tc, functor, arg, node.span),
        ModExpr::Constraint { expr, sig_ty } => {
            let (st, impl_sig, disp) = check_mod_expr(tc, expr)?;
            let target_sig = check_mod_type(tc, sig_ty)?;
            let _ = check_sig_subsumption(tc, impl_sig, target_sig, node.span)?;
            let sealed = seal_ascribed_signature(tc.arena, target_sig, None)?;
            tc.env.register_module_stamp(st, sealed);
            Ok((st, sealed, disp))
        }
        ModExpr::Unpack { expr, sig_ty } => {
            let expr_ty = tc.check_expr(expr, None)?;
            if let Some(pkg) = sig_ty {
                let pkg_ty = tc.lower_package_type(&pkg, node.span)?;
                let site = span_to_site(tc.source_map, node.span);
                unify(tc.arena, expr_ty, pkg_ty, UnifyMode::Standard, &site)?;
            }
            let root = tc.arena.repr(expr_ty)?;
            if let Ty::Package {
                sig_id,
                constraints,
                ..
            } = tc.arena.get(root)?.clone()
            {
                let unpacked_sig = refine_unpacked_package_sig(tc.arena, sig_id, &constraints)?;
                let fresh_st = tc.arena.fresh_stamp();
                tc.env.register_module_stamp(fresh_st, unpacked_sig);
                return Ok((fresh_st, unpacked_sig, String::from("$unpack")));
            }
            Err(sig_err(
                tc,
                node.span,
                "(val ...)",
                "unpacked expression does not have a first-class module package type",
            ))
        }
    }
}

/// Checks applicative `F (A)` vs generative `F ()` functor application!
///
/// * Applicative `F(A)` when `A` is a pure module path memoizes deterministic stamps (`F(A).t == F(A).t`).
/// * Generative `F ()` (or `F (struct ... end)` non-path argument) mints fresh abstract type stamps!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `functor` - Functor [`ModExprId`].
/// * `arg` - `Some(arg_id)` for `F(A)` or `None` for generative `F ()`.
/// * `span` - Application [`SourceSpan`].
///
/// # Returns
/// Triple `(result_stamp, result_sig, display_name)`.
///
/// # Errors
/// Returns [`OlangError`] on non-functor callee, unit/named mismatch, or argument signature mismatch.
fn check_functor_apply(
    tc: &mut TypeChecker<'_>,
    functor: ModExprId,
    arg: Option<ModExprId>,
    span: SourceSpan,
) -> OlangResult<(StampId, SigId, String)> {
    let (f_stamp, f_sig, f_disp) = check_mod_expr(tc, functor)?;
    let SemSig::Functor { param, result } = tc.arena.get_sig(f_sig)?.clone() else {
        return Err(sig_err(
            tc,
            span,
            &f_disp,
            "module expression is not a functor and cannot be applied",
        ));
    };

    match (param, arg) {
        (SemFunctorParam::Unit, None) => {
            let fresh_app_stamp = tc.arena.fresh_stamp();
            let empty_sig = tc.arena.alloc_sig(SemSig::Structure(Box::default()));
            let gen_sig = substitute_functor_result_sig(
                tc.arena,
                result,
                &FunctorSubstSpec {
                    param_stamp: StampId::new(0),
                    formal_param_sig: None,
                    arg_sig: empty_sig,
                    functor_stamp: f_stamp,
                    arg_stamp: fresh_app_stamp,
                    display_prefix: &f_disp,
                    applicative: false,
                },
            )?;
            tc.env.register_module_stamp(fresh_app_stamp, gen_sig);
            Ok((fresh_app_stamp, gen_sig, format!("{f_disp}()")))
        }
        (
            SemFunctorParam::Named {
                param_stamp,
                sig_id: expected_param_sig,
                ..
            },
            Some(arg_id),
        ) => {
            let is_pure_path = matches!(tc.ast.get(arg_id)?.kind, ModExpr::Path(_));
            let (a_stamp, a_sig, a_disp) = check_mod_expr(tc, arg_id)?;
            let _ = check_sig_subsumption(tc, a_sig, expected_param_sig, span)?;
            let app_disp = format!("{f_disp}({a_disp})");
            let app_stamp = if is_pure_path {
                tc.arena.applicative_stamp(f_stamp, a_stamp, "$mod")
            } else {
                tc.arena.fresh_stamp()
            };
            let inst_sig = substitute_functor_result_sig(
                tc.arena,
                result,
                &FunctorSubstSpec {
                    param_stamp,
                    formal_param_sig: Some(expected_param_sig),
                    arg_sig: a_sig,
                    functor_stamp: f_stamp,
                    arg_stamp: a_stamp,
                    display_prefix: &app_disp,
                    applicative: is_pure_path,
                },
            )?;
            tc.env.register_module_stamp(app_stamp, inst_sig);
            Ok((app_stamp, inst_sig, app_disp))
        }
        _ => Err(sig_err(
            tc,
            span,
            &f_disp,
            "applicative vs generative '()' functor argument mismatch",
        )),
    }
}

/// Checks a surface [`ModTypeId`] into a semantic [`SigId`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `id` - Surface [`ModTypeId`].
///
/// # Returns
/// Elaborated [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] on unbound module types or invalid `with` constraints.
pub fn check_mod_type(tc: &mut TypeChecker<'_>, id: ModTypeId) -> OlangResult<SigId> {
    let node = tc.ast.get(id)?.clone();
    match node.kind {
        ModType::Path(qmt) => {
            tc.env
                .resolve_mod_type(tc.arena, &qmt, tc.source_map, node.span, tc.symbols)
        }
        ModType::Sig(items) => {
            let body = check_sig_items(tc, &items)?;
            Ok(tc.arena.alloc_sig(SemSig::Structure(Box::new(body))))
        }
        ModType::Functor { param, result } => wrap_functor_sig_params(tc, &[param], result),
        ModType::With { base, constraints } => {
            let base_sig = check_mod_type(tc, base)?;
            apply_with_constraints(tc, base_sig, &constraints, node.span)
        }
        ModType::ModuleTypeOf(mexpr) => {
            let (_, sig_id, _) = check_mod_expr(tc, mexpr)?;
            Ok(sig_id)
        }
        ModType::Alias(mp) => {
            let (_, sig_id, _) =
                tc.env
                    .resolve_mod_path(tc.arena, &mp, tc.source_map, node.span, tc.symbols)?;
            Ok(sig_id)
        }
    }
}

/// Wraps `result` inside zero or more [`FunctorParam`] layers.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `params` - [`FunctorParam`] slice.
/// * `result` - Inner [`ModTypeId`].
///
/// # Returns
/// Functor or structure [`SigId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid parameter or result signatures.
fn wrap_functor_sig_params(
    tc: &mut TypeChecker<'_>,
    params: &[FunctorParam],
    result: ModTypeId,
) -> OlangResult<SigId> {
    if let Some((first, rest)) = params.split_first() {
        tc.env.push_scope();
        let sem_param = match first {
            FunctorParam::Unit => SemFunctorParam::Unit,
            FunctorParam::Named { name, sig_ty } => {
                let psid = check_mod_type(tc, *sig_ty)?;
                let pst = tc.arena.fresh_stamp();
                let bound_psid = if let Some(uname) = name {
                    let fresh_psid = freshen_functor_param_sig(tc.arena, psid, uname.as_str())?;
                    tc.env.insert_module(uname.as_str(), pst, fresh_psid, None);
                    fresh_psid
                } else {
                    psid
                };
                SemFunctorParam::Named {
                    name: name.clone(),
                    param_stamp: pst,
                    sig_id: bound_psid,
                }
            }
        };
        let inner = wrap_functor_sig_params(tc, rest, result);
        tc.env.pop_scope();
        let res_id = inner?;
        return Ok(tc.arena.alloc_sig(SemSig::Functor {
            param: sem_param,
            result: res_id,
        }));
    }
    check_mod_type(tc, result)
}

/// Applies `with type =`, `with type :=`, `with module =`, and `with module :=` constraints to `base_sig`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `base_sig` - Base [`SigId`].
/// * `constraints` - [`WithConstraint`] slice.
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// Refined [`SigId`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if a constrained component is missing.
fn apply_with_constraints(
    tc: &mut TypeChecker<'_>,
    base_sig: SigId,
    constraints: &[WithConstraint],
    span: SourceSpan,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = tc.arena.get_sig(base_sig)?.clone() else {
        return Err(sig_err(
            tc,
            span,
            "with",
            "cannot apply 'with' constraints to a functor signature",
        ));
    };
    let mut stamp_subst: BTreeMap<StampId, TypeId> = BTreeMap::new();
    for c in constraints {
        apply_one_with_constraint(tc, c, &mut body, &mut stamp_subst, span)?;
    }
    if !stamp_subst.is_empty() {
        rewrite_body_stamps(tc.arena, &mut body, &stamp_subst)?;
    }
    Ok(tc.arena.alloc_sig(SemSig::Structure(body)))
}

/// Applies one [`WithConstraint`] to `body` and `stamp_subst`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `c` - Surface [`WithConstraint`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `stamp_subst` - Accumulated `StampId -> TypeId` map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing components.
fn apply_one_with_constraint(
    tc: &mut TypeChecker<'_>,
    c: &WithConstraint,
    body: &mut ModuleSigBody,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    match c {
        WithConstraint::TypeEq {
            params,
            path,
            private_flag,
            ty,
        } => {
            let tname = path.name.as_str();
            let Some(&old_stamp) = body.types.get(tname) else {
                return Err(sig_err(tc, span, tname, "unbound type in 'with type'"));
            };
            tc.type_var_env.clear();
            let mut pvars = Vec::with_capacity(params.len());
            for p in params {
                let (v, vty) = tc.arena.fresh_var(TypeLevel::ROOT);
                if let Some(n) = &p.name {
                    tc.type_var_env.insert(n.clone(), vty);
                }
                pvars.push(v);
            }
            let rhs_ty = tc.lower_type_expr(*ty)?;
            let new_stamp = tc.arena.fresh_stamp();
            tc.arena.register_type_decl(TypeDeclInfo {
                stamp: new_stamp,
                display_name: tname.to_owned(),
                param_vars: pvars,
                variances: params.iter().map(|p| p.variance).collect(),
                injectivities: params.iter().map(|p| p.injectivity).collect(),
                manifest: Some(rhs_ty),
                kind: SemTypeKind::Alias(rhs_ty),
                private_flag: *private_flag,
                unboxed: UnboxedFlag::Boxed,
                local_scope_depth: None,
            });
            body.types.insert(tname.to_owned(), new_stamp);
            for item in &mut body.ordered_items {
                if let SigOrderedItem::Type(n, st) = item
                    && n == tname
                {
                    *st = new_stamp;
                }
            }
            if params.is_empty() {
                stamp_subst.insert(old_stamp, rhs_ty);
            }
        }
        WithConstraint::TypeSubst { params, path, ty } => {
            let tname = path.name.as_str();
            let Some(old_stamp) = body.types.remove(tname) else {
                return Err(sig_err(tc, span, tname, "unbound type in 'with type :='"));
            };
            body.ordered_items
                .retain(|it| !matches!(it, SigOrderedItem::Type(n, _) if n == tname));
            tc.type_var_env.clear();
            for p in params {
                let (_, vty) = tc.arena.fresh_var(TypeLevel::ROOT);
                if let Some(n) = &p.name {
                    tc.type_var_env.insert(n.clone(), vty);
                }
            }
            let rhs_ty = tc.lower_type_expr(*ty)?;
            stamp_subst.insert(old_stamp, rhs_ty);
        }
        WithConstraint::ModuleEq { path, target } => {
            let mname = terminal_mod_name(path);
            let (tst, tsig, _) =
                tc.env
                    .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
            if !body.modules.contains_key(&mname) {
                return Err(sig_err(tc, span, &mname, "unbound module in 'with module'"));
            }
            body.modules.insert(
                mname,
                SigModuleEntry {
                    stamp: tst,
                    sig_id: tsig,
                },
            );
        }
        WithConstraint::ModuleSubst { path, target } => {
            apply_with_module_subst(tc, path, target, body, stamp_subst, span)?;
        }
    }
    Ok(())
}

/// Applies a destructive `with module M := Target` substitution to `body`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `path` - Erased [`ModPath`].
/// * `target` - Replacement [`ModPath`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `stamp_subst` - Accumulated `StampId -> TypeId` substitution map.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if `path` is missing.
fn apply_with_module_subst(
    tc: &mut TypeChecker<'_>,
    path: &ModPath,
    target: &ModPath,
    body: &mut ModuleSigBody,
    stamp_subst: &mut BTreeMap<StampId, TypeId>,
    span: SourceSpan,
) -> OlangResult<()> {
    let mname = terminal_mod_name(path);
    let (_, tsig, _) =
        tc.env
            .resolve_mod_path(tc.arena, target, tc.source_map, span, tc.symbols)?;
    let Some(removed) = body.modules.remove(&mname) else {
        return Err(sig_err(
            tc,
            span,
            &mname,
            "unbound module in 'with module :='",
        ));
    };
    body.ordered_items
        .retain(|it| !matches!(it, SigOrderedItem::Module(n) if n == &mname));
    body.dynamic_slots
        .retain(|s| !matches!(s, DynamicSlot::Module(n) if n == &mname));
    if let (SemSig::Structure(old_m), SemSig::Structure(new_m)) = (
        tc.arena.get_sig(removed.sig_id)?.clone(),
        tc.arena.get_sig(tsig)?.clone(),
    ) {
        for (tn, &ost) in &old_m.types {
            if let Some(&nst) = new_m.types.get(tn) {
                let repl = tc.arena.alloc(Ty::Constr {
                    stamp: nst,
                    display_name: tn.clone(),
                    args: Vec::new(),
                });
                stamp_subst.insert(ost, repl);
            }
        }
    }
    Ok(())
}

/// Verifies `impl_sig <: target_sig` signature conformance and computes the runtime [`ModuleCoercion`]!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_sig` - Implementation [`SigId`].
/// * `target_sig` - Expected signature [`SigId`].
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// [`ModuleCoercion`] mapping exported dynamic slots to implementation slot indices.
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if any required value, type, or submodule is missing or incompatible.
pub fn check_sig_subsumption(
    tc: &mut TypeChecker<'_>,
    impl_sig: SigId,
    target_sig: SigId,
    span: SourceSpan,
) -> OlangResult<ModuleCoercion> {
    let left = tc.arena.get_sig(impl_sig)?.clone();
    let right = tc.arena.get_sig(target_sig)?.clone();
    match (left, right) {
        (
            SemSig::Functor {
                param: p_impl,
                result: r_impl,
            },
            SemSig::Functor {
                param: p_targ,
                result: r_targ,
            },
        ) => {
            match (p_impl, p_targ) {
                (SemFunctorParam::Unit, SemFunctorParam::Unit) => {}
                (
                    SemFunctorParam::Named { sig_id: s_impl, .. },
                    SemFunctorParam::Named {
                        name: t_name,
                        sig_id: s_targ,
                        ..
                    },
                ) => {
                    let _ = check_sig_subsumption(tc, s_targ, s_impl, span)?;
                    let r_impl_aligned = if t_name.is_some() {
                        align_functor_result_param_stamps(tc.arena, r_impl, s_impl, s_targ)?
                    } else {
                        r_impl
                    };
                    return check_sig_subsumption(tc, r_impl_aligned, r_targ, span);
                }
                _ => {
                    return Err(sig_err(
                        tc,
                        span,
                        "functor",
                        "functor parameter generativity mismatch",
                    ));
                }
            }
            check_sig_subsumption(tc, r_impl, r_targ, span)
        }
        (SemSig::Structure(ibody), SemSig::Structure(tbody)) => {
            check_structure_subsumption(tc, &ibody, &tbody, span)
        }
        _ => Err(sig_err(
            tc,
            span,
            "module",
            "structure vs functor signature mismatch",
        )),
    }
}

/// Verifies `ibody <: tbody` structure signature conformance and computes [`ModuleCoercion`].
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `ibody` - Implementation [`ModuleSigBody`].
/// * `tbody` - Target [`ModuleSigBody`].
/// * `span` - [`SourceSpan`] for error reporting.
///
/// # Returns
/// [`ModuleCoercion`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] on missing or incompatible components.
fn check_structure_subsumption(
    tc: &mut TypeChecker<'_>,
    ibody: &ModuleSigBody,
    tbody: &ModuleSigBody,
    span: SourceSpan,
) -> OlangResult<ModuleCoercion> {
    let mut type_align: BTreeMap<StampId, TypeId> = BTreeMap::new();
    for (tname, &targ_stamp) in &tbody.types {
        let Some(&impl_stamp) = ibody.types.get(tname) else {
            return Err(sig_err(
                tc,
                span,
                tname,
                "missing required type declaration",
            ));
        };
        let targ_decl = tc.arena.get_type_decl(targ_stamp).cloned();
        let impl_decl = tc.arena.get_type_decl(impl_stamp).cloned();
        if let (Some(td), Some(id)) = (&targ_decl, &impl_decl) {
            if td.param_vars.len() != id.param_vars.len() {
                return Err(sig_err(tc, span, tname, "type constructor arity mismatch"));
            }
            if let Some(tman) = td.manifest {
                let impl_ty = id.manifest.unwrap_or_else(|| {
                    tc.arena.alloc(Ty::Constr {
                        stamp: impl_stamp,
                        display_name: id.display_name.clone(),
                        args: Vec::new(),
                    })
                });
                let site = span_to_site(tc.source_map, span);
                unify(tc.arena, impl_ty, tman, UnifyMode::Standard, &site)
                    .map_err(|_| sig_err(tc, span, tname, "manifest type equation mismatch"))?;
            }
            let impl_con = tc.arena.alloc(Ty::Constr {
                stamp: impl_stamp,
                display_name: id.display_name.clone(),
                args: Vec::new(),
            });
            type_align.insert(targ_stamp, impl_con);
        }
    }

    for (vname, targ_val) in &tbody.values {
        let Some(impl_val) = ibody.values.get(vname) else {
            return Err(sig_err(tc, span, vname, "missing required value component"));
        };
        check_scheme_instance(
            tc,
            &impl_val.scheme,
            &targ_val.scheme,
            &type_align,
            vname,
            span,
        )?;
    }

    let mut sub_by_name = BTreeMap::new();
    for (mname, targ_mod) in &tbody.modules {
        let Some(impl_mod) = ibody.modules.get(mname) else {
            return Err(sig_err(tc, span, mname, "missing required submodule"));
        };
        let is_struct = matches!(tc.arena.get_sig(impl_mod.sig_id), Ok(SemSig::Structure(_)))
            && matches!(tc.arena.get_sig(targ_mod.sig_id), Ok(SemSig::Structure(_)));
        let sub_c = check_sig_subsumption(tc, impl_mod.sig_id, targ_mod.sig_id, span)?;
        if is_struct {
            sub_by_name.insert(mname.clone(), sub_c);
        }
    }

    let mut slot_map = Vec::with_capacity(tbody.dynamic_slots.len());
    let mut sub_coercions = BTreeMap::new();
    for (exp_idx, exported) in tbody.dynamic_slots.iter().enumerate() {
        let src_idx = ibody
            .dynamic_slots
            .iter()
            .rposition(|s| s == exported)
            .unwrap_or(0);
        slot_map.push(src_idx);
        if let DynamicSlot::Module(mname) = exported
            && let Some(sub_c) = sub_by_name.get(mname)
        {
            sub_coercions.insert(exp_idx, sub_c.clone());
        }
    }
    Ok(ModuleCoercion {
        exported_to_source_slots: slot_map,
        sub_coercions,
    })
}

/// Verifies that `impl_scheme` is at least as polymorphic as `targ_scheme` under `type_align`.
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `impl_scheme` - Implementation [`TypeScheme`].
/// * `targ_scheme` - Target signature [`TypeScheme`].
/// * `type_align` - Abstract-to-implementation stamp substitution map.
/// * `vname` - Component name for error reporting.
/// * `span` - [`SourceSpan`].
///
/// # Errors
/// Returns [`OlangError::ModuleSignatureMismatch`] if `impl_scheme` cannot instantiate to `targ_scheme`.
fn check_scheme_instance(
    tc: &mut TypeChecker<'_>,
    impl_scheme: &TypeScheme,
    targ_scheme: &TypeScheme,
    type_align: &BTreeMap<StampId, TypeId>,
    vname: &str,
    span: SourceSpan,
) -> OlangResult<()> {
    let snap = tc.arena.snapshot();
    let inst_impl = tc.arena.instantiate(impl_scheme, tc.level.next_nested())?;
    let mut skolem_subst = BTreeMap::new();
    for &qv in &targ_scheme.vars {
        let (_, sk_ty) =
            tc.arena
                .fresh_skolem("$sig", u32::MAX, crate::types::SkolemOrigin::PolyCheck);
        skolem_subst.insert(qv, sk_ty);
    }
    let skolemized_targ = tc.arena.substitute_vars(
        targ_scheme.body,
        &skolem_subst,
        &mut BTreeMap::new(),
        &mut BTreeMap::new(),
    )?;
    let aligned_targ = replace_stamps_in_ty(tc.arena, skolemized_targ, type_align)?;
    let site = span_to_site(tc.source_map, span);
    let ok = unify(
        tc.arena,
        inst_impl,
        aligned_targ,
        UnifyMode::Standard,
        &site,
    )
    .is_ok();
    tc.arena.rollback(snap);
    if !ok {
        return Err(sig_err(
            tc,
            span,
            vname,
            "value type does not match signature specification",
        ));
    }
    Ok(())
}

/// Seals abstract types in `target_sig` with fresh generative stamps (e.g. `A.t` vs `B.t`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `target_sig` - Target [`SigId`].
/// * `mod_prefix` - Optional module prefix (`Some("A")` -> `"A.t"`).
///
/// # Returns
/// Cloned and sealed [`SigId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn seal_ascribed_signature(
    arena: &mut TypeArena,
    target_sig: SigId,
    mod_prefix: Option<&str>,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = arena.get_sig(target_sig)?.clone() else {
        return Ok(target_sig);
    };
    let mut stamp_subst = BTreeMap::new();
    for (tname, &old_stamp) in &body.types.clone() {
        if let Some(decl) = arena.get_type_decl(old_stamp).cloned()
            && decl.manifest.is_none()
            && matches!(decl.kind, SemTypeKind::Abstract)
        {
            let fresh = arena.fresh_stamp();
            let disp = mod_prefix.map_or_else(|| tname.clone(), |p| format!("{p}.{tname}"));
            arena.register_type_decl(TypeDeclInfo {
                stamp: fresh,
                display_name: disp.clone(),
                ..decl
            });
            body.types.insert(tname.clone(), fresh);
            for item in &mut body.ordered_items {
                if let SigOrderedItem::Type(n, st) = item
                    && n == tname
                {
                    *st = fresh;
                }
            }
            let repl = arena.alloc(Ty::Constr {
                stamp: fresh,
                display_name: disp,
                args: Vec::new(),
            });
            stamp_subst.insert(old_stamp, repl);
        }
    }
    if !stamp_subst.is_empty() {
        rewrite_body_stamps(arena, &mut body, &stamp_subst)?;
    }
    Ok(arena.alloc_sig(SemSig::Structure(body)))
}

/// Clones `sig_id` with freshly minted `<prefix>.<tname>` abstract type stamps for a named functor parameter.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Original elaborated parameter [`SigId`].
/// * `prefix` - Formal parameter name (`"H"`, `"H1"`, `"S"`).
///
/// # Returns
/// Freshly allocated [`SigId`] whose abstract types do not alias shared signature declarations.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn freshen_functor_param_sig(
    arena: &mut TypeArena,
    sig_id: SigId,
    prefix: &str,
) -> OlangResult<SigId> {
    let SemSig::Structure(mut body) = arena.get_sig(sig_id)?.clone() else {
        return Ok(sig_id);
    };
    let mut subst = BTreeMap::new();
    for (tname, &old_st) in &body.types.clone() {
        if let Some(decl) = arena.get_type_decl(old_st).cloned()
            && decl.manifest.is_none()
        {
            let new_st = arena.fresh_stamp();
            let new_disp = format!("{prefix}.{tname}");
            arena.register_type_decl(TypeDeclInfo {
                stamp: new_st,
                display_name: new_disp.clone(),
                ..decl
            });
            body.types.insert(tname.clone(), new_st);
            for item in &mut body.ordered_items {
                if let SigOrderedItem::Type(n, st) = item
                    && n == tname
                {
                    *st = new_st;
                }
            }
            let updated_ty = arena.alloc(Ty::Constr {
                stamp: new_st,
                display_name: new_disp,
                args: Vec::new(),
            });
            subst.insert(old_st, updated_ty);
        }
    }
    if !subst.is_empty() {
        rewrite_body_stamps(arena, &mut body, &subst)?;
    }
    Ok(arena.alloc_sig(SemSig::Structure(body)))
}

/// Prefixes abstract type display names inside `sig_id` with `prefix.` (`"t"` -> `"A.t"`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Target [`SigId`].
/// * `prefix` - Module identifier (`"A"`).
/// * `override_existing_prefix` - Whether to rename `"Fresh.t"` -> `"A.t"` on generative bindings.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn prefix_abstract_types_in_sig(
    arena: &mut TypeArena,
    sig_id: SigId,
    prefix: &str,
    override_existing_prefix: bool,
) -> OlangResult<()> {
    if let SemSig::Structure(mut body) = arena.get_sig(sig_id)?.clone() {
        let mut subst = BTreeMap::new();
        for (tname, &st) in &body.types {
            if let Some(mut decl) = arena.get_type_decl(st).cloned()
                && decl.manifest.is_none()
                && (!decl.display_name.contains('.') || override_existing_prefix)
            {
                let new_disp = format!("{prefix}.{tname}");
                decl.display_name.clone_from(&new_disp);
                arena.register_type_decl(decl);
                let updated_ty = arena.alloc(Ty::Constr {
                    stamp: st,
                    display_name: new_disp,
                    args: Vec::new(),
                });
                subst.insert(st, updated_ty);
            }
        }
        if !subst.is_empty() {
            rewrite_body_stamps(arena, &mut body, &subst)?;
            arena.replace_sig(sig_id, SemSig::Structure(body))?;
        }
    }
    Ok(())
}

/// Substitutes parameter stamps and mints applicative or generative stamps in a functor result signature!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `result_sig` - Functor result [`SigId`].
/// * `spec` - [`FunctorSubstSpec`] controlling applicative memoization vs generative fresh minting.
///
/// # Returns
/// Instantiated [`SigId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn substitute_functor_result_sig(
    arena: &mut TypeArena,
    result_sig: SigId,
    spec: &FunctorSubstSpec<'_>,
) -> OlangResult<SigId> {
    let sem = arena.get_sig(result_sig)?.clone();
    match sem {
        SemSig::Functor { param, result } => {
            let inner = substitute_functor_result_sig(arena, result, spec)?;
            Ok(arena.alloc_sig(SemSig::Functor {
                param,
                result: inner,
            }))
        }
        SemSig::Structure(mut body) => {
            let mut stamp_subst: BTreeMap<StampId, TypeId> = BTreeMap::new();
            collect_param_arg_type_subst(
                arena,
                spec.formal_param_sig,
                spec.param_stamp,
                spec.arg_sig,
                &mut stamp_subst,
            )?;

            for (tname, &old_st) in &body.types.clone() {
                if let Some(decl) = arena.get_type_decl(old_st).cloned() {
                    let new_st = if spec.applicative {
                        arena.applicative_stamp(spec.functor_stamp, spec.arg_stamp, tname)
                    } else {
                        arena.fresh_stamp()
                    };
                    let disp = format!("{}.{tname}", spec.display_prefix);
                    let new_manifest = if let Some(m) = decl.manifest {
                        Some(replace_stamps_in_ty(arena, m, &stamp_subst)?)
                    } else {
                        None
                    };
                    let new_kind = if let Some(nm) = new_manifest
                        && matches!(decl.kind, SemTypeKind::Alias(_))
                    {
                        SemTypeKind::Alias(nm)
                    } else {
                        decl.kind.clone()
                    };
                    arena.register_type_decl(TypeDeclInfo {
                        stamp: new_st,
                        display_name: disp.clone(),
                        manifest: new_manifest,
                        kind: new_kind,
                        ..decl
                    });
                    body.types.insert(tname.clone(), new_st);
                    for item in &mut body.ordered_items {
                        if let SigOrderedItem::Type(n, st) = item
                            && n == tname
                        {
                            *st = new_st;
                        }
                    }
                    let repl = arena.alloc(Ty::Constr {
                        stamp: new_st,
                        display_name: disp,
                        args: Vec::new(),
                    });
                    stamp_subst.insert(old_st, repl);
                }
            }

            if !stamp_subst.is_empty() {
                rewrite_body_stamps(arena, &mut body, &stamp_subst)?;
            }
            Ok(arena.alloc_sig(SemSig::Structure(body)))
        }
    }
}

/// Aligns implementation functor parameter member type stamps (`s_impl.types[k]`) onto interface
/// functor parameter member type stamps (`s_targ.types[k]`) inside `r_impl`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `r_impl` - Implementation functor result [`SigId`].
/// * `s_impl` - Implementation functor parameter [`SigId`].
/// * `s_targ` - Target interface functor parameter [`SigId`].
///
/// # Returns
/// Rewritten result [`SigId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
fn align_functor_result_param_stamps(
    arena: &mut TypeArena,
    r_impl: SigId,
    s_impl: SigId,
    s_targ: SigId,
) -> OlangResult<SigId> {
    let (Ok(SemSig::Structure(ib)), Ok(SemSig::Structure(tb))) = (
        arena.get_sig(s_impl).cloned(),
        arena.get_sig(s_targ).cloned(),
    ) else {
        return Ok(r_impl);
    };
    let mut subst = BTreeMap::new();
    for (tname, &targ_st) in &tb.types {
        if let Some(&impl_st) = ib.types.get(tname)
            && impl_st != targ_st
        {
            let disp = arena
                .get_type_decl(targ_st)
                .map_or(tname.as_str(), |d| d.display_name.as_str())
                .to_owned();
            let repl = arena.alloc(Ty::Constr {
                stamp: targ_st,
                display_name: disp,
                args: Vec::new(),
            });
            subst.insert(impl_st, repl);
        }
    }
    if subst.is_empty() {
        return Ok(r_impl);
    }
    rewrite_sig_stamps(arena, r_impl, &subst)
}

/// Recursively clones and rewrites `subst` across `SemSig::Structure` or curried `SemSig::Functor`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Source [`SigId`].
/// * `subst` - `(old_stamp -> replacement_ty)` substitution map.
///
/// # Returns
/// Rewritten [`SigId`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid arena handles.
fn rewrite_sig_stamps(
    arena: &mut TypeArena,
    sig_id: SigId,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<SigId> {
    match arena.get_sig(sig_id)?.clone() {
        SemSig::Structure(mut body) => {
            rewrite_body_stamps(arena, &mut body, subst)?;
            Ok(arena.alloc_sig(SemSig::Structure(body)))
        }
        SemSig::Functor { param, result } => {
            let new_res = rewrite_sig_stamps(arena, result, subst)?;
            Ok(arena.alloc_sig(SemSig::Functor {
                param,
                result: new_res,
            }))
        }
    }
}

/// Substitutes formal module parameter `param_stamp` / `formal_sig` types with `arg_sig` types inside `ty`
/// for **OCaml 5.5 Module-Dependent Functions** `f (module A) x`!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Dependent codomain [`TypeId`].
/// * `formal_sig` - Optional formal parameter [`SigId`] (`ORD`, `MONAD`, etc.).
/// * `param_stamp` - Formal module parameter [`StampId`].
/// * `arg_sig` - Actual module argument [`SigId`].
///
/// # Returns
/// Path-substituted [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn substitute_mod_arrow_sig_in_ty(
    arena: &mut TypeArena,
    ty: TypeId,
    formal_sig: Option<SigId>,
    param_stamp: StampId,
    arg_sig: SigId,
) -> OlangResult<TypeId> {
    let mut subst = BTreeMap::new();
    collect_param_arg_type_subst(arena, formal_sig, param_stamp, arg_sig, &mut subst)?;
    replace_stamps_in_ty(arena, ty, &subst)
}

/// Substitutes formal module parameter `param_stamp` types with `arg_sig` types inside `ty`
/// for **OCaml 5.5 Module-Dependent Functions** `f (module A) x`!
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Dependent codomain [`TypeId`].
/// * `param_stamp` - Formal module parameter [`StampId`].
/// * `arg_sig` - Actual module argument [`SigId`].
/// * `arg_stamp` - Actual module argument [`StampId`].
/// * `arg_disp` - Display name of `A`.
///
/// # Returns
/// Path-substituted [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn substitute_stamp_in_ty(
    arena: &mut TypeArena,
    ty: TypeId,
    param_stamp: StampId,
    arg_sig: SigId,
    arg_stamp: StampId,
    arg_disp: &str,
) -> OlangResult<TypeId> {
    let _ = (arg_stamp, arg_disp);
    substitute_mod_arrow_sig_in_ty(arena, ty, None, param_stamp, arg_sig)
}

/// Maps abstract type stamps from a formal module parameter signature onto actual `arg_sig` types.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `formal_sig` - Optional formal parameter [`SigId`] scoping substitution strictly to that parameter.
/// * `param_stamp` - Formal parameter [`StampId`].
/// * `arg_sig` - Concrete argument [`SigId`].
/// * `out` - Output `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_param_arg_type_subst(
    arena: &mut TypeArena,
    formal_sig: Option<SigId>,
    param_stamp: StampId,
    arg_sig: SigId,
    out: &mut BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    let _ = param_stamp;
    let SemSig::Structure(arg_body) = arena.get_sig(arg_sig)?.clone() else {
        return Ok(());
    };
    if let Some(fsig) = formal_sig
        && let SemSig::Structure(fbody) = arena.get_sig(fsig)?.clone()
    {
        for (tname, &formal_st) in &fbody.types {
            if let Some(&actual_st) = arg_body.types.get(tname) {
                let actual_decl = arena.get_type_decl(actual_st).cloned();
                let repl = if let Some(ref d) = actual_decl
                    && d.param_vars.is_empty()
                    && let Some(man) = d.manifest
                {
                    man
                } else {
                    let actual_disp = actual_decl
                        .as_ref()
                        .map_or(tname.as_str(), |d| d.display_name.as_str())
                        .to_owned();
                    arena.alloc(Ty::Constr {
                        stamp: actual_st,
                        display_name: actual_disp,
                        args: Vec::new(),
                    })
                };
                out.insert(formal_st, repl);
            }
        }
        return Ok(());
    }
    let all_arg_types = arg_body.types;
    let mut matched = Vec::new();
    for (tname_k, &actual_st) in &all_arg_types {
        let actual_disp = arena
            .get_type_decl(actual_st)
            .map_or(tname_k.as_str(), |d| d.display_name.as_str())
            .to_owned();
        matched.push((tname_k.clone(), actual_st, actual_disp));
    }
    for (tname, actual_st, actual_disp) in matched {
        let suffix = format!(".{tname}");
        let candidates: Vec<StampId> = arena
            .type_decls_iter()
            .filter_map(|(&st, d)| {
                if d.display_name.ends_with(&suffix) && st != actual_st {
                    Some(st)
                } else {
                    None
                }
            })
            .collect();
        for candidate in candidates {
            let repl = arena.alloc(Ty::Constr {
                stamp: actual_st,
                display_name: actual_disp.clone(),
                args: Vec::new(),
            });
            out.insert(candidate, repl);
        }
    }
    Ok(())
}

/// Rewrites `StampId`s inside all types, values, and submodules of `body`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Mutable [`ModuleSigBody`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn rewrite_body_stamps(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<()> {
    let mut val_subst = subst.clone();
    let type_entries: Vec<(String, StampId)> =
        body.types.iter().map(|(k, &v)| (k.clone(), v)).collect();
    for (tname, old_st) in type_entries {
        if let Some(mut decl) = arena.get_type_decl(old_st).cloned()
            && let Some(old_man) = decl.manifest
        {
            let new_man = replace_stamps_in_ty(arena, old_man, subst)?;
            if new_man != old_man {
                let fresh_st = arena.fresh_stamp();
                let disp = decl.display_name.clone();
                decl.stamp = fresh_st;
                decl.manifest = Some(new_man);
                if matches!(decl.kind, SemTypeKind::Alias(_)) {
                    decl.kind = SemTypeKind::Alias(new_man);
                }
                arena.register_type_decl(decl);
                body.types.insert(tname.clone(), fresh_st);
                for item in &mut body.ordered_items {
                    if let SigOrderedItem::Type(n, st) = item
                        && n == &tname
                    {
                        *st = fresh_st;
                    }
                }
                let fresh_con = arena.alloc(Ty::Constr {
                    stamp: fresh_st,
                    display_name: disp,
                    args: Vec::new(),
                });
                val_subst.insert(old_st, fresh_con);
            }
        }
    }
    for v in body.values.values_mut() {
        v.scheme.body = replace_stamps_in_ty(arena, v.scheme.body, &val_subst)?;
    }
    for mentry in body.modules.values_mut() {
        mentry.sig_id = rewrite_sig_stamps(arena, mentry.sig_id, &val_subst)?;
    }
    Ok(())
}

/// Recursively replaces `Ty::Constr { stamp, .. }` occurrences present in `subst`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `ty` - Root [`TypeId`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Returns
/// Rewritten [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn replace_stamps_in_ty(
    arena: &mut TypeArena,
    ty: TypeId,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<TypeId> {
    if subst.is_empty() {
        return Ok(ty);
    }
    let root = arena.repr(ty)?;
    let node = arena.get(root)?.clone();
    match node {
        Ty::Var(_) | Ty::Prim(_) | Ty::Skolem(_) | Ty::Object(_) | Ty::Package { .. } => Ok(root),
        Ty::Constr {
            stamp,
            display_name,
            args,
        } => {
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(replace_stamps_in_ty(arena, a, subst)?);
            }
            if let Some(&repl) = subst.get(&stamp) {
                if new_args.is_empty() {
                    return Ok(repl);
                }
                if let Ok(Ty::Constr {
                    stamp: actual_st,
                    display_name: actual_disp,
                    ..
                }) = arena.get(repl).cloned()
                {
                    return Ok(arena.alloc(Ty::Constr {
                        stamp: actual_st,
                        display_name: actual_disp,
                        args: new_args,
                    }));
                }
            }
            Ok(arena.alloc(Ty::Constr {
                stamp,
                display_name,
                args: new_args,
            }))
        }
        Ty::Tuple(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (l, sub) in items {
                out.push((l, replace_stamps_in_ty(arena, sub, subst)?));
            }
            Ok(arena.alloc(Ty::Tuple(out)))
        }
        Ty::Arrow {
            label,
            domain,
            codomain,
        } => {
            let d = replace_stamps_in_ty(arena, domain, subst)?;
            let c = replace_stamps_in_ty(arena, codomain, subst)?;
            Ok(arena.alloc(Ty::Arrow {
                label,
                domain: d,
                codomain: c,
            }))
        }
        Ty::ModArrow {
            param_name,
            param_stamp,
            sig_id,
            codomain,
        } => {
            let c = replace_stamps_in_ty(arena, codomain, subst)?;
            Ok(arena.alloc(Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain: c,
            }))
        }
        Ty::Poly(scheme) => {
            let nb = replace_stamps_in_ty(arena, scheme.body, subst)?;
            Ok(arena.alloc(Ty::Poly(TypeScheme {
                vars: scheme.vars,
                body: nb,
            })))
        }
        Ty::PolyVariant(rid) => replace_stamps_in_poly_row(arena, rid, subst),
    }
}

/// Replaces `StampId`s inside a [`crate::types::PolyRowId`].
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `rid` - [`crate::types::PolyRowId`].
/// * `subst` - `StampId -> TypeId` map.
///
/// # Returns
/// Updated [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn replace_stamps_in_poly_row(
    arena: &mut TypeArena,
    rid: crate::types::PolyRowId,
    subst: &BTreeMap<StampId, TypeId>,
) -> OlangResult<TypeId> {
    let (_, r) = arena.repr_poly_row(rid)?;
    let r_clone = r.clone();
    let mut new_tags = BTreeMap::new();
    for (k, s) in r_clone.tags {
        let ns = match s {
            PolyTagSpec::Nullary => PolyTagSpec::Nullary,
            PolyTagSpec::Single(p) => PolyTagSpec::Single(replace_stamps_in_ty(arena, p, subst)?),
            PolyTagSpec::Conjunctive {
                empty_present,
                payloads,
            } => {
                let mut ps = Vec::new();
                for p in payloads {
                    ps.push(replace_stamps_in_ty(arena, p, subst)?);
                }
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads: ps,
                }
            }
        };
        new_tags.insert(k, ns);
    }
    Ok(arena
        .alloc_poly_row(crate::types::PolyRowState {
            tags: new_tags,
            ..r_clone
        })
        .1)
}

/// Substitutes `(type_name, TypeId)` package constraints into `sig_id` without sealing remaining abstract types.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Base package [`SigId`].
/// * `constraints` - `(type_name, TypeId)` sharing equations.
///
/// # Returns
/// Constrained [`SigId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn apply_package_constraints_to_sig(
    arena: &mut TypeArena,
    sig_id: SigId,
    constraints: &[(String, TypeId)],
) -> OlangResult<SigId> {
    if constraints.is_empty() {
        return Ok(sig_id);
    }
    let SemSig::Structure(mut body) = arena.get_sig(sig_id)?.clone() else {
        return Ok(sig_id);
    };
    let mut subst = BTreeMap::new();
    for (tname, cty) in constraints {
        if let Some(&old_st) = body.types.get(tname) {
            let new_st = arena.fresh_stamp();
            arena.register_type_decl(TypeDeclInfo {
                stamp: new_st,
                display_name: tname.clone(),
                param_vars: Vec::new(),
                variances: Vec::new(),
                injectivities: Vec::new(),
                manifest: Some(*cty),
                kind: SemTypeKind::Alias(*cty),
                private_flag: PrivateFlag::Public,
                unboxed: UnboxedFlag::Boxed,
                local_scope_depth: None,
            });
            body.types.insert(tname.clone(), new_st);
            for item in &mut body.ordered_items {
                if let SigOrderedItem::Type(n, st) = item
                    && n == tname
                {
                    *st = new_st;
                }
            }
            subst.insert(old_st, *cty);
        }
    }
    rewrite_body_stamps(arena, &mut body, &subst)?;
    Ok(arena.alloc_sig(SemSig::Structure(body)))
}

/// Refines an unpacked first-class module `(val e : S with type t = ty)` signature with `constraints`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `sig_id` - Package base [`SigId`].
/// * `constraints` - `(type_name, TypeId)` equations.
///
/// # Returns
/// Refined [`SigId`].
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
pub fn refine_unpacked_package_sig(
    arena: &mut TypeArena,
    sig_id: SigId,
    constraints: &[(String, TypeId)],
) -> OlangResult<SigId> {
    let constrained = apply_package_constraints_to_sig(arena, sig_id, constraints)?;
    seal_ascribed_signature(arena, constrained, None)
}

/// Checks `module rec A : SA = EA and B : SB = EB`, running Tarjan SCC static initialization safety
/// verification before checking mutual implementations against their signatures!
///
/// # Arguments
/// * `tc` - Active [`TypeChecker`].
/// * `rec_list` - [`RecModuleBinding`] slice.
///
/// # Returns
/// Vector of `(name, stamp, sig_id)` triples.
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] on unguarded dereference cycles or signature errors.
pub fn check_rec_modules(
    tc: &mut TypeChecker<'_>,
    rec_list: &[RecModuleBinding],
) -> OlangResult<Vec<(String, StampId, SigId)>> {
    let mut placeholders = Vec::with_capacity(rec_list.len());
    for rb in rec_list {
        let st = tc.arena.fresh_stamp();
        let sid = tc.arena.alloc_sig(SemSig::Structure(Box::default()));
        tc.env.insert_module(rb.name.as_str(), st, sid, None);
        placeholders.push((rb.name.as_str().to_owned(), st, sid));
    }

    for (rb, (mname, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let elab_sig = check_mod_type(tc, rb.sig_ty)?;
        let sealed = seal_ascribed_signature(tc.arena, elab_sig, Some(mname))?;
        let sem = tc.arena.get_sig(sealed)?.clone();
        tc.arena.replace_sig(*sid, sem)?;
    }

    verify_rec_module_tarjan_safety(tc.ast, tc.arena, rec_list, &placeholders, tc.source_map)?;

    for (rb, (_, _, sid)) in rec_list.iter().zip(placeholders.iter()) {
        let (_, impl_sig, _) = check_mod_expr(tc, rb.expr)?;
        let _ = check_sig_subsumption(tc, impl_sig, *sid, rb.span)?;
    }

    Ok(placeholders)
}

/// Dependency edge kind between mutually recursive modules `u -> v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InitEdgeKind {
    /// Guarded reference inside a `fun`, `lazy`, or `functor` (`Safe`).
    SafeGuarded,
    /// Immediate dereference/application during module initialization (`Unsafe` in cycles!).
    EagerDereference,
}

/// Checks whether `Peer.<member>` inside `peer_sig` resolves to a dummy-allocatable arrow/lazy slot.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `peer_sig` - Target module [`SigId`].
/// * `member` - Optional accessed value name (`None` for direct module reference).
///
/// # Returns
/// `true` if `member` is a function/lazy slot with a safe dummy representation.
fn is_safe_rec_member(arena: &TypeArena, peer_sig: SigId, member: Option<&str>) -> bool {
    let Ok(SemSig::Structure(body)) = arena.get_sig(peer_sig) else {
        return true;
    };
    let Some(vname) = member else {
        return body.values.values().all(|v| {
            arena
                .repr(v.scheme.body)
                .ok()
                .and_then(|r| arena.get(r).ok())
                .is_some_and(|t| matches!(t, Ty::Arrow { .. } | Ty::ModArrow { .. } | Ty::Poly(_)))
        });
    };
    body.values.get(vname).is_some_and(|v| {
        arena
            .repr(v.scheme.body)
            .ok()
            .and_then(|r| arena.get(r).ok())
            .is_some_and(|t| matches!(t, Ty::Arrow { .. } | Ty::ModArrow { .. } | Ty::Poly(_)))
    })
}

/// Runs Tarjan's strongly connected components algorithm over `module rec` initialization edges!
///
/// Rejects any cycle containing an unguarded eager dereference of a non-dummy value component
/// with [`OlangError::RecursiveModuleUnsafe`].
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `rec_list` - [`RecModuleBinding`] slice.
/// * `sigs` - Elaborated `(name, stamp, sig_id)` triples.
/// * `source_map` - [`olang_syntax::source_map::SourceMap`].
///
/// # Errors
/// Returns [`OlangError::RecursiveModuleUnsafe`] if an unguarded initialization cycle exists.
fn verify_rec_module_tarjan_safety(
    ast: &AstArena,
    arena: &TypeArena,
    rec_list: &[RecModuleBinding],
    sigs: &[(String, StampId, SigId)],
    source_map: &olang_syntax::source_map::SourceMap,
) -> OlangResult<()> {
    let mut name_to_idx: BTreeMap<String, (usize, SigId)> = BTreeMap::new();
    for (idx, (mname, _, sid)) in sigs.iter().enumerate() {
        name_to_idx.insert(mname.clone(), (idx, *sid));
    }

    let n = rec_list.len();
    let mut adj: Vec<Vec<(usize, InitEdgeKind)>> = Vec::with_capacity(n);
    for rb in rec_list {
        let mut edges = Vec::new();
        collect_mod_expr_deps(ast, arena, rb.expr, &name_to_idx, false, &mut edges)?;
        adj.push(edges);
    }

    let mut tarjan = TarjanState {
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if tarjan.indices.get(v).copied().flatten().is_none() {
            tarjan_dfs(v, &adj, &mut tarjan);
        }
    }

    let zero_span = SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    for scc in &tarjan.sccs {
        let in_scc: BTreeSet<usize> = scc.iter().copied().collect();
        for &u in scc {
            for edges in adj.iter().skip(u).take(1) {
                for &(v, kind) in edges {
                    if in_scc.contains(&v) && kind == InitEdgeKind::EagerDereference {
                        let span = rec_list.get(u).map_or(zero_span, |r| r.span);
                        let loc = source_map.resolve_offset(span.start());
                        let names: Vec<&str> = scc
                            .iter()
                            .filter_map(|&i| rec_list.get(i).map(|r| r.name.as_str()))
                            .collect();
                        return Err(OlangError::RecursiveModuleUnsafe {
                            file: loc.file,
                            line: loc.line.get(),
                            cycle_summary: format!(
                                "unguarded eager dereference cycle in 'module rec': {}",
                                names.join(" -> ")
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Mutable state for Tarjan's strongly-connected-components DFS.
struct TarjanState {
    /// Discovery counter.
    index: usize,
    /// Per-vertex discovery index (`None` if unvisited).
    indices: Vec<Option<usize>>,
    /// Per-vertex lowlink value.
    lowlink: Vec<usize>,
    /// Whether vertex is currently on the active Tarjan stack.
    on_stack: Vec<bool>,
    /// Active DFS stack.
    stack: Vec<usize>,
    /// Discovered strongly connected components.
    sccs: Vec<Vec<usize>>,
}

/// Recursive Tarjan SCC DFS visitor.
///
/// # Arguments
/// * `v` - Current vertex index.
/// * `adj` - Adjacency list.
/// * `st` - Mutable [`TarjanState`].
fn tarjan_dfs(v: usize, adj: &[Vec<(usize, InitEdgeKind)>], st: &mut TarjanState) {
    for slot in st.indices.iter_mut().skip(v).take(1) {
        *slot = Some(st.index);
    }
    for ll in st.lowlink.iter_mut().skip(v).take(1) {
        *ll = st.index;
    }
    st.index = st.index.saturating_add(1);
    st.stack.push(v);
    for os in st.on_stack.iter_mut().skip(v).take(1) {
        *os = true;
    }

    for neighbors in adj.iter().skip(v).take(1) {
        for &(w, _) in neighbors {
            let w_idx = st.indices.get(w).copied().flatten();
            if let Some(wi) = w_idx {
                if st.on_stack.get(w).copied().unwrap_or(false) {
                    for v_ll in st.lowlink.iter_mut().skip(v).take(1) {
                        *v_ll = (*v_ll).min(wi);
                    }
                }
            } else {
                tarjan_dfs(w, adj, st);
                let w_ll = st.lowlink.get(w).copied().unwrap_or(0);
                for v_ll in st.lowlink.iter_mut().skip(v).take(1) {
                    *v_ll = (*v_ll).min(w_ll);
                }
            }
        }
    }

    let is_root = st.indices.get(v).copied().flatten() == st.lowlink.get(v).copied();
    if is_root {
        let split_at = st.stack.iter().rposition(|&x| x == v).unwrap_or(0);
        let scc: Vec<usize> = st.stack.drain(split_at..).rev().collect();
        for &w in &scc {
            for os in st.on_stack.iter_mut().skip(w).take(1) {
                *os = false;
            }
        }
        st.sccs.push(scc);
    }
}

/// Collects `module rec` peer references inside `ModExprId`, distinguishing `SafeGuarded` vs `EagerDereference`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `id` - [`ModExprId`].
/// * `peers` - Map of recursive module names to `(index, sig_id)`.
/// * `guarded` - Whether enclosed inside `functor`, `fun`, or `lazy`.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_mod_expr_deps(
    ast: &AstArena,
    arena: &TypeArena,
    id: ModExprId,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    match &ast.get(id)?.kind {
        ModExpr::Path(mp) => record_mod_path_dep(arena, mp, None, peers, guarded, edges),
        ModExpr::Functor { body, .. } => {
            collect_mod_expr_deps(ast, arena, *body, peers, true, edges)?;
        }
        ModExpr::Apply { functor, arg } => {
            collect_mod_expr_deps(ast, arena, *functor, peers, guarded, edges)?;
            if let Some(a) = arg {
                collect_mod_expr_deps(ast, arena, *a, peers, guarded, edges)?;
            }
        }
        ModExpr::Constraint { expr, .. } => {
            collect_mod_expr_deps(ast, arena, *expr, peers, guarded, edges)?;
        }
        ModExpr::Unpack { expr, .. } => {
            collect_expr_deps(ast, arena, *expr, peers, guarded, edges)?;
        }
        ModExpr::Struct(items) => {
            for &it in items {
                match &ast.get(it)?.kind {
                    StructItem::Eval(e) => {
                        collect_expr_deps(ast, arena, *e, peers, guarded, edges)?;
                    }
                    StructItem::Value { bindings, .. } => {
                        for b in bindings {
                            let b_guarded = guarded || !b.params.is_empty();
                            collect_expr_deps(ast, arena, b.expr, peers, b_guarded, edges)?;
                        }
                    }
                    StructItem::Module(mb) => {
                        let m_guarded = guarded || !mb.params.is_empty();
                        collect_mod_expr_deps(ast, arena, mb.expr, peers, m_guarded, edges)?;
                    }
                    StructItem::Include(me) | StructItem::Open { expr: me, .. } => {
                        collect_mod_expr_deps(ast, arena, *me, peers, guarded, edges)?;
                    }
                    StructItem::External(_)
                    | StructItem::Type { .. }
                    | StructItem::TypeExt(_)
                    | StructItem::Exception(_)
                    | StructItem::RecModule(_)
                    | StructItem::ModuleType { .. }
                    | StructItem::Class(_)
                    | StructItem::ClassType(_)
                    | StructItem::FloatingAttr(_)
                    | StructItem::Extension { .. } => {}
                }
            }
        }
    }
    Ok(())
}

/// Collects `module rec` peer references inside `ExprId`.
///
/// # Arguments
/// * `ast` - Surface [`AstArena`].
/// * `arena` - Elaborated [`TypeArena`].
/// * `id` - [`olang_types::compiler::ExprId`].
/// * `peers` - Peer map.
/// * `guarded` - Whether inside `fun` or `lazy`.
/// * `edges` - Output edge vector.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] on invalid arena handles.
fn collect_expr_deps(
    ast: &AstArena,
    arena: &TypeArena,
    id: olang_types::compiler::ExprId,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) -> OlangResult<()> {
    match &ast.get(id)?.kind {
        Expr::Function(olang_syntax::ast::FunctionExpr::Fun { body, .. }) | Expr::Lazy(body) => {
            collect_expr_deps(ast, arena, *body, peers, true, edges)?;
        }
        Expr::Function(olang_syntax::ast::FunctionExpr::Cases(arms)) => {
            for arm in arms {
                if let olang_syntax::ast::MatchRhs::Expr(e) = arm.rhs {
                    collect_expr_deps(ast, arena, e, peers, true, edges)?;
                }
            }
        }
        Expr::Ident(qv) => {
            if let Some(mp) = &qv.module_path {
                let mem_key = value_name_key(&qv.name);
                record_mod_path_dep(arena, mp, Some(&mem_key), peers, guarded, edges);
            }
        }
        Expr::Apply { func, args } => {
            collect_expr_deps(ast, arena, *func, peers, guarded, edges)?;
            for a in args {
                collect_expr_deps(ast, arena, a.expr, peers, guarded, edges)?;
            }
        }
        Expr::Let { bindings, body, .. } => {
            for b in bindings {
                let b_guarded = guarded || !b.params.is_empty();
                collect_expr_deps(ast, arena, b.expr, peers, b_guarded, edges)?;
            }
            collect_expr_deps(ast, arena, *body, peers, guarded, edges)?;
        }
        Expr::Sequence { first, second } => {
            collect_expr_deps(ast, arena, *first, peers, guarded, edges)?;
            collect_expr_deps(ast, arena, *second, peers, guarded, edges)?;
        }
        Expr::Tuple(items) => {
            for (_, e) in items {
                collect_expr_deps(ast, arena, *e, peers, guarded, edges)?;
            }
        }
        Expr::Constant(_)
        | Expr::LetOp { .. }
        | Expr::LetLocalItem { .. }
        | Expr::Match { .. }
        | Expr::Try { .. }
        | Expr::Construct { .. }
        | Expr::PolyVariant { .. }
        | Expr::Record { .. }
        | Expr::Field { .. }
        | Expr::SetField { .. }
        | Expr::Index { .. }
        | Expr::AtomicLoc { .. }
        | Expr::Array { .. }
        | Expr::IfThenElse { .. }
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
        | Expr::Extension { .. }
        | Expr::Attributed { .. } => {}
    }
    Ok(())
}

/// Records an `InitEdgeKind` if the root identifier of `mp` names a `module rec` peer.
///
/// # Arguments
/// * `arena` - Shared [`TypeArena`].
/// * `mp` - [`ModPath`].
/// * `member` - Accessed value member name when inside `M.v`.
/// * `peers` - Peer map.
/// * `guarded` - Whether guarded by `fun`/`lazy`/`functor`.
/// * `edges` - Output edge vector.
fn record_mod_path_dep(
    arena: &TypeArena,
    mp: &ModPath,
    member: Option<&str>,
    peers: &BTreeMap<String, (usize, SigId)>,
    guarded: bool,
    edges: &mut Vec<(usize, InitEdgeKind)>,
) {
    let root = root_mod_name(mp);
    if let Some(&(target_idx, peer_sig)) = peers.get(root) {
        let kind = if guarded || is_safe_rec_member(arena, peer_sig, member) {
            InitEdgeKind::SafeGuarded
        } else {
            InitEdgeKind::EagerDereference
        };
        edges.push((target_idx, kind));
    }
}

/// Extracts the leading root uppercase identifier of a [`ModPath`].
///
/// # Arguments
/// * `mp` - [`ModPath`].
///
/// # Returns
/// Root module name `&str`.
fn root_mod_name(mp: &ModPath) -> &str {
    match mp {
        ModPath::Ident(u) => u.as_str(),
        ModPath::Dot(p, _) | ModPath::Apply(p, _) => root_mod_name(p),
    }
}

/// Extracts the terminal uppercase identifier of a [`ModPath`].
///
/// # Arguments
/// * `mp` - [`ModPath`].
///
/// # Returns
/// Terminal module name `String`.
#[must_use]
pub fn terminal_mod_name(mp: &ModPath) -> String {
    match mp {
        ModPath::Ident(u) | ModPath::Dot(_, u) => u.as_str().to_owned(),
        ModPath::Apply(f, _) => terminal_mod_name(f),
    }
}

/// Splices all components of `inc` into `dest` (`include M`).
///
/// # Arguments
/// * `dest` - Target [`ModuleSigBody`].
/// * `inc` - Included [`ModuleSigBody`].
fn splice_sig_body(dest: &mut ModuleSigBody, inc: &ModuleSigBody) {
    dest.values.extend(inc.values.clone());
    dest.types.extend(inc.types.clone());
    dest.ctors.extend(inc.ctors.clone());
    dest.fields.extend(inc.fields.clone());
    dest.modules.extend(inc.modules.clone());
    dest.mod_types.extend(inc.mod_types.clone());
    dest.classes.extend(inc.classes.clone());
    dest.class_types.extend(inc.class_types.clone());
    dest.ordered_items.extend(inc.ordered_items.clone());
    dest.dynamic_slots.extend(inc.dynamic_slots.clone());
}

/// Constructs an [`OlangError::ModuleSignatureMismatch`] at `span`.
///
/// # Arguments
/// * `tc` - [`TypeChecker`].
/// * `span` - Offending [`SourceSpan`].
/// * `component` - Component name.
/// * `reason` - Detailed mismatch reason.
///
/// # Returns
/// [`OlangError::ModuleSignatureMismatch`].
fn sig_err(tc: &TypeChecker<'_>, span: SourceSpan, component: &str, reason: &str) -> OlangError {
    let loc = tc.source_map.resolve_offset(span.start());
    OlangError::ModuleSignatureMismatch {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        component: component.to_owned(),
        reason: reason.to_owned(),
    }
}

/// Dummy use of `Variance` ensuring unused-import freedom when evolving variance checks.
const _: Variance = Variance::Invariant;
